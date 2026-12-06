"""CPU: the banked output heads and per-kind laws equal the per-head path.

Float64 tiny decoder on the test_fast synthetic originals (all seven law
kinds, two knot-vector shapes). Checks loss, per-original losses, every
decoder/memory gradient, and that the set of parameters receiving a gradient
is unchanged (AdamW skips parameters without one), across chunk budgets from
one head per chunk to a single chunk.
Run: python -m unittest training.fast.test_banked  (from the repo root)
"""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from training.fast import decoder as decoder_module
from training.fast import test_fast
from training.fast.batch import DecoderSchema, K_CARD, collate
from training.fast.decoder import decoder_outputs, stage_nll, to_torch
from training.fast.records import compile_result
from policy_decoder_v1 import SharedDecoder


class Banked(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = SharedDecoder(test_fast.config()).to(test_fast.DTYPE).eval()
        self.schema = DecoderSchema.from_decoder(self.decoder)

    def _run(self, items, banked, budget):
        records = [compile_result(result, self.decoder.config, pair_id=str(i),
                                  tokens={'input_ids': list(range(memory.hidden_states[0].shape[1])),
                                          'image_grid_thw': [1, 1, 1]})
                   for i, (result, memory) in enumerate(items)]
        batch = to_torch(collate(records, self.schema, loss_denominator=len(records), bucket_ratio=1.2,
                                 bank_budget=budget))
        taps = [torch.cat([memory.hidden_states[i][0] for _, memory in items])
                for i in self.decoder.config.memory_layers]
        previous = decoder_module.BANKED
        decoder_module.BANKED = banked
        try:
            outputs = decoder_outputs(self.decoder, batch, taps)
        finally:
            decoder_module.BANKED = previous
        self.assertEqual(isinstance(outputs, torch.Tensor), banked)
        loss, sft, whole = stage_nll(outputs, batch)
        parameters = list(self.decoder.parameters())
        hidden = [h for _, memory in items for h in memory.hidden_states]
        grads = torch.autograd.grad(loss, parameters + hidden, allow_unused=True)
        return loss.detach(), sft.detach(), whole.detach(), grads, batch

    def _compare(self, items, budget):
        loss0, sft0, whole0, grads0, _ = self._run(items, False, budget)
        loss1, sft1, whole1, grads1, batch = self._run(items, True, budget)
        tol = lambda ref: 1e-12 * (1 + float(ref.abs().max()))  # noqa: E731
        self.assertLess(float((loss0 - loss1).abs()), tol(loss0))
        self.assertLess(float((sft0 - sft1).abs().max()), tol(sft0))
        self.assertLess(float((whole0 - whole1).abs().max()), tol(whole0))
        compared = 0
        for g0, g1 in zip(grads0, grads1):
            self.assertEqual(g0 is None, g1 is None)
            if g0 is not None:
                self.assertLess(float((g0 - g1).abs().max()), tol(g0))
                compared += 1
        self.assertGreater(compared, 20)
        return batch

    def test_banked_equals_per_head_across_budgets(self):
        items = [test_fast.build_record(self.decoder, seed, tokens) for seed, tokens in ((1, 5), (2, 9), (3, 3), (4, 6))]
        chunk_counts = set()
        for budget in (1, 64, 400, 1 << 30):
            batch = self._compare(items, budget)
            chunk_counts.add(len(batch['bank']['chunks']))
        self.assertGreater(len(chunk_counts), 2)   # one-head chunks through a single chunk

    def test_many_random_structures(self):
        for start in range(20, 60, 5):
            items = [test_fast.build_record(self.decoder, seed, 2 + seed % 7) for seed in range(start, start + 4)]
            self._compare(items, 256)

    def test_merged_cardinality_spans_shapes(self):
        items = [test_fast.build_record(self.decoder, seed, 4) for seed in (11, 12, 13)]
        batch = self._compare(items, 1 << 30)
        card = [c for c in batch['bank']['kinds'] if c['kind'] == K_CARD]
        self.assertEqual(len(card), 1)
        lengths = card[0]['valid'].sum(dim=1)
        self.assertGreater(int(lengths.max()), int(lengths.min()))   # 12- and 7-position heads in one DP
        old = [c for c in batch['kinds'] if c['kind'] == K_CARD]
        self.assertGreater(len(old), 1)



class ChunkedCardinality(unittest.TestCase):
    """laws.cardinality_merged (chunked and sequential) == laws.cardinality per shape, float64."""

    def _constants(self, positions, minimum, maximum, chunked):
        import math
        import numpy as np
        from training.fast import batch as B
        P = max(positions)
        E = len(positions)
        cols = np.arange(P)[None, :]
        valid = cols < np.asarray(positions)[:, None]
        top = np.minimum(positions, maximum)
        S = int(top.max()) + 1
        k = np.arange(S)[None, :]
        guard = np.zeros(S); guard[0] = B.SENTINEL
        dp0 = np.full((E, S), B.SENTINEL); dp0[:, 0] = 0.
        c = {'valid': valid, 'allowed': (k >= np.asarray(minimum)[:, None]) & (k <= top[:, None]),
             'guard': guard, 'dp0': dp0}
        chunk = int(math.ceil(math.sqrt(P)))
        if chunked and 1 < chunk < P:
            w = chunk + 1
            cg = np.zeros(w); cg[0] = B.SENTINEL
            cd = np.full(w, B.SENTINEL); cd[0] = 0.
            c.update(chunk=chunk, chunk_guard=cg, chunk_dp0=cd)
        return {key: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for key, v in c.items()}

    def test_matches_per_shape_dp(self):
        from training.fast import laws
        g = torch.Generator().manual_seed(5)
        shapes = [(256, 0, 256), (256, 3, 40), (200, 10, 20), (64, 2, 5), (12, 2, 5), (7, 1, 3), (5, 0, 5), (2, 1, 1)]
        positions, minimum, maximum, logits, bits = [], [], [], [], []
        for P, lo, hi in shapes:
            for _ in range(3):
                positions.append(P); minimum.append(lo); maximum.append(hi)
                logits.append(torch.randn(P, generator=g, dtype=torch.float64) * 3)
                count = int(torch.randint(lo, min(hi, P) + 1, (1,), generator=g))
                b = torch.zeros(P, dtype=torch.bool); b[torch.randperm(P, generator=g)[:count]] = True
                bits.append(b)
        Pmax = max(positions)
        padded = torch.stack([F.pad(x, (0, Pmax - len(x))) for x in logits]).requires_grad_()
        bitm = torch.stack([F.pad(b, (0, Pmax - len(b))) for b in bits])
        expected, grads = [], []
        for i, (x, b) in enumerate(zip(logits, bits)):
            leaf = x.clone().requires_grad_()
            lp, _ = laws.cardinality(leaf[None], b[None], minimum[i], maximum[i])
            expected.append(lp[0].detach())
            grads.append(torch.autograd.grad(lp.sum(), leaf)[0])
        expected = torch.stack(expected)
        for chunked in (False, True):
            c = self._constants(positions, minimum, maximum, chunked)
            self.assertEqual('chunk' in c, chunked)
            c['bits'] = bitm
            lp, _ = laws.cardinality_merged(padded, c)
            got = torch.autograd.grad(lp.sum(), padded)[0]
            self.assertLess(float((lp.detach() - expected).abs().max()), 1e-11 * (1 + float(expected.abs().max())))
            for i, gi in enumerate(grads):
                self.assertLess(float((got[i, :len(gi)] - gi).abs().max()), 1e-11)
                self.assertEqual(float(got[i, len(gi):].abs().max()) if len(gi) < Pmax else 0., 0.)

if __name__ == '__main__':
    unittest.main()
