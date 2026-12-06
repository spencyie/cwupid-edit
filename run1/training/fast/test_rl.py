"""CPU checks of the fast G4 learning pass.

* root/repair objectives equal training.g4.root_loss / conditional_repair_loss
  (values and gradients)
* four siblings sharing one token block and one S row score exactly like four
  records with their own (duplicated) blocks and S rows
* one padded backbone pass per photo equals per-record backbone passes
* microbatch accumulation with the update denominator equals one full loss

Run: python -m unittest training.fast.test_rl
"""
from __future__ import annotations

import math
import sys
import unittest
from unittest import mock

import torch

from training.fast import test_support as ts
from training.fast import rl

AVAILABLE = ts.available()


class Objectives(unittest.TestCase):
    def test_root_and_repair_equal_original(self):
        try:
            from training import g4    # the earlier G4 trainer of the private repository
        except ImportError:
            self.skipTest('training.g4, the earlier trainer this objective was checked against, is not public')
        g = torch.Generator().manual_seed(0)
        actor = torch.randn(3, 4, dtype=torch.float64, generator=g).mul(5).requires_grad_()
        reference = torch.randn(3, 4, dtype=torch.float64, generator=g).mul(5)
        utility = torch.tensor([[1., 0., 1., 1.], [0., 0., 0., 1.], [1., 1., 1., 1.]], dtype=torch.float64)
        statuses = [['engineering_executable' if u else 'invalid' for u in row] for row in utility.tolist()]
        with mock.patch.object(g4.sys, 'platform', 'linux'):
            want, _ = g4.root_loss(actor, reference, utility, statuses=statuses, beta=.01,
                                   reward_kind='engineering_executability', torch_module=torch)
            grad_want, = torch.autograd.grad(want, actor)
            got, _ = rl.root_loss(actor, reference, utility, beta=.01)
            grad_got, = torch.autograd.grad(got, actor)
            self.assertEqual(float(want), float(got))
            self.assertTrue(torch.equal(grad_want, grad_got))
            rep = torch.randn(2, dtype=torch.float64, generator=g).requires_grad_()
            rep_ref = torch.randn(2, dtype=torch.float64, generator=g)
            want, _ = g4.conditional_repair_loss(rep, rep_ref, torch.tensor([1., 0.], dtype=torch.float64),
                                                 torch.tensor([0., 0.], dtype=torch.float64), beta=.01,
                                                 torch_module=torch)
            got, _ = rl.repair_loss(rep, rep_ref, torch.tensor([1., 0.], dtype=torch.float64),
                                    torch.tensor([0., 0.], dtype=torch.float64), beta=.01)
            self.assertEqual(float(want), float(got))


    def test_adopted_structure_arithmetic_and_failure_rule(self):
        """Adopted design, owner amendments of 10 November 2026: one visit to each of
        252,876 RL pairs = 7,903 updates of 32 groups x 4 roots (last update partial),
        32 blocks of 250 (the last of 153); a repair for every failed root only."""
        c = rl.corpus_summary(252876)
        self.assertEqual((c['updates'], c['last_update_groups'], c['roots']), (7903, 12, 1011504))
        self.assertEqual((c['blocks'], c['last_block_updates']), (32, 153))
        self.assertEqual(c['continuing_updates_not_implemented'], 5374)
        self.assertEqual(rl.BLOCK_UPDATES, 250)
        plan = rl.PassPlan(252876, 32)
        self.assertEqual(len(plan), 7903)
        seen = [i for u in range(len(plan)) for i in plan.ids(u)]
        self.assertEqual(seen, list(range(252876)))                     # every pair once, in order
        self.assertEqual(len(rl.PassPlan(10, 4, passes=2)), 6)
        self.assertEqual(rl.PassPlan(10, 4, passes=2).ids(5), [8, 9])   # second pass, partial tail
        self.assertEqual(len(rl.PassPlan(10, 4, max_updates=2)), 2)
        self.assertEqual(rl.CyclePlan(5, 3, 4).ids(2), [1, 2, 3])
        ends = [u for u in range(7903) if rl.block_ends(u, 7903, 250)]
        self.assertEqual((len(ends), ends[0], ends[-2], ends[-1]), (32, 249, 7749, 7902))
        self.assertEqual(rl.block_of(7902, 250), 31)
        # the repair rule, in one place
        self.assertTrue(rl.root_failed('invalid') and rl.root_failed('stopped'))
        self.assertFalse(rl.root_failed('complete'))
        self.assertTrue(rl.root_failed('complete', critical_satisfied=False))    # the measured contract, later
        self.assertFalse(rl.root_failed('complete', critical_satisfied=True))
        self.assertEqual(rl.repair_reason('stopped'), 'stopped')
        with self.assertRaises(ValueError):
            rl.repair_reason('complete')

    def test_decoupled_repairs_equal_combined_numerator(self):
        """Root and repair numerators scored in separate passes sum to the
        original per-group numerator 4*root_mean + count*repair_mean."""
        g = torch.Generator().manual_seed(1)
        actor = torch.randn(2 * 4 + 3, dtype=torch.float64, generator=g).mul(10).requires_grad_()
        reference = torch.randn(11, dtype=torch.float64, generator=g).mul(10)
        groups = [rl.Group(block=0, roots=[], utilities=[1., 0., 0., 1.], repairs=[(1, None, 1., None), (2, None, 0., None)]),
                  rl.Group(block=0, roots=[], utilities=[0., 1., 1., 1.], repairs=[(0, None, 1., None)])]
        combined, _ = rl.microbatch_loss(groups, actor, reference, beta=.01, reduction_weight=1., denominator=11.)
        want, = torch.autograd.grad(combined, actor)
        roots = [rl.Group(block=0, roots=[], utilities=x.utilities) for x in groups]
        root_part, _ = rl.microbatch_loss(roots, actor[:8], reference[:8], beta=.01, reduction_weight=1., denominator=1.)
        rep_u = torch.tensor([1., 0., 1.], dtype=torch.float64)
        init_u = torch.tensor([0., 0., 0.], dtype=torch.float64)
        mean, _ = rl.repair_loss(actor[8:], reference[8:], rep_u, init_u, beta=.01)
        separate = (root_part + 3 * mean) / 11.
        got, = torch.autograd.grad(separate, actor)
        self.assertLess(abs(float(combined) - float(separate)), 1e-14)
        self.assertLess(float((want - got).abs().max()), 1e-15)


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class Sharing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from action_units_v2 import digest
        from policy_decoder_v1 import observe_rasters
        from training.fast import engine, sampler
        from training.fast.batch import DecoderSchema
        f = ts.frame()
        cls.decoder = ts.bias_decoder(ts.tiny_decoder(3), 3)
        cls.tables = engine.Tables(f['profile'], f['schema'], cls.decoder.config)
        cls.schema = DecoderSchema.from_decoder(cls.decoder)
        source = ts.source_image()
        sha = digest(f['renderer'].identity)
        observe = lambda s: observe_rasters(f['renderer'], source, s, expected_renderer_sha256=sha).body
        # two photo groups (two memory blocks) of four rollouts each
        memories = [ts.memory_bank(cls.decoder, source, tokens=n, seed=s) for n, s in ((6, 1), (4, 2))]
        cls.block_taps = [[m.hidden_states[i][0] for i in cls.decoder.config.memory_layers] for m in memories]
        taps = [torch.cat([b[i] for b in cls.block_taps]) for i in range(3)]
        cls.block_tokens = [6, 4]
        logs = [engine.Log('r%d' % i) for i in range(8)]
        rollouts = [{'gen': engine.rollout(cls.tables, log), 'log': log, 'block': i // 4} for i, log in enumerate(logs)]
        smp = sampler.Sampler(cls.tables, cls.decoder, seed=5)
        done = sampler.run_rollouts(smp, rollouts, taps, cls.block_tokens,
                                    rasterize=lambda b, s: sampler.InlineRaster(engine._raster_rows(observe(s))))
        cls.rounds = smp.rounds
        cls.records = [engine.compile_log(cls.tables, log) for log in done]

    def test_shared_blocks_and_s_rows_equal_separate(self):
        taps = [torch.cat([b[i] for b in self.block_taps]) for i in range(3)]
        shared, _ = rl.score(self.decoder, self.records, [i // 4 for i in range(8)], self.block_tokens,
                             self.schema, taps, share_s_rows=True)
        # separate: duplicate each block once per record, no row sharing
        sep_taps = [torch.cat([self.block_taps[i // 4][k] for i in range(8)]) for k in range(3)]
        separate, _ = rl.score(self.decoder, self.records, list(range(8)), [self.block_tokens[i // 4] for i in range(8)],
                               self.schema, sep_taps, share_s_rows=False)
        self.assertLess(float((shared - separate).abs().max()), 1e-12)
        grads = []
        for whole in (shared, separate):
            self.decoder.zero_grad()
            whole.sum().backward(retain_graph=True)
            grads.append(torch.cat([p.grad.reshape(-1) for p in self.decoder.parameters() if p.grad is not None]))
        self.assertLess(float((grads[0] - grads[1]).abs().max()), 1e-10)
        self.decoder.zero_grad()

    def test_shared_projections_equal_per_row_memory(self):
        """Cross-attention keys/values projected once per memory row and gathered
        per query row equal the original per-row projection, with and without
        recomputing the blocks in backward (values and gradients, float64)."""
        from training.fast import batch as batch_module, decoder as decoder_module
        taps = [torch.cat([b[i] for b in self.block_taps]) for i in range(3)]
        results = []
        for shared, recompute in ((False, False), (True, False), (True, True)):
            batch_module.SHARED_KV, decoder_module.CHECKPOINT_BLOCKS = shared, recompute
            try:
                whole, sft = rl.score(self.decoder, self.records, [i // 4 for i in range(8)], self.block_tokens,
                                      self.schema, taps, share_s_rows=True)
                self.decoder.zero_grad()
                (whole.sum() + sft.sum()).backward()
                grad = torch.cat([p.grad.reshape(-1) for p in self.decoder.parameters() if p.grad is not None])
                results.append((whole.detach(), sft.detach(), grad))
            finally:
                batch_module.SHARED_KV, decoder_module.CHECKPOINT_BLOCKS = True, False
        self.decoder.zero_grad()
        w0, s0, g0 = results[0]
        for w1, s1, g1 in results[1:]:
            self.assertLess(float((w1 - w0).abs().max()), 1e-12 * max(1., float(w0.abs().max())))
            self.assertLess(float((s1 - s0).abs().max()), 1e-12)
            self.assertLess(float((g1 - g0).abs().max()), 1e-10)
        from training.fast.batch import collate
        b = collate(self.records, self.schema, loss_denominator=1, blocks=[i // 4 for i in range(8)],
                    block_tokens=self.block_tokens, share_s_rows=True)
        self.assertTrue(b['shared_kv'])
        self.assertTrue(any(bk['mindex'].shape[0] > 2 for bk in b['buckets']))

    def test_packed_upload_equals_per_array_upload(self):
        """One buffer per dtype, split into views, scores exactly like per-array tensors."""
        from training.fast import decoder as decoder_module
        taps = [torch.cat([b[i] for b in self.block_taps]) for i in range(3)]
        out = []
        for packed in (False, True):
            decoder_module.PACK_ON_CPU = packed
            try:
                whole, sft = rl.score(self.decoder, self.records, [i // 4 for i in range(8)], self.block_tokens,
                                      self.schema, taps, share_s_rows=True)
                out.append((whole.detach(), sft.detach()))
            finally:
                decoder_module.PACK_ON_CPU = False
        self.assertTrue(torch.equal(out[0][0], out[1][0]))
        self.assertTrue(torch.equal(out[0][1], out[1][1]))

    def test_s_row_computed_once_per_group(self):
        from training.fast.batch import collate
        batch = collate(self.records, self.schema, loss_denominator=1, blocks=[i // 4 for i in range(8)],
                        block_tokens=self.block_tokens, share_s_rows=True)
        self.assertEqual(batch['rows_computed'], batch['n_rows'] - 6)
        self.assertEqual(self.rounds[0]['unique_rows'], 2)

    def test_microbatches_accumulate_to_full_update(self):
        taps = [torch.cat([b[i] for b in self.block_taps]) for i in range(3)]
        groups = [rl.Group(block=b, roots=self.records[4 * b:4 * b + 4], utilities=[1., 0., 1., 0.][::(1 if b else -1)])
                  for b in range(2)]
        reference = ts.bias_decoder(ts.tiny_decoder(4), 4).requires_grad_(False)
        denominator = rl.gradient_denominator(rl.DIAGNOSTIC_REDUCTION, roots=8, repairs=0)

        def take(items):
            return [torch.cat([self.block_taps[i][k] for i in items]) for k in range(3)]
        self.decoder.zero_grad()
        for g in groups:
            rl.learning_step([g], actor_taps=take, reference_taps=take, block_tokens=self.block_tokens,
                             actor_decoder=self.decoder, reference_decoder=reference, schema=self.schema,
                             beta=.01, reduction_weight=1., denominator=denominator)
        accumulated = torch.cat([p.grad.reshape(-1) for p in self.decoder.parameters() if p.grad is not None])
        self.decoder.zero_grad()
        rl.learning_step(groups, actor_taps=take, reference_taps=take, block_tokens=self.block_tokens,
                         actor_decoder=self.decoder, reference_decoder=reference, schema=self.schema,
                         beta=.01, reduction_weight=1., denominator=denominator)
        full = torch.cat([p.grad.reshape(-1) for p in self.decoder.parameters() if p.grad is not None])
        self.assertLess(float((accumulated - full).abs().max()), 1e-12)
        self.decoder.zero_grad()


class ExactKL(unittest.TestCase):
    """training.fast.kl closed forms against numeric integration of the trainer's own laws."""

    N = 200000

    def _constants(self, kind, rows, ints):
        import numpy as np
        from training.fast import batch
        out = batch._kind_constants(kind, np.arange(len(rows)), [], np.asarray(ints, np.int64),
                                    np.asarray(rows, np.float64), {}, {}, None)
        out.pop('segments')
        return {k: torch.as_tensor(v) for k, v in out.items()}

    def _numeric(self, kind, law, events, n_defs, x_a, x_r, atoms_of, interval_of, floor=None):
        """sum over atoms + midpoint rule over the interval of p_a (log p_a - log p_r)."""
        import numpy as np
        from training.fast import batch
        totals = []
        for e, row in enumerate(events):
            atoms = atoms_of(row, n_defs[e])
            lo, hi = interval_of(row)
            grid = lo + (np.arange(self.N) + .5) * (hi - lo) / self.N if hi > lo else np.zeros(0)
            values = np.concatenate((np.asarray(atoms, np.float64), grid))
            rows = np.repeat(np.asarray(row, np.float64)[None, :], len(values), axis=0)
            rows[:, 1 if kind == batch.K_LUM else 2] = values
            ints = np.full((len(values), 2), n_defs[e], np.int64)
            c = self._constants(kind, rows, ints)
            c_r = dict(c)
            if floor:
                key = 'log_floor_base' if kind == batch.K_LUM else 'log_floor'
                shift = 0. if kind == batch.K_LUM else c['log_range']
                c_r[key] = torch.maximum(c[key], torch.as_tensor(math.log(floor)) + shift)
            la = law(x_a[e:e + 1].expand(len(values), -1), c)
            lr = law(x_r[e:e + 1].expand(len(values), -1), c_r)
            weight = torch.ones(len(values), dtype=torch.float64)
            weight[len(atoms):] = (hi - lo) / self.N
            totals.append(float((weight * la.exp() * (la - lr)).sum()))
        return torch.tensor(totals, dtype=torch.float64)

    def test_censored_normal_and_conditional(self):
        import numpy as np
        from training.fast import batch, kl, laws
        g = torch.Generator().manual_seed(3)
        # [low, high, value, default_0, default_1, previous, following]
        events = [[-1., 1., .1, 0., 0., -2., 2.], [0., 100., 5., 0., 0., -1., 101.], [-5., 5., 1., 0., 0., -6., 6.],
                  [0., 1., .3, .5, 1., -1., 2.], [0., 1., .3, .25, .25, -1., 2.], [0., 1., .5, .5, 0., .2, .8],
                  [0., 1., .35, .5, 0., .3, .4], [0., 1., .5, 0., .5, -1., .7]]
        n_defs = [0, 1, 1, 2, 2, 1, 1, 2]
        E = len(events)
        span = torch.tensor([r[1] - r[0] for r in events], dtype=torch.float64)
        low = torch.tensor([r[0] for r in events], dtype=torch.float64)

        def heads(seed_shift):
            mean = low + span * (torch.rand(E, dtype=torch.float64, generator=g) * 1.4 - .2)
            log_scale = torch.log(span) + torch.tensor([-8., -4., -2., -3., -1., -3.5, -2.5, -1.5], dtype=torch.float64) \
                + .3 * torch.randn(E, dtype=torch.float64, generator=g)
            logits = torch.randn(E, 3, dtype=torch.float64, generator=g)
            for e, n in enumerate(n_defs):
                logits[e, 1 + n:] = float('-inf')
            return torch.cat((mean[:, None], log_scale[:, None], logits), dim=1)
        x_a, x_r = heads(0), heads(1)
        ints = np.stack((np.asarray(n_defs), np.zeros(E, np.int64)), axis=1)

        def atoms_all(row, n):
            return list(dict.fromkeys((row[0], row[1], *row[3:3 + n])))
        cn = lambda x, c: laws.censored_normal(x[:, 0], x[:, 1], x[:, 2:], c)[0]
        ccn = lambda x, c: laws.conditional_censored_normal(x[:, 0], x[:, 1], x[:, 2:], c)[0]
        for floor in (None, .05):
            c = self._constants(batch.K_CNORM, events, ints)
            c.update({k: torch.as_tensor(v) for k, v in batch._atom_groups(
                np.asarray([r[0] for r in events]), np.asarray([r[1] for r in events]),
                np.asarray([r[3:5] for r in events]), np.asarray(n_defs)).items()})
            c_r = dict(c, log_floor=torch.maximum(c['log_floor'], c['log_range'] + math.log(floor))) if floor else None
            closed = kl.censored_normal(x_a, x_r, c, c_r)
            numeric = self._numeric(batch.K_CNORM, cn, events, n_defs, x_a, x_r, atoms_all,
                                    lambda row: (row[0], row[1]), floor)
            self.assertLess(float(((closed - numeric).abs() / (1 + numeric.abs())).max()), 2e-5, (closed, numeric))
            self.assertGreater(float(closed.min()), -1e-9)
            # conditional law: atoms and interval strictly between the neighbours
            cc = self._constants(batch.K_CCNORM, events, ints)
            cc_r = dict(cc, log_floor=torch.maximum(cc['log_floor'], cc['log_range'] + math.log(floor))) if floor else None
            closed = kl.conditional_censored_normal(x_a, x_r, cc, cc_r)
            numeric = self._numeric(batch.K_CCNORM, ccn, events, n_defs, x_a, x_r,
                                    lambda row, n: [a for a in atoms_all(row, n) if row[5] < a < row[6]],
                                    lambda row: (max(row[0], row[5]), min(row[1], row[6])), floor)
            self.assertLess(float(((closed - numeric).abs() / (1 + numeric.abs())).max()), 2e-5, (closed, numeric))
        # the latent-draw KL is an upper bound, zero for equal policies, and keeps a gradient on a
        # mean that has left the range (where the exact KL is flat)
        c = self._constants(batch.K_CNORM, events, ints)
        c.update({k: torch.as_tensor(v) for k, v in batch._atom_groups(
            np.asarray([r[0] for r in events]), np.asarray([r[1] for r in events]),
            np.asarray([r[3:5] for r in events]), np.asarray(n_defs)).items()})
        upper, tight = kl.latent(batch.K_CNORM, x_a, x_r, c), kl.censored_normal(x_a, x_r, c)
        self.assertTrue(bool((upper >= tight - 1e-9).all()), (upper, tight))
        self.assertLess(float(kl.latent(batch.K_CNORM, x_a, x_a, c).abs().max()), 1e-12)
        far = x_r.clone()
        far[:, 0] = low - 3. * span                   # actor mean three ranges below the lower limit
        far[:, 1] = torch.log(span) - 4.
        far.requires_grad_()
        g_exact, = torch.autograd.grad(kl.censored_normal(far, x_r, c).sum(), far)
        g_latent, = torch.autograd.grad(kl.latent(batch.K_CNORM, far, x_r, c).sum(), far)
        self.assertLess(float(g_exact[:, 0].abs().max()), 1e-6)       # pinned on the limit: nothing pulls
        self.assertTrue(bool((g_latent[:, 0] < 0).all()))            # the bound pulls the mean back up
        # equal policies: zero divergence and zero gradient
        x = x_a.clone().requires_grad_()
        value = kl.censored_normal(x, x_a, c).sum() + kl.conditional_censored_normal(x, x_a, cc).sum()
        grad, = torch.autograd.grad(value, x)
        self.assertLess(abs(float(value.detach())), 1e-10)
        self.assertLess(float(torch.nan_to_num(grad).abs().max()), 1e-8)
        self.assertTrue(bool(torch.isfinite(grad[torch.isfinite(x_a)]).all()))

    def test_luminance_bernoulli_categorical(self):
        import numpy as np
        from training.fast import batch, kl, laws
        g = torch.Generator().manual_seed(4)
        events = [[.3, .5], [0., .2], [.9, .95]]                       # [previous, value]; previous < 1 always
        x_a = torch.tensor([[.5, -2.], [.1, -1.], [1.2, -9.]], dtype=torch.float64)
        x_r = torch.tensor([[.6, -1.5], [-.2, -2.], [.95, -3.]], dtype=torch.float64)
        c = self._constants(batch.K_LUM, events, np.zeros((3, 2), np.int64))
        lum = lambda x, cc: laws.luminance(x[:, 0], x[:, 1], cc)[0]
        for floor in (None, .05):
            c_r = dict(c, log_floor_base=torch.maximum(c['log_floor_base'], torch.as_tensor(math.log(floor)))) if floor else None
            closed = kl.luminance(x_a, x_r, c, c_r)
            numeric = self._numeric(batch.K_LUM, lum, events, [0, 0, 0], x_a, x_r,
                                    lambda row, n: [row[0], 1.], lambda row: (row[0], 1.), floor)
            self.assertLess(float(((closed - numeric).abs() / (1 + numeric.abs())).max()), 2e-5, (closed, numeric))
            self.assertTrue(bool(torch.isfinite(closed).all()) and float(closed.min()) > -1e-9)
        la, lr = torch.randn(7, dtype=torch.float64, generator=g) * 3, torch.randn(7, dtype=torch.float64, generator=g) * 3
        want = torch.distributions.kl_divergence(torch.distributions.Bernoulli(logits=la),
                                                 torch.distributions.Bernoulli(logits=lr))
        self.assertLess(float((kl.bernoulli(la, lr) - want).abs().max()), 1e-12)
        xa, xr = torch.randn(5, 6, dtype=torch.float64, generator=g), torch.randn(5, 6, dtype=torch.float64, generator=g)
        pad = torch.zeros(5, 6, dtype=torch.bool)
        pad[1, 4:] = pad[3, :2] = True
        xa, xr = xa.masked_fill(pad, float('-inf')), xr.masked_fill(pad, float('-inf'))
        want = torch.stack([torch.distributions.kl_divergence(
            torch.distributions.Categorical(logits=xa[i][~pad[i]]), torch.distributions.Categorical(logits=xr[i][~pad[i]]))
            for i in range(5)])
        self.assertLess(float((kl.categorical(xa, xr, pad) - want).abs().max()), 1e-12)


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class PenaltyArms(unittest.TestCase):
    """The experimental penalty arms on sampled traces: the sampled arm is the
    adopted numerator; floor, clip and exact KL do what they say."""

    @classmethod
    def setUpClass(cls):
        Sharing.setUpClass()
        s = cls.s = Sharing
        cls.taps = [torch.cat([b[i] for b in s.block_taps]) for i in range(3)]
        cls.blocks = [i // 4 for i in range(8)]
        cls.reference = ts.bias_decoder(ts.tiny_decoder(4), 4).requires_grad_(False)
        cls.prepared = rl.prepare(s.records, cls.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True)
        with torch.no_grad():
            cls.ref_bank = rl.bank_of(cls.reference, cls.prepared, cls.taps)
        cls.utility = torch.tensor([[1., 0., 1., 0.], [0., 0., 1., 1.]], dtype=torch.float64)

    def _terms(self, **options):
        return rl.trace_terms(rl.bank_of(self.s.decoder, self.prepared, self.taps), self.ref_bank, self.prepared,
                              **options)

    def _grad(self, value):
        self.s.decoder.zero_grad()
        value.backward()
        grad = torch.cat([p.grad.reshape(-1) for p in self.s.decoder.parameters() if p.grad is not None])
        self.s.decoder.zero_grad()
        return grad

    def test_sampled_arm_is_the_adopted_numerator(self):
        s = self.s
        actor, _ = rl.score(s.decoder, s.records, self.blocks, s.block_tokens, s.schema, self.taps)
        with torch.no_grad():
            reference, _ = rl.score(self.reference, s.records, self.blocks, s.block_tokens, s.schema, self.taps)
        groups = [rl.Group(block=b, roots=s.records[4 * b:4 * b + 4], utilities=self.utility[b].tolist())
                  for b in range(2)]
        adopted, _ = rl.microbatch_loss(groups, actor, reference, beta=.01, reduction_weight=1., denominator=1.)
        want = self._grad(adopted)
        terms = self._terms(diagnostics=True)
        self.assertLess(float((terms['actor_whole'] - actor).abs().max()), 1e-10)
        self.assertLess(float((terms['reference_whole'] - reference).abs().max()), 1e-10)
        self.assertTrue(torch.equal(terms['reference_whole'], terms['penalty_reference_whole']))
        reward, penalty, parts = rl.penalized_root_parts(terms, self.utility, beta=.01, penalty='sampled')
        self.assertLess(abs(float(reward + penalty) - float(adopted)), 1e-9 * max(1., abs(float(adopted))))
        got = self._grad(reward + penalty)
        self.assertLess(float((got - want).abs().max()), 1e-9 * max(1., float(want.abs().max())))
        d = (terms['actor_whole'] - terms['reference_whole']).detach()
        self.assertLess(float((terms['d_kind'].sum(dim=1) - d).abs().max()), 1e-9)
        self.assertLess(float((parts['p'].reshape(-1) - d).abs().max()), 1e-12)
        self.assertGreater(float(terms['exact_kl_true'].min()), -1e-9)
        self.assertFalse(terms['exact_kl'].requires_grad)
        # repair cohort: -(raw - beta d) log pi
        rep_u, init_u = torch.tensor([1., 0., 1., 1., 0., 0., 1., 0.], dtype=torch.float64), torch.zeros(8, dtype=torch.float64)
        adopted, _ = rl.repair_loss(terms['actor_whole'], terms['reference_whole'], rep_u, init_u, beta=.01)
        reward, penalty, _ = rl.penalized_repair_parts(terms, rep_u, init_u, beta=.01, penalty='sampled')
        self.assertLess(abs(float(reward + penalty) - 8 * float(adopted)), 1e-9 * max(1., abs(8 * float(adopted))))

    def test_attribution_by_head(self):
        s = self.s
        prepared = rl.prepare(s.records, self.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True, labels=True)
        with torch.no_grad():
            ref_bank = rl.bank_of(self.reference, prepared, self.taps)
            terms = rl.trace_terms(rl.bank_of(s.decoder, prepared, self.taps), ref_bank, prepared, diagnostics=True)
        d = (terms['actor_whole'] - terms['reference_whole'])
        heads = terms['attribution']['heads']
        self.assertAlmostEqual(float(heads['sum'].sum()), float(d.sum()), places=8)
        self.assertEqual(int(heads['events'].sum()), int(terms['n_kind'].sum()))
        names, operations = [h.name for h in s.schema.heads], list(s.schema.operations)
        summary = rl.attribution_summary([terms['attribution']], names, operations)
        self.assertAlmostEqual(sum(r['share_of_abs_d'] for r in summary['by_head']), 1., delta=.5)
        top = summary['top_decisions']
        self.assertAlmostEqual(abs(top[0]['d']), float(terms['decision_abs_max'].max()), places=9)
        self.assertTrue(all(abs(a['d']) >= abs(b['d']) for a, b in zip(top, top[1:])))
        for row in top:
            self.assertAlmostEqual(row['d'], row['actor_log_prob'] - row['reference_log_prob'], places=9)
            self.assertIn(row['head'], names)
            if 'actor_sigma' in row:
                self.assertGreater(row['actor_sigma'], 0.)
                self.assertGreater(row['reference_sigma'], 0.)

    def test_floor_clip_and_exact(self):
        base = self._terms(diagnostics=True)
        floored = self._terms(floor=.5, diagnostics=True)
        self.assertTrue(torch.equal(floored['reference_whole'], base['reference_whole']))       # d is unchanged
        self.assertGreater(float((floored['penalty_reference_whole'] - base['reference_whole']).abs().max()), 1e-6)
        self.assertLess(float((floored['exact_kl_true'] - base['exact_kl_true']).abs().max()), 1e-12)
        clipped = self._terms(clip=.5)
        events = base['n_kind'].sum(dim=1)
        self.assertTrue(bool((clipped['clipped'].abs() <= .5 * events + 1e-12).all()))
        wide = self._terms(clip=1e9)
        d = (base['actor_whole'] - base['reference_whole']).detach()
        self.assertLess(float((wide['clipped'] - d).abs().max()), 1e-9)
        exact = self._terms(exact=True)
        self.assertTrue(exact['exact_kl'].requires_grad)
        from training.fast.batch import K_CARD
        self.assertLess(float((exact['sampled_rest'] - base['d_kind'][:, K_CARD]).abs().max()), 1e-9)
        reward, penalty, parts = rl.penalized_root_parts(exact, self.utility, beta=.01, penalty='exact')
        cross = rl.penalized_root_parts(exact, self.utility, beta=.01, penalty='exact_cross')[2]['p']
        self.assertLess(float((cross - parts['p'] - exact['exact_kl'].detach().view(2, 4)).abs().max()), 1e-12)
        pathwise = self._grad(.01 * exact['exact_kl'].sum())
        self.assertGreater(float(pathwise.abs().max()), 0.)
        # an actor equal to the reference: no divergence and no pull
        same = rl.trace_terms(rl.bank_of(self.reference.requires_grad_(True), self.prepared, self.taps), self.ref_bank,
                              self.prepared, exact=True)
        self.assertLess(float(same['exact_kl'].abs().max()), 1e-9)
        same['exact_kl'].sum().backward()
        grads = [p.grad for p in self.reference.parameters() if p.grad is not None]
        self.assertLess(max(float(g.abs().max()) for g in grads), 1e-7)
        self.reference.zero_grad()
        self.reference.requires_grad_(False)


class CentreBound(unittest.TestCase):
    """The experimental centre bound (laws.CENTRE_BOUND): one definition for the scored law, the
    exact/latent KL and the sampler; off by default; the gradient passes straight through."""

    def tearDown(self):
        from training.fast import laws
        laws.CENTRE_BOUND = None

    @staticmethod
    def _clamped(x, low, high, floor, k):
        sigma = torch.maximum(x[:, 1], floor).exp()
        y = x.clone()
        y[:, 0] = torch.minimum(torch.maximum(x[:, 0], low - k * sigma), high + k * sigma)
        return y

    def test_laws_and_kl_equal_the_unbounded_forms_at_the_bounded_centre(self):
        import numpy as np
        from training.fast import batch, kl, laws
        helper = ExactKL('test_luminance_bernoulli_categorical')
        inf = float('-inf')
        # [low, high, value, default_0, default_1, previous, following]
        events = [[-1., 1., 1., 0., 0., -2., 2.], [0., 1., .3, .5, 1., -1., 2.], [0., 1., .5, .5, 0., .2, .8],
                  [-2., 3., -2., 0., 0., -3., 4.]]
        n_defs = [0, 2, 1, 0]
        ints = np.stack((np.asarray(n_defs), np.zeros(4, np.int64)), axis=1)
        x_a = torch.tensor([[1.8, math.log(.1), 0., inf, inf], [-.7, math.log(.05), .2, -.3, .1],
                            [1.4, math.log(.2), 0., .5, inf], [-9., math.log(.2), 0., inf, inf]], dtype=torch.float64)
        x_r = torch.tensor([[.2, math.log(.3), 0., inf, inf], [1.5, math.log(.1), -.1, .4, 0.],
                            [.5, math.log(.2), .3, 0., inf], [.6, math.log(.2), 0., inf, inf]], dtype=torch.float64)
        c = helper._constants(batch.K_CNORM, events, ints)
        c.update({k: torch.as_tensor(v) for k, v in batch._atom_groups(
            np.asarray([r[0] for r in events]), np.asarray([r[1] for r in events]),
            np.asarray([r[3:5] for r in events]), np.asarray(n_defs)).items()})
        cc = helper._constants(batch.K_CCNORM, events, ints)
        forms = {'law': lambda a, r: laws.censored_normal(a[:, 0], a[:, 1], a[:, 2:], c)[0],
                 'conditional law': lambda a, r: laws.conditional_censored_normal(a[:, 0], a[:, 1], a[:, 2:], cc)[0],
                 'exact kl': lambda a, r: kl.censored_normal(a, r, c),
                 'conditional kl': lambda a, r: kl.conditional_censored_normal(a, r, cc),
                 'latent kl': lambda a, r: kl.latent(batch.K_CNORM, a, r, c)}
        k = 1.
        centre = x_a[:, 0]
        self.assertIs(laws.bound_centre(centre, x_a[:, 1].exp(), c['low'], c['high']), centre)   # off: untouched
        free = {name: f(x_a, x_r) for name, f in forms.items()}
        ya, yr = (self._clamped(x, c['low'], c['high'], c['log_floor'], k) for x in (x_a, x_r))
        want = {name: f(ya, yr) for name, f in forms.items()}
        laws.CENTRE_BOUND = k
        for name, f in forms.items():
            got = f(x_a, x_r)
            self.assertLess(float((got - want[name]).abs().max()), 1e-12, name)
            self.assertGreater(float((got - free[name]).abs().max()), 1e-3, name)       # the bound did something
        # the latent KL stays an upper bound of the exact KL under the bound
        self.assertTrue(bool((forms['latent kl'](x_a, x_r) >= forms['exact kl'](x_a, x_r) - 1e-9).all()))
        # a centre inside the range is not touched
        inside = x_r[2:3]
        self.assertTrue(torch.equal(laws.bound_centre(inside[:, 0], inside[:, 1].exp(), c['low'][2:3], c['high'][2:3]),
                                    inside[:, 0]))
        # luminance: the field range [0, 1]
        lum_events = [[.3, .5], [0., 1.]]
        cl = helper._constants(batch.K_LUM, lum_events, np.zeros((2, 2), np.int64))
        la = torch.tensor([[1.9, -2.], [-.8, -1.]], dtype=torch.float64)
        lr = torch.tensor([[.6, -1.5], [.4, -2.]], dtype=torch.float64)
        zero, one = torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64)
        floor = torch.maximum(cl['log_floor_base'], cl['log_floor'])
        got = (laws.luminance(la[:, 0], la[:, 1], cl)[0], kl.luminance(la, lr, cl), kl.latent(batch.K_LUM, la, lr, cl))
        laws.CENTRE_BOUND = None
        ya, yr = (self._clamped(x, zero, one, floor, k) for x in (la, lr))
        want = (laws.luminance(ya[:, 0], ya[:, 1], cl)[0], kl.luminance(ya, yr, cl), kl.latent(batch.K_LUM, ya, yr, cl))
        for a, b in zip(got, want):
            self.assertLess(float((a - b).abs().max()), 1e-12)

    def test_limit_probability_is_capped_and_the_gradient_passes(self):
        import numpy as np
        from training.fast import batch, laws
        helper = ExactKL('test_luminance_bernoulli_categorical')
        inf = float('-inf')
        events = [[0., 1., 1., 0., 0., -1., 2.], [-2., 3., -2., 0., 0., -3., 4.]]       # the value is on a limit
        c = helper._constants(batch.K_CNORM, events, np.zeros((2, 2), np.int64))
        x = torch.tensor([[5., math.log(.1), 0., inf, inf], [-9., math.log(.2), 0., inf, inf]],
                         dtype=torch.float64, requires_grad=True)
        law = lambda: laws.censored_normal(x[:, 0], x[:, 1], x[:, 2:], c)[0]
        free = law()
        grad, = torch.autograd.grad(free.sum(), x)
        self.assertLess(float(free.abs().max()), 1e-9)                    # pinned: the limit has probability one
        self.assertLess(float(grad[:, 0].abs().max()), 1e-9)              # and nothing moves the centre
        laws.CENTRE_BOUND = 1.5
        bounded = law()
        cap = float(torch.special.log_ndtr(torch.tensor(1.5, dtype=torch.float64)))
        self.assertLess(float((bounded - cap).abs().max()), 1e-12)        # at most Phi(k) on the limit
        grad, = torch.autograd.grad(bounded.sum(), x)
        self.assertGreater(float(grad[0, 0]), 1e-3)                       # straight-through: the centre still
        self.assertLess(float(grad[1, 0]), -1e-3)                         # receives the law's gradient

    def test_sampler_draws_from_the_bounded_law(self):
        from types import SimpleNamespace
        from training.fast import laws, sampler
        n, k = 200000, 1.
        raw = torch.tensor([[7., math.log(.2), 0.]], dtype=torch.float64).expand(n, -1)
        constants = {'low': torch.tensor([0.], dtype=torch.float64), 'high': torch.tensor([1.], dtype=torch.float64),
                     'floor': torch.tensor([math.log(1e-3)], dtype=torch.float64),
                     'defaults': torch.zeros((1, 0), dtype=torch.float64)}
        head = SimpleNamespace(low=0., high=1., defaults=())
        draw = lambda: (sampler.sample_normal_rows(raw, constants, None, torch.Generator().manual_seed(1))[0],
                        sampler.sample_normal(raw, head, torch.Generator().manual_seed(1)))
        for value in draw():
            self.assertEqual(float((value == 1.).double().mean()), 1.)    # unbounded: always the limit
        laws.CENTRE_BOUND = k
        bounded = draw()
        laws.CENTRE_BOUND = None
        moved = raw.clone()
        moved[:, 0] = 1. + k * .2
        for value, same in zip(bounded, (sampler.sample_normal_rows(moved, constants, None,
                                                                    torch.Generator().manual_seed(1))[0],
                                         sampler.sample_normal(moved, head, torch.Generator().manual_seed(1)))):
            self.assertLess(float((value - same).abs().max()), 1e-12)     # = the unbounded law at the bounded centre
            share = float((value == 1.).double().mean())
            self.assertAlmostEqual(share, float(torch.special.ndtr(torch.tensor(k, dtype=torch.float64))), delta=.005)


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class BrushArms(unittest.TestCase):
    """Grouped penalty weights and the teacher-forced probe (brush-mask test)."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        from training.fast.batch import K_CNORM
        PenaltyArms.setUpClass()
        a = cls.a = PenaltyArms
        s = cls.s = a.s
        cls.prepared = rl.prepare(s.records, a.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True, labels=True)
        labels = cls.prepared['census_host']
        head, kind = np.asarray(labels['head']), np.asarray(labels['kind'])
        sliders = head[kind == K_CNORM]
        cls.slider = int(np.bincount(sliders).argmax())            # the most frequent slider head
        cls.labels = labels
        with torch.no_grad():
            cls.ref_bank = rl.bank_of(a.reference, cls.prepared, a.taps)
            cls.actor_bank = rl.bank_of(s.decoder, cls.prepared, a.taps)

    def test_grouped_penalty_averages_within_a_mask_and_head(self):
        import numpy as np
        a, s, h = self.a, self.s, self.slider
        head, target, record = (np.asarray(self.labels[k]) for k in ('head', 'target', 'record'))
        mine = head == h
        groups = len({(r, t) for r, t in zip(record[mine], target[mine])})
        self.assertGreater(int(mine.sum()), groups)                 # some group has several decisions
        grouped = rl.prepare(s.records, a.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True, group_heads=[h])
        weights = rl.group_weights(grouped, [h])
        total = sum(float(w[np.asarray(head)[np.asarray(c['members_host'])] == h].sum())
                    for c, w in zip(grouped['bank']['kinds'], weights) if w is not None)
        self.assertAlmostEqual(total, groups, places=9)             # each group's weights sum to one
        for c, w in zip(grouped['bank']['kinds'], weights):
            if w is not None:
                other = np.asarray(head)[np.asarray(c['members_host'])] != h
                self.assertTrue(bool((w[other] == 1.).all()))
                self.assertTrue(torch.equal(c['penalty_weight'], torch.from_numpy(w)))
        self.assertEqual(rl.head_decisions(grouped, [h]), (int(mine.sum()), len(set(record[mine].tolist()))))
        plain = rl.trace_terms(self.actor_bank, self.ref_bank, self.prepared, latent=True, diagnostics=True)
        with torch.no_grad():
            ref = rl.bank_of(a.reference, grouped, a.taps)
        terms = rl.trace_terms(rl.bank_of(s.decoder, grouped, a.taps), ref, grouped, latent=True, diagnostics=True)
        self.assertTrue(terms['exact_kl'].requires_grad)
        self.assertLess(float((terms['exact_kl_true'] - plain['exact_kl_true']).abs().max()), 1e-12)   # diagnostics unweighted
        self.assertLess(float((terms['actor_whole'] - plain['actor_whole']).abs().max()), 1e-12)
        self.assertTrue(bool((terms['exact_kl'] <= plain['exact_kl'] + 1e-12).all()))
        self.assertGreater(float((plain['exact_kl'] - terms['exact_kl']).max()), 1e-9)
        # by hand: sum of weight x per-decision latent KL of one record
        from training.fast import kl as kl_module
        want = torch.zeros(grouped['records'], dtype=torch.float64)
        actor = rl.bank_of(s.decoder, grouped, a.taps).detach()
        for c in grouped['bank']['kinds']:
            if 'index' not in c:
                continue
            x_a = actor.index_select(0, c['index'].reshape(-1)).view(c['index'].shape).double()
            x_r = ref.index_select(0, c['index'].reshape(-1)).view(c['index'].shape).double()
            if 'pad' in c:
                x_a, x_r = torch.where(c['pad'], c['pad_value'], x_a), torch.where(c['pad'], c['pad_value'], x_r)
            value = kl_module.latent(c['kind'], x_a, x_r, c, c)
            if value is not None:
                want.index_add_(0, c['record'], value * c.get('penalty_weight', torch.ones_like(value)))
        self.assertLess(float((terms['exact_kl'].detach() - want).abs().max()), 1e-10)
        # no grouped head: the plain penalty
        none = rl.prepare(s.records, a.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True, group_heads=[])
        self.assertTrue(all('penalty_weight' not in c for c in none['bank']['kinds']))

    def test_reward_cap_weighs_one_edits_capped_decisions_as_at_most_the_cap(self):
        """EXPERIMENTAL reward cap (stress test): only the reward part of the loss changes."""
        import numpy as np
        a, s, h = self.a, self.s, self.slider
        head, record = (np.asarray(self.labels[k]) for k in ('head', 'record'))
        mine = head == h
        per_record = np.bincount(record[mine], minlength=self.prepared['records'])
        cap = 1.
        self.assertGreater(int(per_record.max()), cap)                 # some record is over the cap
        capped = rl.prepare(s.records, a.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True, labels=True,
                            reward_cap=([h], cap))
        weights = rl.reward_cap_weights(capped, [h], cap)
        total = np.zeros(self.prepared['records'])
        for c, w in zip(capped['bank']['kinds'], weights):
            if w is None:
                continue
            members = np.asarray(c['members_host'])
            self.assertTrue(bool((w[head[members] != h] == 1.).all()))      # other decisions keep weight one
            np.add.at(total, record[members][head[members] == h], w[head[members] == h])
            self.assertTrue(torch.equal(c['reward_weight'], torch.from_numpy(w)))
        np.testing.assert_allclose(total, np.minimum(per_record, cap), atol=1e-12)
        with torch.no_grad():
            ref = rl.bank_of(a.reference, capped, a.taps)
        bank = rl.bank_of(s.decoder, capped, a.taps)
        terms = rl.trace_terms(bank, ref, capped, latent=True, diagnostics=True)
        plain = rl.trace_terms(self.actor_bank, self.ref_bank, self.prepared, latent=True, diagnostics=True)
        self.assertNotIn('actor_reward_whole', plain)
        self.assertLess(float((terms['actor_whole'] - plain['actor_whole']).abs().max()), 1e-12)
        self.assertLess(float((terms['exact_kl'] - plain['exact_kl']).abs().max()), 1e-12)     # penalty untouched
        self.assertGreater(float((terms['actor_reward_whole'] - terms['actor_whole']).abs().max()), 1e-9)
        G = self.prepared['records'] // 4
        utility = torch.tensor([[1., 0., 1., 1.]] * G, dtype=torch.float64)
        reward, penalty_part, parts = rl.penalized_root_parts(terms, utility, beta=.01, penalty='latent')
        reward0, penalty0, _ = rl.penalized_root_parts(plain, utility, beta=.01, penalty='latent')
        self.assertLess(abs(float(penalty_part - penalty0)), 1e-10)
        a_u = parts['advantage_reward']
        self.assertLess(abs(float(reward + (a_u * terms['actor_reward_whole'][:4 * G].view(G, 4)).sum())), 1e-10)
        self.assertGreater(abs(float(reward - reward0)), 1e-9)
        # the injected term is the reward part of one edit with the given coefficient
        term, whole = rl.injected_reward_term(terms, -1.)
        self.assertLess(abs(float(term - terms['actor_reward_whole'].sum())), 1e-10)
        term0, _ = rl.injected_reward_term(plain, .5)
        self.assertLess(abs(float(term0 + .5 * plain['actor_whole'].sum())), 1e-10)
        # a cap above every record's count changes nothing
        loose = rl.prepare(s.records, a.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True, labels=True,
                           reward_cap=([h], 1e9))
        same = rl.trace_terms(rl.bank_of(s.decoder, loose, a.taps), ref, loose, latent=True)
        self.assertLess(float((same['actor_reward_whole'] - same['actor_whole']).abs().max()), 1e-12)

    def test_replay_kl_and_stratified_plan(self):
        a, s = self.a, self.s
        plain = rl.prepare(s.records, a.blocks, s.block_tokens, s.schema, 'cpu', kl_atoms=True)
        with torch.no_grad():
            ref = rl.bank_of(a.reference, plain, a.taps)
        bank = rl.bank_of(s.decoder, plain, a.taps)
        value = rl.replay_kl(bank, ref, plain)
        want = rl.trace_terms(bank, ref, plain, latent=True)['exact_kl']
        self.assertTrue(value.requires_grad)
        self.assertLess(float((value - want).abs().max()), 1e-10)          # the latent penalty, on fixed traces
        self.assertGreater(float(value.min()), 0.)
        s.decoder.zero_grad()
        value.sum().backward()
        self.assertGreater(max(float(p.grad.abs().max()) for p in s.decoder.parameters() if p.grad is not None), 0.)
        s.decoder.zero_grad()
        self.assertLess(float(rl.replay_kl(ref, ref, plain).abs().max()), 1e-9)
        plan = rl.StratifiedPlan(10, 3, 6, 4, [7, 8, 9, 2], 2)
        self.assertEqual(plan.denominators, [6, 6, 6])
        members = [[i for u, ids in plan.keys if u == update for i in ids] for update in range(3)]
        self.assertEqual(members, [[7, 8, 0, 1, 2, 3], [9, 2, 4, 5, 6, 7], [7, 8, 8, 9, 0, 1]])
        self.assertEqual([len(ids) for _, ids in plan.keys], [4, 2] * 3)
        with self.assertRaises(ValueError):
            rl.StratifiedPlan(10, 1, 4, 2, [], 2)

    def test_probe_statistics(self):
        import numpy as np
        h = self.slider
        name = self.s.schema.heads[h].name
        out = rl.probe_stats([(self.actor_bank, self.ref_bank, self.prepared)], {name: [h]})
        terms = rl.trace_terms(self.actor_bank, self.ref_bank, self.prepared, diagnostics=True)
        self.assertEqual(out['traces'], 8)
        self.assertEqual(out[name]['decisions'], int((np.asarray(self.labels['head']) == h).sum()))
        self.assertEqual(out['all'], out[name])
        self.assertAlmostEqual(out['exact_kl_per_trace']['mean'], float(terms['exact_kl_true'].mean()), places=9)
        self.assertAlmostEqual(out['exact_kl_per_trace']['max'], float(terms['exact_kl_true'].max()), places=9)
        per_decision = out['exact_kl_per_decision_of_trace']
        self.assertGreater(per_decision['decisions_per_trace_mean'], 1.)
        self.assertLess(per_decision['max'], out['exact_kl_per_trace']['max'])
        self.assertAlmostEqual(per_decision['mean'] * per_decision['decisions_per_trace_mean'],
                               out['exact_kl_per_trace']['mean'], delta=out['exact_kl_per_trace']['mean'])
        self.assertGreater(out[name]['distance_sigma_mean'], 0.)
        self.assertGreater(out[name]['exact_kl_per_decision_mean'], 0.)
        self.assertLessEqual(out['exact_kl_heads_per_trace']['mean'], out['exact_kl_per_trace']['mean'] + 1e-12)
        for key in ('centre_outside_range_share', 'raw_centre_outside_range_share', 'limit_probability_mean'):
            self.assertTrue(0. <= out[name][key] <= 1.)
        self.assertEqual(out[name]['centre_outside_range_share'], out[name]['raw_centre_outside_range_share'])
        # two parts are pooled; an actor equal to the reference has not moved
        same = rl.probe_stats([(self.ref_bank, self.ref_bank, self.prepared)] * 2, {name: [h]})
        self.assertEqual(same['traces'], 16)
        self.assertEqual(same[name]['decisions'], 2 * out[name]['decisions'])
        self.assertLess(same[name]['distance_sigma_max'], 1e-12)
        self.assertLess(abs(same['exact_kl_per_trace']['max']), 1e-9)
        self.assertEqual(same[name]['centre_outside_range_share'], same[name]['reference_centre_outside_range_share'])
        # with a centre bound the reported centre is the bounded one
        from training.fast import laws
        try:
            laws.CENTRE_BOUND = 0.
            bounded = rl.probe_stats([(self.actor_bank, self.ref_bank, self.prepared)], {name: [h]})
        finally:
            laws.CENTRE_BOUND = None
        self.assertEqual(bounded[name]['centre_outside_range_share'], 0.)
        self.assertEqual(bounded[name]['raw_centre_outside_range_share'], out[name]['raw_centre_outside_range_share'])


class Backbone(unittest.TestCase):
    def test_one_pass_per_photo_equals_per_record(self):
        from training.fast.test_backbone import IMAGE, item, tiny_model
        from training.fast.backbone import backbone_taps, pad_inputs
        qwen = tiny_model().double()
        photos = [item([5, 6, 7], 4, 4, [8, 9], 1), item([5], 4, 8, [8, 9, 10], 2)]
        for p in photos:
            p['pixel_values'] = p['pixel_values'].double()
        once, _ = pad_inputs(photos, image_token_id=IMAGE)
        repeated, _ = pad_inputs([photos[i // 4] for i in range(8)], image_token_id=IMAGE)
        a = backbone_taps(qwen, once, (0, 2, 4))
        b = backbone_taps(qwen, repeated, (0, 2, 4))
        lengths = [int(p['input_ids'].shape[0]) for p in photos]
        for x, y in zip(a, b):
            blocks = list(torch.split(x, lengths))
            expanded = torch.cat([blocks[i // 4] for i in range(8)])
            self.assertLess(float((expanded - y).abs().max()), 1e-10)


if __name__ == '__main__':
    unittest.main()
