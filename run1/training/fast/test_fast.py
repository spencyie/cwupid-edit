"""CPU parity: fast batched decoder/loss vs the original SharedDecoder + laws.

Builds synthetic teacher-forced traces with the ORIGINAL decoder, TraceSession
and law classes (all seven laws, prefixes, V rasters, multi-stage rows),
compiles them with fast.records, and checks per-original loss, whole-trace
log-probability and parameter gradients in float64. No photos, models or
native renderer are used.

Run: python -m unittest training.fast.test_fast  (from the repo root)
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import random
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
OPEN_ITEMS = ROOT / 'research/jarvisevo_successor/units_translation_20261016/open_items'
if str(OPEN_ITEMS) not in sys.path:
    sys.path.insert(0, str(OPEN_ITEMS))

from policy_decoder_v1 import MemoryBank, PrefixDecision, QueryKey, SharedDecoder  # noqa: E402
from policy_decoder_v1 import raster as raster_module  # noqa: E402
from policy_decoder_v1.core import DecoderConfig, HeadSpec, OperationSpec  # noqa: E402
from policy_probability_v1.conditional import ConditionalCensoredNormal, LuminanceCensoring  # noqa: E402
from policy_probability_v1.distributions import CensoredNormal  # noqa: E402
from policy_probability_v1.trace import TraceSession, completion_bound  # noqa: E402
from policy_curve_events_v1.events import ordered_integer_category  # noqa: E402
from policy_symbols_v1.binding import ALIASES  # noqa: E402
from action_units_v2 import digest  # noqa: E402

from training.fast import laws  # noqa: E402
from training.fast.batch import DecoderSchema, collate  # noqa: E402
from training.fast.decoder import decoder_outputs, outputs_from_raws, stage_nll, to_torch  # noqa: E402
from training.fast.records import stage_raw_rows  # noqa: E402
from training.fast.records import compile_result  # noqa: E402

DTYPE = torch.float64
SHA = lambda text: hashlib.sha256(text.encode()).hexdigest()  # noqa: E731
LIMITS = {'calls': 128, 'points': 1024, 'masks': 16}


def config():
    heads = (
        HeadSpec('pres', 'presence', ('S',)),
        HeadSpec('cat', 'categorical', ('S', 'T1'), values=('a', 'b', ('x', 'y'), 3, 'e')),
        HeadSpec('tkind', 'categorical', ('T1',), values=('leaf', 'combine')),
        HeadSpec('knot', 'knot_vector', ('G',), size=12, minimum=2, maximum=5),
        HeadSpec('knot7', 'knot_vector', ('G',), size=7, minimum=1, maximum=3),
        HeadSpec('lum', 'normal', ('G',), low=0., high=1.),
        HeadSpec('ordy', 'categorical', ('V',), values=tuple(range(10))),
        HeadSpec('uni', 'uniform_integer', ('V',), low=0, high=99),
        HeadSpec('norm', 'normal', ('V',), low=-1., high=2., defaults=(.5,)),
        HeadSpec('norm0', 'normal', ('V',), low=0., high=1.),
        HeadSpec('edge', 'normal', ('V',), low=0., high=4., defaults=(0.,)),
        HeadSpec('split', 'normal', ('V',), low=0., high=100., defaults=(50.,)),
    )
    ops = (OperationSpec('mask', True, True), OperationSpec('opA', True, True), OperationSpec('opB', True, False))
    return DecoderConfig(memory_width=8, memory_layers=(0, 2, 3), width=16, layers=2, attention_heads=4,
                         feedforward_width=24, operations=ops, heads=heads).checked()


def make_raster(source_sha, structural_sha, slots, rng):
    masks = []
    for slot in slots:
        mask_sha = SHA('mask%d' % slot)
        masks.append({'name': ALIASES[slot], 'slot': slot,
                      'features': [rng.uniform(-1, 1) for _ in raster_module.FEATURES],
                      'canonical_mask_sha256': mask_sha,
                      'runtime_receipt': {'canonical_mask_sha256': mask_sha, 'source_sha256': SHA('frame')}})
    packet = {'recipe': raster_module.RECIPE, 'feature_names': list(raster_module.FEATURES),
              'source_sha256': source_sha, 'structural_program_sha256': structural_sha,
              'transformed_source_sha256': SHA('frame'), 'masks': masks}
    return raster_module.RasterObservation(packet, _construct=raster_module._CONSTRUCT)


def build_record(decoder, seed, tokens):
    """Run the original decoder + laws for one synthetic teacher-forced trace."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    taps = max(decoder.config.memory_layers) + 1
    hidden = tuple(torch.randn(1, tokens, decoder.config.memory_width, dtype=DTYPE, requires_grad=True)
                   for _ in range(taps))
    source = SHA('source%d' % seed)
    memory = MemoryBank(hidden, torch.ones(1, tokens, dtype=torch.bool), role='editor',
                        component_sha256=SHA('component'), context_sha256=SHA('context%d' % seed),
                        source_sha256=source)
    heads = {h.name: h for h in decoder.config.heads}
    trace = TraceSession(SHA('grammar'), SHA('dist'), anchor=decoder.query_head.weight.sum() * 0)
    prefix, plans, stage_raws = [], [], {}
    raster = None

    def forward(stage, queries, **options):
        raws = decoder(stage, (tuple(queries),), memory, prefixes=(tuple(prefix),), **options)[0]
        plans.append({'stage': stage, 'queries': [asdict(q) for q in queries],
                      'prior_events': [asdict(p)
                                       for p in prefix]})
        stage_raws[stage] = raws
        return raws

    def decide(stage, query, law, value, committed):
        trace.decision(query.event_path(stage), stage, law, teacher_forced=True, observed=value)
        committed.append(PrefixDecision(stage, query, value))

    # S: presence/categorical, including unscored (unchosen) queries.
    s_queries = [QueryKey('pres', 'opA', slot, record_index=rng.randrange(3)) for slot in (-1, 0, 1)]
    s_queries += [QueryKey('cat', 'opA', -1, component_index=1), QueryKey('cat', 'opB', -1),
                  QueryKey('pres', 'opB', -1, record_index=7)]
    raws = forward('S', s_queries)
    committed = []
    for q, raw in zip(s_queries[:5], raws[:5]):
        head = heads[q.head]
        value = rng.random() < .5 if head.kind == 'presence' else rng.choice(head.values)
        decide('S', q, head.distribution(raw), value, committed)
    trace.checkpoint('S', completion_bound(LIMITS, operation_calls=0, masks=1, fixed_points=0))
    prefix.extend(committed)

    # T1: tree queries at depth one.
    t_queries = [QueryKey('tkind', 'mask', slot, tree_path=(i,)) for slot, i in ((0, 0), (0, 1), (1, 2))]
    t_queries.append(QueryKey('cat', 'mask', 1, tree_path=(3,)))
    raws = forward('T1', t_queries)
    committed = []
    for q, raw in zip(t_queries, raws):
        decide('T1', q, heads[q.head].distribution(raw), rng.choice(heads[q.head].values), committed)
    # Node-shared decisions: one output, separate events with their own record index.
    shared_raw = raws[0]
    for index in (1, 2):
        q = QueryKey('tkind', 'mask', 0, tree_path=(0,), record_index=index)
        decide('T1', q, heads['tkind'].distribution(shared_raw), rng.choice(heads['tkind'].values), committed)
    trace.checkpoint('T1', completion_bound(LIMITS, operation_calls=0, masks=1, fixed_points=0))
    prefix.extend(committed)

    # G: knot vectors and ordered luminance thresholds conditioned on priors.
    g_queries = [QueryKey('knot', 'mask', 0, record_index=i) for i in range(2)]
    g_queries += [QueryKey('knot7', 'mask', 0, record_index=5 + i) for i in range(2)]
    g_queries += [QueryKey('lum', 'mask', 1, record_index=i) for i in range(4)]
    raws = forward('G', g_queries)
    committed, previous = [], 0.
    for q, raw in zip(g_queries, raws):
        if q.head in ('knot', 'knot7'):
            head = heads[q.head]
            on = set(rng.sample(range(head.size), rng.randint(head.minimum, head.maximum)))
            decide('G', q, head.distribution(raw), tuple(i in on for i in range(head.size)), committed)
        else:
            choice = rng.random()
            value = previous if choice < .25 else 1. if choice < .4 else previous + (1 - previous) * rng.uniform(.05, .9)
            decide('G', q, LuminanceCensoring(previous, raw[0], raw[1]), value, committed)
            previous = value
    trace.checkpoint('G', completion_bound(LIMITS, operation_calls=0, masks=1, fixed_points=0))
    prefix.extend(committed)

    # V: rasters, ordered categorical, uniform, censored normals, splits.
    structural_sha = SHA('structural%d' % seed)
    raster = make_raster(source, structural_sha, (0, 1), rng)
    v_queries = [QueryKey('ordy', 'opA', -1, record_index=i) for i in range(3)]
    v_queries += [QueryKey('uni', 'opA', -1), QueryKey('norm', 'opA', 0), QueryKey('norm', 'opA', 1),
                  QueryKey('norm0', 'opA', -1), QueryKey('edge', 'opA', -1)]
    v_queries += [QueryKey('split', 'opA', -1, record_index=i) for i in range(3)]
    raws = forward('V', v_queries, rasters=(raster,), structural_program_sha256=(structural_sha,))
    committed, prev_y, splits = [], None, [0., 30., 70., 100.]
    for q, raw in zip(v_queries, raws):
        if q.head == 'ordy':
            law = ordered_integer_category(raw, low=0, high=9, previous=prev_y)
            prev_y = rng.choice(law.values)
            decide('V', q, law, prev_y, committed)
        elif q.head == 'uni':
            decide('V', q, heads['uni'].distribution(raw), rng.randint(0, 99), committed)
        elif q.head in ('norm', 'norm0', 'edge'):
            head = heads[q.head]
            pick = rng.random()
            atoms = [head.low, head.high, *head.defaults]
            value = rng.choice(atoms) if pick < .5 else rng.uniform(head.low + .01, head.high - .01)
            decide('V', q, head.distribution(raw), value, committed)
        else:
            i = q.record_index
            base = CensoredNormal(0., 100., raw[0], raw[1], defaults=(50.,), atom_logits=raw[2:])
            previous, following = splits[i], splits[i + 2] if i + 2 < len(splits) else 100.
            law = ConditionalCensoredNormal(base, previous, following)
            value = 50. if previous < 50. < following and rng.random() < .4 else rng.uniform(previous + .1, following - .1)
            decide('V', q, law, value, committed)
    trace.finish()
    scores = trace.scores()
    result = {'plans': plans, 'trace': trace.finish(), 'raster_observation': raster.body, 'literal_prefix': list(prefix),
              'stage_raws': stage_raws, 'scores': scores, 'terminal': 'complete', 'executable': True}
    return result, memory


class FastParity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = SharedDecoder(config()).to(DTYPE).eval()
        self.schema = DecoderSchema.from_decoder(self.decoder)

    def _fast(self, items):
        records = [compile_result(result, self.decoder.config, pair_id=str(i),
                                  tokens={'input_ids': list(range(memory.hidden_states[0].shape[1])),
                                          'image_grid_thw': [1, 1, 1]})
                   for i, (result, memory) in enumerate(items)]
        batch = to_torch(collate(records, self.schema, loss_denominator=len(records), bucket_ratio=1.2))
        taps = [torch.cat([memory.hidden_states[i][0] for _, memory in items])
                for i in self.decoder.config.memory_layers]
        outputs = decoder_outputs(self.decoder, batch, taps)
        return stage_nll(outputs, batch), outputs, batch

    def test_losses_and_gradients_match_original(self):
        items = [build_record(self.decoder, seed, tokens) for seed, tokens in ((1, 5), (2, 9), (3, 3))]
        (loss, sft, whole), _, _ = self._fast(items)
        for i, (result, _) in enumerate(items):
            for got, want in ((sft[i], result['scores']['sft_loss']), (whole[i], result['scores']['whole_log_prob'])):
                got, want = float(got.detach()), float(want.detach())
                self.assertLess(abs(got - want), 1e-10 * (1 + abs(want)), (i, got, want))
        parameters = [p for p in self.decoder.parameters()]
        hidden = [h for _, memory in items for h in memory.hidden_states]
        reference = sum(result['scores']['sft_loss'] for result, _ in items) / len(items)
        expected = torch.autograd.grad(reference, parameters + hidden, allow_unused=True)
        actual = torch.autograd.grad(loss, parameters + hidden, allow_unused=True)
        compared = 0
        for e, a in zip(expected, actual):
            if e is None:
                self.assertTrue(a is None or float(a.abs().max()) == 0.)
                continue
            self.assertIsNotNone(a)
            self.assertLess(float((e - a).abs().max()), 1e-9 * (1 + float(e.abs().max())))
            compared += 1
        self.assertGreater(compared, 20)

    def test_many_random_structures(self):
        for start in range(20, 60, 4):
            items = [build_record(self.decoder, seed, 2 + seed % 7) for seed in range(start, start + 4)]
            (loss, sft, whole), _, batch = self._fast(items)
            self.assertGreater(len(batch['buckets']), 1)
            for i, (result, _) in enumerate(items):
                for got, want in ((sft[i], result['scores']['sft_loss']),
                                  (whole[i], result['scores']['whole_log_prob'])):
                    got, want = float(got.detach()), float(want.detach())
                    self.assertLess(abs(got - want), 1e-10 * (1 + abs(want)), (start, i, got, want))

    def test_laws_from_reference_raws(self):
        items = [build_record(self.decoder, seed, 3 + seed % 4) for seed in range(70, 76)]
        records = [compile_result(result, self.decoder.config, pair_id=str(i),
                                  tokens={'input_ids': [0] * memory.hidden_states[0].shape[1], 'image_grid_thw': [1, 1, 1]})
                   for i, (result, memory) in enumerate(items)]
        batch = to_torch(collate(records, self.schema, loss_denominator=len(records)))
        raw_rows = [row for (result, _), record in zip(items, records) for row in stage_raw_rows(result, record)]
        _, sft, whole = stage_nll(outputs_from_raws(batch, raw_rows), batch)
        for i, (result, _) in enumerate(items):
            for got, want in ((sft[i], result['scores']['sft_loss']), (whole[i], result['scores']['whole_log_prob'])):
                got, want = float(got.detach()), float(want.detach())
                self.assertLess(abs(got - want), 1e-12 * (1 + abs(want)), (i, got, want))

    def test_every_law_kind_is_exercised(self):
        items = [build_record(self.decoder, seed, 4) for seed in (11, 12)]
        _, _, batch = self._fast(items)
        self.assertEqual(sorted({c['kind'] for c in batch['kinds']}), list(range(7)))
        self.assertEqual(sum(c['kind'] == 2 for c in batch['kinds']), 2)


class LawParity(unittest.TestCase):
    def test_censored_normal_branches(self):
        rng = random.Random(5)
        for _ in range(200):
            low, high = sorted(rng.uniform(-5, 5) for _ in range(2))
            defaults = (round(rng.uniform(low, high), 3),) if rng.random() < .6 else ()
            raw = torch.randn(2 + (1 + len(defaults) if defaults else 0), dtype=DTYPE) * 3
            law = CensoredNormal(low, high, raw[0], raw[1], defaults=defaults,
                                 atom_logits=raw[2:] if defaults else None)
            value = rng.choice([low, high, *defaults, rng.uniform(low, high)])
            c = {'value': torch.tensor([value], dtype=DTYPE), 'low': torch.tensor([low], dtype=DTYPE),
                 'high': torch.tensor([high], dtype=DTYPE),
                 'log_floor': torch.tensor([math.log(1e-3 * (high - low))], dtype=DTYPE),
                 'log_range': torch.tensor([math.log(high - low)], dtype=DTYPE)}
            flags = [value == low, value == high, *(d == value for d in defaults)]
            flags += [False] * (4 - len(flags))
            c['flags'] = torch.tensor([flags]); c['is_atom'] = c['flags'].any(1)
            atoms = raw[2:] if defaults else torch.zeros(1, dtype=DTYPE)
            atoms = torch.cat((atoms, torch.full((3 - len(atoms),), float('-inf'), dtype=DTYPE)))
            got_raw, got_norm = laws.censored_normal(raw[:1], raw[1:2], atoms[None], c)
            self.assertAlmostEqual(float(got_raw), float(law.log_prob(value)), delta=1e-12)
            self.assertAlmostEqual(float(got_norm), float(law.log_prob(value, normalized=True)), delta=1e-12)


if __name__ == '__main__':
    unittest.main()
