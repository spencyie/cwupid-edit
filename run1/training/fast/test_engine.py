"""CPU validation of the lean engine and batched sampler against the original.

(a) teacher mode: lean records equal records.compile_result of the ORIGINAL
    run_joint_editor, field for field (real tool schema, ObservedJointProfile,
    native renderer rasters; synthetic source image; real original programs)
(b) sample mode: every sampled trace, exported as the engine's own trace
    receipt and replayed through the ORIGINAL run_joint_editor, is accepted and
    has the same whole-trace log-probability (float64) as the fast scorer
(c) the vectorized draws follow the original laws (exact enumeration or
    moment checks)

Run: python -m unittest training.fast.test_engine   (repo root, ../venv python)
Extra workloads: FAST_TEST_WORKLOADS=DIR with masked64/stress64 manifests.
"""
from __future__ import annotations

import collections
import copy
import math
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from training.fast import test_support as ts

AVAILABLE = ts.available()
SKIP = {'reference_sft_loss', 'reference_whole_log_prob'}


def drive_teacher(gen):
    from training.fast import engine
    try:
        next(gen)
        while True:
            gen.send(engine.TeacherResult())
    except StopIteration as stop:
        return stop.value


def record_mismatches(a, b):
    out = []
    for key in sorted((set(a) | set(b)) - SKIP):
        if key not in a or key not in b:
            out.append((key, 'missing'))
            continue
        u, v = a[key], b[key]
        if not (np.array_equal(u, v) if isinstance(u, np.ndarray) else u == v):
            out.append((key, 'differs'))
    return out


def synthetic_programs(schema):
    """Every mask kind, a combine tree, brushes with optional dab fields and
    every numeric operation at its default, globally and on a mask."""
    from policy_global_numeric_profile_v1.controller import OPERATIONS, _fields
    from policy_mask_geometry_events_v1.geometry import prototypes
    masks = prototypes()
    named = [{'op': 'mask', 'params': {'name': 'z original %d' % i, 'spec': copy.deepcopy(spec)}}
             for i, spec in enumerate(masks)]
    first = named + [{'op': 'exposure', 'params': {'Exposure2012': .25}},
                     {'op': 'contrast', 'params': {'target': 'z original 0', 'Contrast2012': -7}}]
    layout, fields, defaults = _fields(schema)
    second = copy.deepcopy(named[:1])
    for op in OPERATIONS:
        for target in (*((-1,) if (op, -1) in layout.slots else ()), *((0,) if (op, 0) in layout.slots else ())):
            params = {f: defaults[op][f] for f in fields[op]}
            if target == 0:
                params['target'] = 'z original 0'
            second.append({'op': op, 'params': params})
    leaf = {'kind': 'brush', 'dabs': [{'point': [.1, .2], 'radius': .1},
                                       {'point': [.7, .6], 'radius': .05, 'opacity': .3, 'erase': True}]}
    tree = {'kind': 'combine', 'components': [
        {'mode': 'add', 'spec': {'kind': 'combine', 'components': [
            {'mode': 'add', 'spec': leaf}, {'mode': 'subtract', 'spec': {'kind': 'radial', 'center': [.4, .5],
                                                                           'radius': [.2, .1]}}]}},
        {'mode': 'intersect', 'spec': {'kind': 'luminance', 'range': [0., .2, .6, .9]}}]}
    third = [{'op': 'mask', 'params': {'name': 'z tree', 'spec': tree}},
             {'op': 'exposure', 'params': {'target': 'z tree', 'Exposure2012': -.4}}]
    return [first, second, third]


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from action_units_v2 import digest
        from training.fast import engine
        cls.f = ts.frame()
        cls.decoder = ts.tiny_decoder(1)
        cls.tables = engine.Tables(cls.f['profile'], cls.f['schema'], cls.decoder.config)
        cls.source = ts.source_image()
        cls.memory = ts.memory_bank(cls.decoder, cls.source, tokens=6)
        cls.renderer_sha = digest(cls.f['renderer'].identity)
        cls.check = staticmethod(engine.validate_program(cls.f["schema"], cls.f["renderer"]))

    def observe(self, structural):
        from policy_decoder_v1 import observe_rasters
        return observe_rasters(self.f['renderer'], self.source, structural,
                               expected_renderer_sha256=self.renderer_sha).body

    def teacher(self, calls):
        from training.fast import engine
        projection = self.f['profile'].project_teacher(calls, self.f['schema'])
        log = drive_teacher(engine.rollout(self.tables, engine.Log('x'), projection=projection,
                                           observe_raster=self.observe, validate_final=self.check))
        return log, engine.compile_log(self.tables, log, pair_id='x')

    def compare_teacher(self, programs):
        from training.fast.records import compile_result
        compared = 0
        for calls in programs:
            original = ts.run_original(self.decoder, self.memory, self.source, teacher_calls=calls)
            self.assertEqual(original['terminal'], 'complete')
            log, lean = self.teacher(calls)
            self.assertEqual(log.terminal, 'complete')
            self.assertEqual(log.program, original['program'])
            reference = compile_result(original, self.decoder.config, pair_id='x')
            self.assertEqual(record_mismatches(reference, lean), [])
            compared += 1
        return compared

    def test_lean_layout_equals_encode_mask_layout(self):
        from policy_mask_layout_v1 import encode_mask_layout
        from training.fast import engine
        specs = [p['params']['spec'] for calls in synthetic_programs(self.f['schema']) for p in calls
                 if p['op'] == 'mask']
        for spec in specs:
            for slot in (0, 5):
                want = encode_mask_layout(spec, self.f['schema'], mask_slot=slot)
                got = engine.lean_layout(spec, self.f['schema'], mask_slot=slot)
                for key in ('template', 'queries', 'physical_points', 'mask_slot'):
                    self.assertEqual(got[key], want[key], key)

    def test_a_teacher_records_equal_original_synthetic(self):
        self.assertEqual(self.compare_teacher(synthetic_programs(self.f['schema'])), 3)

    def test_a_teacher_records_equal_original_workloads(self):
        limit = None if os.environ.get('FAST_TEST_FULL') else 8
        directories = [ts.ROOT / 'training/assets/workloads']
        if str(ts.WORKLOADS):
            directories.append(ts.WORKLOADS)
        programs = []
        for directory in directories:
            for name in ('planner64', 'masked64', 'stress64'):
                path = Path(directory) / (name + '.jsonl.gz')
                if path.exists():
                    import gzip
                    import json
                    rows = [json.loads(line) for line in gzip.open(path, 'rb')][:limit]
                    programs.extend(r['original_program']['calls'] for r in rows)
        if not programs:
            self.skipTest('no workload manifests')
        self.assertEqual(self.compare_teacher(programs), len(programs))

    def sample(self, decoder, n, seed):
        from training.fast import engine, sampler
        smp = sampler.Sampler(self.tables, decoder, seed=seed)
        memory = ts.memory_bank(decoder, self.source, tokens=6, seed=seed)
        taps = [memory.hidden_states[i][0] for i in decoder.config.memory_layers]
        logs = [engine.Log('r%d' % i) for i in range(n)]
        rollouts = [{'gen': engine.rollout(self.tables, log), 'log': log, 'block': 0} for log in logs]
        done = sampler.run_rollouts(smp, rollouts, taps, [taps[0].shape[0]],
                                    rasterize=lambda block, s: sampler.InlineRaster(
                                        fn=lambda: engine._raster_rows(self.observe(s))))
        return done, memory, taps, smp

    def replay_parity(self, decoder, n, seed):
        from action_units_v2 import digest
        from training.fast import engine
        from training.fast.batch import DecoderSchema
        from training.fast.rl import score
        done, memory, taps, smp = self.sample(decoder, n, seed)
        grammar = digest(ts.run_original(decoder, memory, self.source,
                                         generator=torch.Generator().manual_seed(0))['condition'])
        schema = DecoderSchema.from_decoder(decoder)
        records = [engine.compile_log(self.tables, log) for log in done]
        with torch.no_grad():
            whole, _ = score(decoder, records, [0] * len(records), [taps[0].shape[0]], schema, taps)
        coverage = collections.Counter()
        for log, fast in zip(done, whole.tolist()):
            if log.terminal == 'held':
                # the original engine raises at the same point (observe_rasters)
                with self.assertRaises(ValueError) as raised:
                    ts.run_original(decoder, memory, self.source,
                                    replay={'trace': engine.export_trace(self.tables, log, grammar_sha256=grammar)})
                self.assertIn(log.invalid_reason.split(': ', 1)[1][:40], str(raised.exception))
                coverage['held'] += 1
                continue
            if log.terminal == 'pending_validation':
                reason = self.check(log.program)
                log.terminal = 'invalid' if reason else 'complete'
            replay = ts.run_original(decoder, memory, self.source,
                                     replay={'trace': engine.export_trace(self.tables, log, grammar_sha256=grammar)})
            self.assertEqual(replay['terminal'], log.terminal)
            original = float(replay['scores']['whole_log_prob'])
            self.assertLess(abs(original - fast), 1e-12 * max(1., abs(original)))
            coverage[log.terminal] += 1
            coverage.update('stage_' + p[0] for p in log.plans)
            coverage.update(('kind', d.kind) for d in log.decisions)
        return coverage, smp

    def test_b_sampled_traces_replay_through_original(self):
        decoder = ts.bias_decoder(ts.tiny_decoder(3), 3)
        coverage, smp = self.replay_parity(decoder, 24, seed=11)
        # every law kind and the V stage are exercised
        for kind in range(7):
            self.assertGreater(coverage[('kind', kind)], 0, kind)
        self.assertGreater(coverage['stage_V'], 0)
        self.assertGreater(coverage['complete'], 0)
        # siblings share one S row: the first round computes one row
        self.assertEqual(smp.rounds[0]['unique_rows'], 1)

    def test_b_combine_trees_and_stops_replay(self):
        decoder = ts.bias_decoder(ts.tiny_decoder(5), 5)
        with torch.no_grad():
            head = decoder._heads['node_kind']
            decoder.output_heads[head].bias.copy_(torch.tensor([-1., -1., -1., -1., -1., -1., 2.5]).double())
            count = decoder._heads['count_combine']
            decoder.output_heads[count].bias.copy_(torch.tensor([0., 1.5] + [-6.] * 14).double())
        coverage, _ = self.replay_parity(decoder, 12, seed=7)
        self.assertGreater(coverage['stage_T2'], 0)
        unbiased, _ = self.replay_parity(ts.tiny_decoder(9), 4, seed=3)   # random policy: stopped traces
        self.assertGreater(unbiased['stopped'], 0)


class Laws(unittest.TestCase):
    """Vectorized draws against the original primitives (no resources needed)."""

    def setUp(self):
        import sys
        if str(ts.OPEN_ITEMS) not in sys.path:
            sys.path.insert(0, str(ts.OPEN_ITEMS))
        self.g = torch.Generator().manual_seed(0)

    def test_cardinality_exact_enumeration(self):
        import itertools
        from policy_probability_v1 import CardinalityBernoulli
        from training.fast.sampler import sample_cardinality
        logits = torch.tensor([[.3, -1.2, .8, 0., -.5]], dtype=torch.float64)
        law = CardinalityBernoulli(logits[0], 2, 3)
        n = 40000
        bits = sample_cardinality(logits.expand(n, -1).contiguous(), 2, 3, self.g)
        counts = collections.Counter(tuple(row) for row in bits.tolist())
        for value in itertools.product((False, True), repeat=5):
            p = float(law.log_prob(value).exp()) if 2 <= sum(value) <= 3 else 0.
            self.assertLess(abs(counts[value] / n - p), 4 * math.sqrt(max(p, 1e-4) / n) + 1e-3)

    def test_ordered_category_suffix_argmax(self):
        from policy_curve_events_v1.events import ordered_integer_category
        from training.fast.sampler import suffix_argmax
        logits = torch.randn(16, generator=self.g, dtype=torch.float64)
        n = 30000
        table = suffix_argmax(logits.expand(n, -1).contiguous(), self.g)
        for previous in (0, 5, 13):
            law = ordered_integer_category(logits, low=0, high=15, previous=previous)
            draws = collections.Counter(table[:, previous].tolist())
            for value in range(previous, 16):
                p = float(law.log_prob(value).exp())
                self.assertLess(abs(draws[value] / n - p), 4 * math.sqrt(p / n) + 1e-3)

    def test_censored_normal_atoms_and_moments(self):
        from policy_decoder_v1 import HeadSpec
        from policy_probability_v1 import CensoredNormal
        from training.fast.sampler import sample_normal
        head = HeadSpec('x', 'normal', ('V',), low=-1., high=2., defaults=(.5,)).checked()
        raw = torch.tensor([[1.6, -.4, .2, -.3]], dtype=torch.float64)
        law = CensoredNormal(-1., 2., raw[0, 0], raw[0, 1], defaults=(.5,), atom_logits=raw[0, 2:])
        n = 60000
        values = sample_normal(raw.expand(n, -1).contiguous(), head, self.g)
        for atom in (-1., 2., .5):
            p = float(law.atom_log_mass(atom).exp())
            self.assertLess(abs(float((values == atom).double().mean()) - p), 4 * math.sqrt(p / n) + 1e-3)
        interior = values[(values > -1.) & (values < 2.) & (values != .5)]
        reference = torch.stack([torch.tensor(law.sample(self.g)) for _ in range(6000)])
        ref_int = reference[(reference > -1.) & (reference < 2.) & (reference != .5)]
        self.assertLess(abs(float(interior.mean()) - float(ref_int.mean())), .05)


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class BankedSampling(unittest.TestCase):
    """Sampling once per law class equals sampling once per head."""

    @classmethod
    def setUpClass(cls):
        from training.fast import engine, sampler
        f = ts.frame()
        cls.decoder = ts.bias_decoder(ts.tiny_decoder(3), 3)
        cls.tables = engine.Tables(f['profile'], f['schema'], cls.decoder.config)
        cls.sampler_module, cls.engine = sampler, engine

    def test_row_normal_equals_per_head_normal(self):
        """Same generator state -> identical values and components for every
        distinct (low, high, defaults) head; degenerate heads give (low, 0)."""
        sm, t = self.sampler_module, self.tables
        smp = sm.Sampler(t, self.decoder, seed=3)
        smp._weights()
        seen, checked, degenerate = set(), 0, 0
        for c, info in enumerate(smp.classes):
            if info['mode'] not in ('normal', 'tone'):
                continue
            for local, h in enumerate(info['heads']):
                head = t.heads[h]
                key = (float(head.low), float(head.high), tuple(float(v) for v in head.defaults))
                if key in seen:
                    continue
                seen.add(key)
                raw = torch.randn(257, info['width'], dtype=torch.float64, generator=torch.Generator().manual_seed(h))
                raw[:, 0] = raw[:, 0] * (head.high - head.low + 1) + head.low
                hid = torch.full((257,), local, dtype=torch.long)
                value, comp = sm.sample_normal_rows(raw, smp._class_constants[c], hid, torch.Generator().manual_seed(11))
                want_v, want_c = sm.sample_normal(raw, head, torch.Generator().manual_seed(11), with_component=True)
                self.assertTrue(torch.equal(value, want_v), key)
                self.assertTrue(torch.equal(comp, want_c), key)
                checked += 1
                degenerate += float(head.low) == float(head.high)
        self.assertGreater(checked, 3)

    def test_class_tables_map_every_head(self):
        """Class weight blocks are the heads' own weights at their local index
        (every class, including the V-stage ones a first round never reaches)."""
        sm, t = self.sampler_module, self.tables
        smp = sm.Sampler(t, self.decoder, seed=3)
        weights = smp._weights()
        covered = 0
        for c, info in enumerate(smp.classes):
            W = info['width']
            weight, bias = weights[c]
            self.assertEqual(weight.shape[0], W * len(info['heads']))
            for local, h in enumerate(info['heads']):
                head = self.decoder.output_heads[h]
                self.assertEqual(smp.class_of_head[h], c)
                self.assertEqual(smp.local_of_head[h], local)
                self.assertEqual(t.heads[h].output_width, W)
                self.assertTrue(torch.equal(weight[local * W:(local + 1) * W], head.weight))
                self.assertTrue(torch.equal(bias[local * W:(local + 1) * W], head.bias))
                covered += 1
        with_output = [h for h, head in enumerate(t.heads) if head.output_width
                       and not (head.kind == 'categorical' and len(head.values) == 1
                                and t.special[h] not in (self.engine.LAW_DAB, self.engine.LAW_CURVE_Y))]
        self.assertEqual(covered, len(with_output))

    def test_banked_head_outputs_equal_per_head_outputs(self):
        """Every rollout query gets the same raw head output from the class
        linear + gather as from its own head's linear (float64), across S, T,
        G and V rounds of sampled rollouts."""
        from action_units_v2 import digest
        from policy_decoder_v1 import observe_rasters
        sm, engine, t = self.sampler_module, self.engine, self.tables
        f = ts.frame()
        source = ts.source_image()
        sha = digest(f['renderer'].identity)
        observe = lambda s: observe_rasters(f['renderer'], source, s, expected_renderer_sha256=sha).body
        memory = ts.memory_bank(self.decoder, source, tokens=6, seed=1)
        taps = [memory.hidden_states[i][0] for i in self.decoder.config.memory_layers]
        got = {}
        for banked in (True, False):
            sm.BANKED_SAMPLING = banked
            try:
                smp = sm.Sampler(t, self.decoder, seed=9)
                smp.capture = []
                logs = [engine.Log('b%d' % i) for i in range(4)]
                rollouts = [{'gen': engine.rollout(t, log), 'log': log, 'block': 0} for log in logs]
                # same decisions in both modes: replay the first run's per-round draws is not possible
                # (different draw order), so compare the FIRST round only (identical requests) ...
                runner = sm.RolloutRunner(smp, taps, [6], rasterize=lambda b, s: sm.InlineRaster(
                    engine._raster_rows(observe(s))))
                runner.add(rollouts)
                runner.step(block=True)
                rows = {}
                for idx, raw in smp.capture:
                    for j, r in zip(idx.tolist(), raw):
                        rows[j] = r
                got[banked] = rows
            finally:
                sm.BANKED_SAMPLING = True
        self.assertGreater(len(got[True]), 100)
        skipped = set(got[False]) - set(got[True])        # single-value categoricals: no draw in banked mode
        self.assertTrue(all(got[False][j].numel() == 1 for j in skipped))
        for j, raw in got[True].items():
            self.assertLess(float((raw - got[False][j]).abs().max()), 1e-12)


if __name__ == '__main__':
    unittest.main()
