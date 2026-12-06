import copy
import itertools
import json
from pathlib import Path
import unittest
import torch
from action_units_v2 import digest
from policy_probability_v1 import CardinalityBernoulli, TraceSession
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from . import project_curve, restore_curve, ordered_integer_category


class CurveEventTests(unittest.TestCase):
    def test_exact_point_roundtrip_preserves_nonendpoint_knots(self):
        points = [[7, 2], [43, 2], [253, 211]]; before = copy.deepcopy(points)
        packet = project_curve(points)
        self.assertEqual(sum(packet['x_knots']), 3); self.assertFalse(packet['x_knots'][0]); self.assertFalse(packet['x_knots'][255])
        self.assertEqual(restore_curve(packet, points_sha256=digest(points)), points); self.assertEqual(points, before)

    def test_float_transport_uses_existing_reversible_bridge_without_duplicate_atoms(self):
        evidence = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        schema = json.loads((evidence/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']
        original = [{'op': 'curves', 'params': {'curves': {'ToneCurvePV2012': [[-.0, 0.], [128., 128.], [255., 255.]]}}}]
        bridge = encode_integer_observations(original, schema)
        calls = copy.deepcopy(bridge['semantic_calls']); points = calls[0]['params']['curves']['ToneCurvePV2012']
        projected = project_curve(points); rebuilt = restore_curve(projected, points_sha256=digest(points))
        calls[0]['params']['curves']['ToneCurvePV2012'] = rebuilt
        bridge['semantic_calls'] = calls
        restored = restore_integer_observations(bridge, schema, original_program_sha256=digest(original))
        self.assertEqual(digest(restored), digest(original))
        self.assertEqual(restored[0]['params']['curves']['ToneCurvePV2012'][0][0].hex(), (-.0).hex())

    def test_invalid_or_fractional_knots_are_never_sorted_or_clamped(self):
        for points in ([[0., 0], [255, 255]], [[0, True], [255, 255]], [[0, 0], [0, 1]],
                [[0, 1], [255, 0]], [[-1, 0], [255, 255]], [[0, 0]], [[i, i] for i in range(65)]):
            before = copy.deepcopy(points)
            with self.assertRaises(ValueError): project_curve(points)
            self.assertEqual(points, before)

    def test_rehashed_tampered_event_does_not_restore_original(self):
        points = [[0, 0], [128, 128], [255, 255]]; packet = project_curve(points)
        packet['y_values'][1] += 1; packet['projection_sha256'] = digest({k: v for k, v in packet.items() if k != 'projection_sha256'})
        with self.assertRaises(ValueError): restore_curve(packet, points_sha256=digest(points))

    def test_local_integer_chain_normalizes_and_255_is_absorbing_forced(self):
        logits = torch.linspace(-3., 3., 256, dtype=torch.float64, requires_grad=True)
        distribution = ordered_integer_category(logits, low=0, high=255, previous=250)
        self.assertEqual(distribution.values, tuple(range(250, 256)))
        self.assertAlmostEqual(float(sum(distribution.log_prob(i).exp() for i in distribution.values).detach()), 1., places=14)
        (-distribution.log_prob(251)).backward()
        self.assertTrue(torch.equal(logits.grad[:250], torch.zeros_like(logits.grad[:250])))
        self.assertTrue(torch.isfinite(logits.grad).all())
        forced = ordered_integer_category(logits, low=0, high=255, previous=255)
        self.assertTrue(forced.forced); self.assertEqual(forced.sample(torch.Generator().manual_seed(1)), 255)
        self.assertEqual(float(forced.log_prob(255).detach()), 0.)
        for previous in (255., True, -1, 256):
            with self.assertRaises(ValueError): ordered_integer_category(logits, low=0, high=255, previous=previous)

    def test_complete_x_vector_and_y_chain_joint_mass_is_one(self):
        torch.set_num_threads(1)
        x_logits = torch.tensor([.2, -.5, .7, -.1], dtype=torch.float64, requires_grad=True)
        y_logits = torch.tensor([[.1, -.2, .3, .7], [-.4, .2, .8, -.1], [.2, .3, -.5, .6], [.1, -.4, .2, .8]], dtype=torch.float64, requires_grad=True)
        x = CardinalityBernoulli(x_logits, 2, 3); terms = []; traces = 0
        for bits in itertools.product((False, True), repeat=4):
            if not 2 <= sum(bits) <= 3: continue
            indices = [i for i, selected in enumerate(bits) if selected]
            for values in itertools.combinations_with_replacement(range(4), len(indices)):
                log_prob = x.log_prob(bits); previous = None
                for i, value in zip(indices, values):
                    log_prob = log_prob+ordered_integer_category(y_logits[i], low=0, high=3, previous=previous).log_prob(value)
                    previous = value
                terms.append(log_prob); traces += 1
        mass = torch.stack(terms).exp().sum()
        self.assertEqual(traces, 140); self.assertAlmostEqual(float(mass.detach()), 1., places=13)
        (-terms[17]).backward(); self.assertTrue(torch.isfinite(x_logits.grad).all()); self.assertTrue(torch.isfinite(y_logits.grad).all())
        CurveEventTests.mass_report = {'scope': 'reduced four-position exact x/y law; not production grammar',
            'complete_traces': traces, 'total_mass': float(mass.detach()), 'absolute_tolerance': 1e-13, 'optimizer_steps': 0}

    def test_trace_scores_only_actual_nonforced_integer_events_and_replays(self):
        raw = torch.randn((3, 256), dtype=torch.float64, generator=torch.Generator().manual_seed(1), requires_grad=True)
        grammar = digest('diagnostic ordered integer chain grammar'); identity = digest('actual fixture heads')
        def score(replay=None):
            trace = TraceSession(grammar, identity, anchor=raw[0, 0], replay=replay)
            previous = None
            for i in range(3):
                previous = trace.decision('curve/y/'+str(i), 'V', ordered_integer_category(raw[i], low=0, high=255, previous=previous),
                    **({} if replay is not None else {'teacher_forced': True, 'observed': 255}))
            return trace.finish(), trace.scores()
        receipt, scores = score(); replay, reference = score(receipt)
        self.assertEqual(receipt, replay); self.assertEqual(scores['scored_events'], 1)
        torch.testing.assert_close(scores['whole_log_prob'], reference['whole_log_prob'])
        (-scores['whole_log_prob']).backward(); self.assertEqual(float(raw.grad[1:].abs().sum()), 0.)
