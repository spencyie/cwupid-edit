"""Two actual shared passes for a restricted single-channel curve grammar.

No S/root compiler or training controller is claimed. The original/corpus and
evaluated-spline guards remain separate; generated failures are not repaired.
"""
import copy
import hashlib
from pathlib import Path
import unittest
import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder, HeadSpec, OperationSpec, QueryKey, PrefixDecision, frozen_reference
from policy_decoder_v1.test_core import config, memory
from policy_decoder_v1 import test_raster as raster_tests
from policy_probability_v1 import TraceSession, completion_bound
from policy_safety_v1 import CurveRejected
from . import project_curve, ordered_integer_category


def model():
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(611)
        return SharedDecoder(config(operations=(OperationSpec('curves', True, True),),
            heads=(HeadSpec('x', 'knot_vector', ('G',), size=256, minimum=2, maximum=64),
                HeadSpec('y', 'categorical', ('V',), values=tuple(range(256)))))).double()


def score(decoder, bank, *, points=None, generator=None, replay=None):
    projection = project_curve(points) if points is not None else None
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    trace = TraceSession(digest({'grammar': 'restricted single-channel global-curve diagnostic', 'code': code}),
        decoder.fingerprint(max_tensor_bytes=2**22), anchor=decoder.query_head.weight.reshape(-1)[0], replay=replay)
    query = QueryKey('x', 'curves', -1)
    raw = decoder('G', ((query,),), bank, prefixes=((),))[0][0]
    options = {} if replay is not None else ({'teacher_forced': True, 'observed': projection['x_knots']}
        if projection is not None else {'generator': generator})
    bits = trace.decision(query.event_path('G'), 'G', decoder.config.heads[0].distribution(raw), **options)
    trace.checkpoint('G', completion_bound({'calls': 128, 'points': 1024, 'masks': 16}, operation_calls=1, masks=0, fixed_points=0))
    indices = [i for i, chosen in enumerate(bits) if chosen]
    queries = tuple(QueryKey('y', 'curves', -1, record_index=x) for x in indices)
    observation = raster_tests.RasterTests.observe(raster_tests.RasterTests(), [])
    outputs = decoder('V', (queries,), bank, prefixes=((PrefixDecision('G', query, bits),),),
        rasters=(observation,), structural_program_sha256=(digest([]),))[0]
    values = []; previous = None
    for index, (key, raw) in enumerate(zip(queries, outputs)):
        options = {} if replay is not None else ({'teacher_forced': True, 'observed': projection['y_values'][index]}
            if projection is not None else {'generator': generator})
        previous = trace.decision(key.event_path('V'), 'V', ordered_integer_category(raw, low=0, high=255, previous=previous), **options)
        values.append(previous)
    actual = [[x, y] for x, y in zip(indices, values)]
    program = [{'op': 'curves', 'params': {'curves': {'ToneCurvePV2012': actual}}}]
    return {'trace': trace.finish(), 'scores': trace.scores(), 'points': actual, 'program': program}


class NeuralCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): raster_tests.RasterTests.setUpClass()

    def bank(self, *, role='editor', grad=False): return memory(role=role, grad=grad, source=raster_tests.RasterTests.source_sha)

    def test_original_identity_curve_replays_with_own_reference_and_live_gradients(self):
        actor = model(); reference = frozen_reference(actor); bank = self.bank(grad=True)
        points = [[0, 0], [128, 128], [255, 255]]; before = copy.deepcopy(points)
        calls = []; hooks = [net.register_forward_hook(lambda net, args, out: calls.append(id(net))) for net in (actor, reference)]
        try:
            actual = score(actor, bank, points=points)
            replay = score(reference, self.bank(role='reference'), replay=actual['trace'])
        finally:
            for hook in hooks: hook.remove()
        self.assertEqual(calls, [id(actor), id(actor), id(reference), id(reference)])
        self.assertEqual(actual['points'], before); self.assertEqual(points, before); self.assertEqual(actual['trace'], replay['trace'])
        torch.testing.assert_close(actual['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], rtol=1e-12, atol=1e-12)
        output, receipt = raster_tests.RasterTests.renderer.prepare(raster_tests.RasterTests.source).render(actual['program'])
        self.assertTrue(np.isfinite(output).all()); self.assertEqual(receipt['model_calls'], actual['program'])
        self.assertEqual(actual['scores']['stage_event_counts'], {'G': 1, 'V': 3})
        actual['scores']['sft_loss'].backward()
        for head in actor.output_heads: self.assertGreater(float(head.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(bank.hidden_states[0].grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in reference.parameters()))
        NeuralCurveTests.replay_report = {'scope': 'restricted single-channel curve diagnostic, tiny random CPU decoder',
            'actor_neural_passes': 2, 'reference_neural_passes': 2, 'actual_y_events': 3,
            'stage_event_counts': actual['scores']['stage_event_counts'],
            'ratio': float((actual['scores']['whole_log_prob'].detach()-replay['scores']['whole_log_prob']).exp()),
            'points': actual['points'], 'v9_render_passed': True, 'optimizer_steps': 0}

    def test_sampled_curve_retains_actual_knots_even_if_complete_spline_guard_rejects(self):
        actor = model(); reference = frozen_reference(actor)
        actual = score(actor, self.bank(), generator=torch.Generator().manual_seed(14))
        replay = score(reference, self.bank(role='reference'), replay=actual['trace'])
        self.assertEqual(actual['points'], replay['points']); self.assertEqual(actual['trace'], replay['trace'])
        self.assertTrue(2 <= len(actual['points']) <= 64)
        self.assertTrue(all(a[0] < b[0] and a[1] <= b[1] for a, b in zip(actual['points'], actual['points'][1:])))
        original = copy.deepcopy(actual['program']); rejected = False
        try: raster_tests.RasterTests.renderer.normalize(actual['program'])
        except CurveRejected: rejected = True
        self.assertEqual(actual['program'], original)
        NeuralCurveTests.sample_report = {'scope': 'one actual draw, retained without repair/resampling',
            'sampled_knots': len(actual['points']), 'complete_spline_guard_rejected': rejected,
            'original_draw_preserved': True, 'sampling_attempts': 1,
            'trace_sha256': actual['trace']['trace_sha256'], 'optimizer_steps': 0}

    def test_invalid_original_points_fail_before_any_neural_pass(self):
        actor = model(); calls = []; hook = actor.register_forward_hook(lambda *args: calls.append(1))
        try:
            with self.assertRaises(ValueError): score(actor, self.bank(), points=[[0, 1], [255, 0]])
        finally: hook.remove()
        self.assertEqual(calls, [])
