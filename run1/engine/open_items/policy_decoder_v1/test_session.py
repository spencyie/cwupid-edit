"""Actual random neural traces, renderer observations and independent replay.

The renderable example is only a global-exposure subgrammar. Seven-stage tests
exercise protocol mechanics, not a qualified complete mask-tree compiler.
"""
import copy
from unittest import mock
import unittest
import torch
from action_units_v2 import digest
from policy_probability_v1 import completion_bound
from policy_probability_v1.trace import STAGES
from . import StageSession, DecoderHeld, QueryKey, MemoryBank, SharedDecoder, frozen_reference
from .test_core import model, memory, config
from . import test_raster as raster_tests
from .test_raster import structural

GRAMMAR = digest('diagnostic-only exposure and staged-mechanics grammar')
LIMITS = {'calls': 128, 'points': 1024, 'masks': 16}
S = QueryKey('presence', 'exposure', -1)
V = QueryKey('amount', 'exposure', -1)


def session(decoder, bank, replay=None, **overrides):
    if replay is not None:
        replay_trace, replay_plans = replay['trace'], replay['plan_receipt']
    else: replay_trace = replay_plans = None
    packet = dict(expected_decoder_sha256=decoder.fingerprint(max_tensor_bytes=2**22),
        expected_backbone_component_sha256=bank.component_sha256, expected_context_sha256=bank.context_sha256,
        renderer_sha256=raster_tests.RasterTests.renderer_sha, grammar_sha256=GRAMMAR,
        distribution_identity_sha256=digest({'decoder': decoder.fingerprint(max_tensor_bytes=2**22),
            'backbone': bank.component_sha256}), max_fingerprint_bytes=2**22, replay=replay_trace, replay_plans=replay_plans)
    return StageSession(decoder, bank, **{**packet, **overrides})


def exposure_bound(stage, prefix):
    selected = [p.value for p in prefix if p.stage == 'S' and p.query == S]
    return completion_bound(LIMITS, operation_calls=int(selected[0]) if selected else 0, masks=0, fixed_points=0)


def finish_exposure(attempt, *, present=None, value=.25, generator=None, replay=False):
    attempt.begin('S', (S,))
    options = {} if replay else ({'generator': generator} if present is None else
        {'teacher_forced': True, 'observations': {S.event_path('S'): present}})
    (chosen,) = attempt.commit(**options, completion=exposure_bound)
    for stage in ('T1', 'T2', 'T3', 'T4', 'G'):
        skip = attempt.begin(stage, ())
        if not skip['skipped_empty_stage']: raise AssertionError('unexpected decoder invocation')
        attempt.commit(completion=exposure_bound)
    observation = raster_tests.RasterTests.observe(raster_tests.RasterTests(), [])
    attempt.begin('V', (V,) if chosen else (), raster=observation, structural_program_sha256=digest([]))
    options = {} if replay else ({'generator': generator} if present is None else
        {'teacher_forced': True, 'observations': {V.event_path('V'): value} if chosen else {}})
    values = attempt.commit(**options)
    program = [{'op': 'exposure', 'params': {'Exposure2012': values[0]}}] if chosen else []
    return attempt.finish(), program


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): raster_tests.RasterTests.setUpClass()

    def bank(self, **kwargs): return memory(source=raster_tests.RasterTests.source_sha, **kwargs)

    def test_teacher_forced_actual_neural_trace_render_and_disjoint_reference(self):
        actor = model(); bank = self.bank(grad=True); reference = frozen_reference(actor)
        result, program = finish_exposure(session(actor, bank), present=True)
        replay, restored = finish_exposure(session(reference, self.bank(role='reference'), result), replay=True)
        self.assertEqual(program, restored); self.assertEqual(result['trace'], replay['trace'])
        torch.testing.assert_close(result['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], rtol=1e-12, atol=1e-12)
        self.assertEqual(result['neural_passes'], 2)
        self.assertEqual(result['scores']['stage_event_counts'], {'S': 1, 'V': 1})
        image, receipt = raster_tests.RasterTests.renderer.prepare(raster_tests.RasterTests.source).render(program)
        self.assertEqual(image.shape, raster_tests.RasterTests.renderer.prepare(raster_tests.RasterTests.source).render([])[0].shape)
        self.assertTrue(bool(torch.isfinite(torch.from_numpy(image)).all()))
        self.assertEqual(receipt['model_calls'], program)
        result['scores']['sft_loss'].backward()
        for weight in (actor.output_heads[0].weight, actor.output_heads[3].weight,
                actor.blocks[0].cross_attention.in_proj_weight):
            self.assertGreater(float(weight.grad.abs().sum()), 0.)
        self.assertGreater(float(bank.hidden_states[0].grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in reference.parameters()))
        SessionTests.exposure_report = {'scope': 'random neural heads; exact diagnostic global-exposure subgrammar only',
            'program': program, 'trace_sha256': result['trace']['trace_sha256'],
            'actor_log_prob': float(result['scores']['whole_log_prob'].detach()),
            'reference_log_prob': float(replay['scores']['whole_log_prob']),
            'ratio': float((result['scores']['whole_log_prob'].detach()-replay['scores']['whole_log_prob']).exp()),
            'neural_passes': result['neural_passes'], 'stage_event_counts': result['scores']['stage_event_counts'],
            'renderer_sha256': raster_tests.RasterTests.renderer_sha, 'optimizer_steps': 0}

    def test_real_sampling_replays_literal_output_without_hidden_resampling(self):
        actor = model(); reference = frozen_reference(actor)
        result, program = finish_exposure(session(actor, self.bank()), generator=torch.Generator().manual_seed(28))
        replay, again = finish_exposure(session(reference, self.bank(role='reference'), result), replay=True)
        self.assertEqual(program, again); self.assertEqual(result['trace'], replay['trace'])
        self.assertEqual(result['neural_passes'], 1+int(bool(program)))
        self.assertEqual(result['scores']['scored_events'], 1+int(bool(program)))
        torch.testing.assert_close(result['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], rtol=1e-12, atol=1e-12)

    def test_absent_operation_has_no_value_event_or_value_forward(self):
        decoder = model(); result, program = finish_exposure(session(decoder, self.bank()), present=False)
        self.assertEqual(program, []); self.assertEqual(result['neural_passes'], 1)
        self.assertEqual(result['scores']['stage_event_counts'], {'S': 1})
        self.assertFalse(any(s.get('stage') == 'V' for s in result['trace']['steps']))

    def test_all_seven_stages_share_one_stack_and_pool_tree_likelihoods(self):
        decoder = model(); attempt = session(decoder, self.bank()); calls = []
        hooks = [block.register_forward_hook(lambda *args: calls.append(1)) for block in decoder.blocks]
        queries = {'S': QueryKey('kind', 'mask', 0),
            **{f'T{d}': QueryKey('kind' if d < 4 else 'leaf', 'mask', 0, tree_path=(0,)*d) for d in range(1, 5)},
            'G': QueryKey('geometry', 'mask', 0), 'V': QueryKey('amount', 'exposure', 0)}
        values = dict(S='combine', T1='combine', T2='combine', T3='combine', T4='linear', G=.3, V=.2)
        try:
            for stage in STAGES:
                query = queries[stage]
                options = {'raster': raster_tests.RasterTests.observe(raster_tests.RasterTests(), structural()),
                    'structural_program_sha256': digest(structural())} if stage == 'V' else {}
                attempt.begin(stage, (query,), **options)
                attempt.commit(teacher_forced=True, observations={query.event_path(stage): values[stage]},
                    **({'completion': lambda *_: completion_bound(LIMITS, operation_calls=1, masks=1,
                        fixed_points=2)} if stage != 'V' else {}))
        finally:
            for hook in hooks: hook.remove()
        result = attempt.finish(); self.assertEqual(result['neural_passes'], 7)
        self.assertEqual(len(calls), 7*len(decoder.blocks))
        self.assertEqual(result['scores']['stage_event_counts'], {'S': 1, 'T': 4, 'G': 1, 'V': 1})
        self.assertEqual([s['stage'] for s in result['stages']], list(STAGES))

    def test_stopped_count_bound_keeps_prefix_score_without_descendants(self):
        decoder = model(); attempt = session(decoder, self.bank())
        attempt.begin('S', (S,)); attempt.commit(teacher_forced=True, observations={S.event_path('S'): True},
            completion=lambda *_: completion_bound({**LIMITS, 'calls': 0}, operation_calls=1, masks=0, fixed_points=0))
        self.assertEqual(attempt.status, 'stopped')
        result = attempt.finish(); self.assertTrue(result['scores']['stopped'])
        self.assertEqual(result['neural_passes'], 1); self.assertEqual(result['scores']['scored_events'], 1)
        with self.assertRaises(DecoderHeld): attempt.begin('T1', ())
        self.assertEqual(attempt.status, 'held')

    def test_wrong_order_or_second_pending_pass_holds_without_retry(self):
        for wrong in ('T1', 'G', 'V'):
            attempt = session(model(), self.bank())
            with self.assertRaises(ValueError): attempt.begin(wrong, ())
            self.assertEqual(attempt.status, 'held'); self.assertEqual(attempt.neural_passes, 0)
            with self.assertRaises(DecoderHeld): attempt.begin('S', (S,))
        attempt = session(model(), self.bank()); attempt.begin('S', (S,))
        with self.assertRaises(ValueError): attempt.begin('S', (S,))
        self.assertEqual(attempt.neural_passes, 1); self.assertEqual(attempt.status, 'held')

    def test_partial_teacher_forcing_and_missing_generator_hold_attempt(self):
        for options in ({}, {'teacher_forced': True, 'observations': {}},
                {'teacher_forced': True, 'observations': {S.event_path('S'): True, 'extra': False}},
                {'observations': {S.event_path('S'): True}}):
            attempt = session(model(), self.bank()); attempt.begin('S', (S,))
            with self.assertRaises(ValueError): attempt.commit(**options, completion=exposure_bound)
            self.assertEqual(attempt.status, 'held')
            with self.assertRaises(DecoderHeld): attempt.commit(generator=torch.Generator(), completion=exposure_bound)

    def test_mutated_weights_memory_mode_or_registry_are_held(self):
        for kind in ('weights', 'memory', 'mode', 'registry'):
            decoder = model(); bank = self.bank(); attempt = session(decoder, bank)
            if kind == 'weights':
                with torch.no_grad(): decoder.output_heads[0].weight.add_(1.)
            elif kind == 'memory': bank.hidden_states[0].add_(1.)
            elif kind == 'mode': decoder.eval()
            else: decoder._operations['exposure'] = 0
            with self.assertRaises((ValueError, DecoderHeld)): attempt.begin('S', (S,))
            self.assertEqual(attempt.status, 'held'); self.assertEqual(attempt.neural_passes, 0)

    def test_failed_forward_is_charged_and_cannot_retry(self):
        decoder = model(); attempt = session(decoder, self.bank())
        with mock.patch.object(decoder, 'forward', side_effect=RuntimeError('injected forward failure')):
            with self.assertRaises(RuntimeError): attempt.begin('S', (S,))
        self.assertEqual(attempt.neural_passes, 1); self.assertEqual(attempt.status, 'held')
        with self.assertRaises(DecoderHeld): attempt.begin('S', (S,))

    def test_empty_stage_cannot_create_unrecorded_stop(self):
        attempt = session(model(), self.bank()); attempt.begin('S', ())
        with self.assertRaises(ValueError): attempt.commit(completion=lambda *_: completion_bound(
            {**LIMITS, 'points': 0}, operation_calls=0, masks=0, fixed_points=1))
        self.assertEqual(attempt.neural_passes, 0); self.assertEqual(attempt.status, 'held')

    def test_empty_stage_cannot_silently_change_fitting_counts(self):
        attempt = session(model(), self.bank()); attempt.begin('S', (S,))
        attempt.commit(teacher_forced=True, observations={S.event_path('S'): True}, completion=exposure_bound)
        attempt.begin('T1', ())
        with self.assertRaises(ValueError): attempt.commit(completion=lambda *_: completion_bound(
            LIMITS, operation_calls=0, masks=0, fixed_points=0))
        self.assertEqual(attempt.status, 'held'); self.assertEqual(attempt.neural_passes, 1)

    def test_weight_change_after_forward_prevents_sampling_and_publication(self):
        decoder = model(); attempt = session(decoder, self.bank()); attempt.begin('S', (S,))
        with torch.no_grad(): decoder.output_heads[0].bias.add_(1.)
        with self.assertRaises(DecoderHeld): attempt.commit(generator=torch.Generator(), completion=exposure_bound)
        with self.assertRaises(ValueError): attempt.finish()
        self.assertEqual(attempt.status, 'held'); self.assertEqual(attempt.prefix, ())

    def test_wrong_component_or_context_is_rejected_before_neural_work(self):
        decoder = model(); bank = self.bank()
        for kwargs in ({'expected_context_sha256': digest('other context')},
                {'expected_backbone_component_sha256': digest('other backbone')},
                {'expected_decoder_sha256': digest('other decoder')}):
            with self.assertRaises(ValueError): session(decoder, bank, **kwargs)

    def test_replay_cannot_inject_rng_or_observation(self):
        actor = model(); result, _ = finish_exposure(session(actor, self.bank()), present=False)
        reference = frozen_reference(actor)
        for kwargs in ({'generator': torch.Generator()}, {'teacher_forced': True, 'observations': {S.event_path('S'): False}}):
            attempt = session(reference, self.bank(role='reference'), result); attempt.begin('S', (S,))
            with self.assertRaises(ValueError): attempt.commit(**kwargs, completion=exposure_bound)
            self.assertEqual(attempt.status, 'held')

    def test_own_actual_tiny_hybrid_qwen_forwards_produce_ratio_one(self):
        from transformers import Qwen3_5TextModel
        from policy_context_v2.cache_probe import tiny_config
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(704)
            backbone = Qwen3_5TextModel(tiny_config()).eval().requires_grad_(False)
            reference_backbone = copy.deepcopy(backbone)
            decoder = SharedDecoder(config(memory_width=32, memory_layers=(0, 1, 2))).float()
        reference_decoder = frozen_reference(decoder); forwards = []
        hooks = [net.register_forward_hook(lambda net, args, out: forwards.append(id(net)))
            for net in (backbone, reference_backbone)]
        ids = torch.tensor([[1, 2, 3, 4]])
        try:
            with torch.no_grad():
                actual = backbone(input_ids=ids, use_cache=False, past_key_values=None, output_hidden_states=True)
                independent = reference_backbone(input_ids=ids, use_cache=False, past_key_values=None, output_hidden_states=True)
        finally:
            for hook in hooks: hook.remove()
        self.assertEqual(forwards, [id(backbone), id(reference_backbone)])
        self.assertIsNone(actual.past_key_values); self.assertIsNone(independent.past_key_values)
        storage = {p.untyped_storage().data_ptr() for p in backbone.parameters()}
        self.assertFalse(any(p.untyped_storage().data_ptr() in storage for p in reference_backbone.parameters()))
        self.assertFalse(any(a.data_ptr() == b.data_ptr() for a, b in zip(actual.hidden_states, independent.hidden_states)))
        banks = [MemoryBank(output.hidden_states, torch.ones_like(ids, dtype=torch.bool), role=role,
            component_sha256=digest('actual tiny Qwen own-forward fixture '+role),
            context_sha256=digest(ids.tolist()), source_sha256=raster_tests.RasterTests.source_sha)
            for output, role in ((actual, 'editor'), (independent, 'reference'))]
        a, _ = finish_exposure(session(decoder, banks[0]), present=True, value=.123456789)
        r, _ = finish_exposure(session(reference_decoder, banks[1], a), replay=True)
        ratio = float((a['scores']['whole_log_prob'].detach()-r['scores']['whole_log_prob']).exp())
        self.assertAlmostEqual(ratio, 1., places=5)
        (-a['scores']['whole_log_prob']).backward()
        self.assertGreater(float(decoder.blocks[0].cross_attention.in_proj_weight.grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in (*backbone.parameters(), *reference_backbone.parameters(), *reference_decoder.parameters())))
        SessionTests.backbone_report = {'scope': 'tiny random CPU hybrid-Qwen text backbone only',
            'own_backbone_forwards': 2, 'hidden_state_count': len(actual.hidden_states), 'cache_returned': False,
            'reference_backbone_storage_disjoint': True, 'reference_hidden_storage_disjoint': True,
            'actor_log_prob': float(a['scores']['whole_log_prob'].detach()),
            'reference_log_prob': float(r['scores']['whole_log_prob']), 'ratio': ratio, 'ratio_absolute_tolerance': 1e-5,
            'optimizer_steps': 0, 'pretrained_weights_loaded': False}
