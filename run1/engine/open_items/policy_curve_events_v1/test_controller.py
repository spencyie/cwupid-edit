"""Guarded curve profile plus actual durable 1+1/v9 mathematical RGB fixtures.

Assessor flags below are explicitly fault-injected bookkeeping, not owner labels
or qualified semantic evidence. No production judge/quality gate is claimed.
"""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock
import numpy as np
import torch
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_decoder_v1 import SharedDecoder, frozen_reference, HeadSpec, QueryKey
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as raster_tests
from policy_branching_v1 import Branch, BranchPlan, IntegerChain
from policy_replace_v1 import DurableReplacementEpisode, EpisodeClosed, EpisodePending
from policy_tools_v4 import ToolsSession, payload
from .controller import run_single_curve, curve_config

CHANNEL = 'ToneCurvePV2012'
IDENTITY = [{'op': 'curves', 'params': {'curves': {CHANNEL: [[0, 0], [128, 128], [255, 255]]}}}]


def model():
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(817)
        return SharedDecoder(curve_config(memory_width=12, memory_layers=(0, 2), width=16,
            layers=2, attention_heads=4, feedforward_width=64)).double()


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raster_tests.RasterTests.setUpClass()
        evidence = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema = json.loads((evidence/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']

    def bank(self, role='editor', grad=False): return memory(role=role, grad=grad, source=raster_tests.RasterTests.source_sha)

    def run_curve(self, decoder, bank=None, **kwargs):
        return run_single_curve(decoder, bank or self.bank(), raster_tests.RasterTests.renderer,
            raster_tests.RasterTests.source, self.schema, channel=CHANNEL, max_fingerprint_bytes=2**22, **kwargs)

    def test_full_guarded_profile_uses_three_passes_and_restores_exact_original_float_types(self):
        actor = model(); reference = frozen_reference(actor); original = copy.deepcopy(IDENTITY)
        original[0]['params']['curves'][CHANNEL] = [[-.0, 0.], [128., 128.], [255., 255.]]
        before = copy.deepcopy(original); bank = self.bank(grad=True)
        result = self.run_curve(actor, bank, teacher_calls=original)
        replay = self.run_curve(reference, self.bank('reference'), replay=result)
        self.assertEqual(result['neural_passes'], 3)
        self.assertEqual(result['trace'], replay['trace']); self.assertEqual(result['plan_receipt'], replay['plan_receipt'])
        self.assertEqual(result['scores']['stage_event_counts'], {'S': 1, 'G': 1, 'V': 3})
        self.assertEqual(result['program'], IDENTITY)
        self.assertEqual(digest(result['restored_original_calls']), digest(original)); self.assertEqual(original, before)
        self.assertEqual(result['restored_original_calls'][0]['params']['curves'][CHANNEL][0][0].hex(), (-.0).hex())
        torch.testing.assert_close(result['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], rtol=1e-12, atol=1e-12)
        output, receipt = raster_tests.RasterTests.renderer.prepare(raster_tests.RasterTests.source).render(result['program'])
        self.assertTrue(np.isfinite(output).all()); self.assertEqual(receipt['model_calls'], result['program'])
        result['scores']['sft_loss'].backward()
        self.assertGreater(float(bank.hidden_states[0].grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in reference.parameters()))
        ControllerTests.guarded_report = {'scope': 'restricted global single-channel profile with tiny random decoder and mathematical RGB',
            'neural_passes': 3, 'stage_event_counts': result['scores']['stage_event_counts'],
            'ratio': float((result['scores']['whole_log_prob'].detach()-replay['scores']['whole_log_prob']).exp()),
            'full_actor_plan_bound': result['plan_receipt'] == replay['plan_receipt'],
            'original_number_types_and_signed_zero_restored': True, 'actual_v9_render_passed': True,
            'optimizer_steps': 0, 'complete_multi_operation_grammar_qualified': False}

    def test_absent_curve_has_only_root_event_and_one_neural_pass(self):
        result = self.run_curve(model(), teacher_calls=[])
        self.assertEqual(result['program'], []); self.assertEqual(result['restored_original_calls'], [])
        self.assertEqual(result['neural_passes'], 1); self.assertEqual(result['scores']['stage_event_counts'], {'S': 1})

    def test_one_unconditional_draw_and_frozen_replay_have_no_hidden_regeneration(self):
        actor = model(); reference = frozen_reference(actor); calls = []
        hook = actor.register_forward_hook(lambda *args: calls.append(1))
        try: result = self.run_curve(actor, generator=torch.Generator().manual_seed(14))
        finally: hook.remove()
        replay = self.run_curve(reference, self.bank('reference'), replay=result)
        self.assertEqual(result['trace'], replay['trace']); self.assertEqual(result['program'], replay['program'])
        self.assertEqual(len(calls), result['neural_passes']); self.assertIn(result['neural_passes'], (1, 3))

    def test_255_collapses_later_events_without_value_head_gradients(self):
        actor = model(); rows = []
        def capture(module, args, outputs):
            if args[0] == 'V':
                for raw in outputs[0]: raw.retain_grad(); rows.append(raw)
        hook = actor.register_forward_hook(capture)
        try: result = self.run_curve(actor, teacher_calls=[{'op': 'curves', 'params': {'curves': {CHANNEL: [[0, 255], [128, 255], [255, 255]]}}}])
        finally: hook.remove()
        self.assertEqual(result['scores']['stage_event_counts']['V'], 1)
        result['scores']['sft_loss'].backward()
        self.assertIsNotNone(rows[0].grad); self.assertTrue(all(r.grad is None for r in rows[1:]))
        self.assertEqual([s['scored'] for s in result['trace']['steps'] if s.get('stage') == 'V'], [True, False, False])

    def test_unsupported_original_modes_or_source_identity_fail_before_neural_work(self):
        actor = model(); calls = []; hook = actor.register_forward_hook(lambda *args: calls.append(1))
        try:
            unsupported = IDENTITY+[{'op': 'exposure', 'params': {'Exposure2012': .1}}]
            with self.assertRaises(ValueError): self.run_curve(actor, teacher_calls=unsupported)
            with self.assertRaises(ValueError): self.run_curve(actor, teacher_calls=[], generator=torch.Generator())
            wrong = memory(source=digest('different original'))
            with self.assertRaises(ValueError): self.run_curve(actor, wrong, teacher_calls=[])
        finally: hook.remove()
        self.assertEqual(calls, [])

    def test_integer_rule_refuses_wrong_head_future_parent_or_missing_predecessor(self):
        y = QueryKey('y', 'curves', -1)
        rule = IntegerChain(None, 0, 3)
        for head in (HeadSpec('y', 'categorical', ('V',), values=(False, True, 2, 3)),
                HeadSpec('y', 'categorical', ('V',), values=(0, 1, 3)), HeadSpec('y', 'normal', ('V',))):
            with self.assertRaises(ValueError): rule.check_head('V', head)
        with self.assertRaises(ValueError): BranchPlan('V', (Branch(y, integer_chain=IntegerChain(y.event_path('V'), 0, 3)),))
        cursor = BranchPlan('V', (Branch(y, integer_chain=IntegerChain('absent_previous', 0, 3)),), previous_paths=('absent_previous',)).cursor()
        self.assertEqual(cursor.next(), y)
        with self.assertRaises(ValueError): cursor.distribution(y, HeadSpec('y', 'categorical', ('V',), values=(0, 1, 2, 3)), torch.zeros(4))
        self.assertEqual(cursor.status, 'held')

    def binding(self, actor):
        return {'policy_identity_sha256': digest({'fixture': 'guarded neural curve policy',
                'decoder': actor.fingerprint(max_tensor_bytes=2**22)}),
            'request_sha256': digest('mathematical durable controller fixture request'), 'requirement_ids': ['mechanical'],
            'assessor_identity_sha256': digest('fault-injected fixture assessor; no semantic judgment'),
            'comparison_identity_sha256': digest('separate comparison fixture; not used for promotion')}

    def new_session(self):
        return ToolsSession.diagnostic(raster_tests.RasterTests.renderer, raster_tests.RasterTests.source, source_id='guarded-curve-durable-fixture')

    def test_actual_neural_controller_runs_inside_reserved_durable_one_plus_one(self):
        actor = model(); binding = self.binding(actor); before = raster_tests.RasterTests.source.copy()
        with tempfile.TemporaryDirectory(prefix='guarded-curve-1plus1-') as temp:
            path = Path(temp)/'episode.sqlite'; episode = DurableReplacementEpisode.create(path, self.new_session(), **binding)
            self.addCleanup(episode.close); generated = []; neural = []; start = time.perf_counter()
            def first(ticket):
                generated.append(episode.snapshot()['attempts_used'])
                result = self.run_curve(actor, teacher_calls=IDENTITY); neural.append(result['neural_passes'])
                return payload(result['program'])
            initial = episode.generate_and_execute(first, policy_identity_sha256=binding['policy_identity_sha256'])
            self.assertEqual(initial['status'], 'valid')
            trigger = {'episode_id': episode.snapshot()['episode_id'], 'attempt_id': initial['attempt_id'],
                'output_sha256': initial['output_sha256'], 'assessor_identity_sha256': binding['assessor_identity_sha256'],
                'flags': ['partial'], 'evidence_sha256': digest('explicit synthetic trigger injection, not owner/model assessment')}
            def repair(ticket):
                generated.append(episode.snapshot()['attempts_used'])
                result = self.run_curve(actor, teacher_calls=[]); neural.append(result['neural_passes'])
                return payload(result['program'])
            replacement = episode.generate_and_execute(repair, policy_identity_sha256=binding['policy_identity_sha256'], repair_trigger=trigger)
            seconds = time.perf_counter()-start
            self.assertEqual(replacement['status'], 'valid'); self.assertEqual(replacement['calls'], [])
            self.assertEqual(generated, [1, 2]); self.assertEqual(neural, [3, 1])
            self.assertIsNot(episode.execution(initial['attempt_id'])._context, episode.execution(replacement['attempt_id'])._context)
            np.testing.assert_array_equal(episode.image('original'), before)
            expected, _ = raster_tests.RasterTests.renderer.prepare(before).render([])
            np.testing.assert_array_equal(episode.image('current'), expected)
            with self.assertRaises(EpisodeClosed): episode.generate_and_execute(repair, policy_identity_sha256=binding['policy_identity_sha256'], repair_trigger=trigger)
            episode.retain_incumbent('fixture supplies no qualified independent comparison; retain incumbent')
            checkpoint = episode.checkpoint(); selected = episode.snapshot()['selected']; episode.close()
            restored = DurableReplacementEpisode.resume(path, self.new_session(), checkpoint=checkpoint, **binding)
            self.addCleanup(restored.close)
            self.assertEqual(restored.snapshot()['attempts_used'], 2); self.assertEqual(restored.snapshot()['selected'], selected)
            np.testing.assert_array_equal(raster_tests.RasterTests.source, before)
            ControllerTests.packet_report = {'scope': 'mathematical RGB + random neural controller + real v9/SQLite; synthetic trigger, no qualified assessor',
                'generation_callbacks': len(generated), 'durable_reserved_counts_before_generation': generated,
                'neural_passes_per_attempt': neural, 'attempts_used': 2, 'repair_calls': [],
                'fresh_renderer_contexts': True, 'original_unchanged': True, 'journal_resume_verified': True,
                'wall_seconds_excluding_fixture_setup_and_resume': seconds,
                'production_throughput_gate_qualified': False, 'optimizer_steps': 0}

    def test_neural_failure_after_durable_reservation_holds_charged_slot(self):
        actor = model(); binding = self.binding(actor); callbacks = []
        with tempfile.TemporaryDirectory(prefix='guarded-curve-failure-') as temp:
            episode = DurableReplacementEpisode.create(Path(temp)/'episode.sqlite', self.new_session(), **binding)
            self.addCleanup(episode.close)
            def fail(ticket):
                callbacks.append(episode.snapshot()['attempts_used'])
                return payload(self.run_curve(actor, teacher_calls=IDENTITY)['program'])
            with mock.patch.object(actor, 'forward', side_effect=RuntimeError('injected actual neural forward failure')):
                with self.assertRaisesRegex(RuntimeError, 'injected actual neural forward failure'):
                    episode.generate_and_execute(fail, policy_identity_sha256=binding['policy_identity_sha256'])
            self.assertEqual(callbacks, [1]); self.assertEqual(episode.snapshot()['attempts_used'], 1)
            self.assertEqual(episode.snapshot()['status'], 'infrastructure_hold')
            with self.assertRaises((EpisodeClosed, EpisodePending)): episode.generate_and_execute(fail, policy_identity_sha256=binding['policy_identity_sha256'])
            self.assertEqual(callbacks, [1])
