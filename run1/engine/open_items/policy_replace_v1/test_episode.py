"""Synthetic runtime fixtures and explicit fault injection; no owner labels."""
import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch

import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import CanonicalWorkframe, pixel_sha256
from policy_renderer_v3 import PolicyState
from policy_tools_v4 import ToolsSession, payload
from policy_terminal_reward_v1.assessment import _unwrap, AssessmentPending
from policy_colour_v9.runtime import ColourNativeRenderer, ColourGeometryContext
from . import ReplacementEpisode, EpisodeClosed, EpisodePending


class RegistrationTests(unittest.TestCase):
    def session(self):
        # Exact real classes, with no numeric renderer invocation: exercises
        # only the registry/type/admission boundary. Pixel tests are separate.
        renderer = object.__new__(ColourNativeRenderer)
        context = object.__new__(ColourGeometryContext); context.renderer = renderer
        frame = CanonicalWorkframe.from_source(np.full((2, 3, 3), .4, np.float32))
        context._active = SimpleNamespace(frame=frame)
        session = object.__new__(ToolsSession); session._context = context
        session._state = PolicyState(context); session.provenance = {'mode': 'diagnostic'}
        return session

    def test_v9_exact_pair_registered(self):
        session = self.session()
        self.assertIs(_unwrap(session, True), session)

    def test_diagnostic_admission_guard_remains(self):
        with self.assertRaises(AssessmentPending): _unwrap(self.session(), False)

    def test_mismatched_or_subclass_runtime_refused(self):
        session = self.session()
        class Subclass(ColourNativeRenderer): pass
        session._context.renderer = object.__new__(Subclass)
        with self.assertRaises(AssessmentPending): _unwrap(session, True)
        session = self.session()
        from policy_guarded_v8 import GuardedGeometryContext
        session._context = object.__new__(GuardedGeometryContext)
        session._context.renderer = object.__new__(ColourNativeRenderer)
        with self.assertRaises(AssessmentPending): _unwrap(session, True)

    def test_state_context_binding_remains(self):
        session = self.session(); session._state = PolicyState(object())
        with self.assertRaises(AssessmentPending): _unwrap(session, True)


def image():
    y, x = np.mgrid[:40, :60].astype(np.float32)
    return np.stack([.15+.6*x/60, .1+.7*y/40, .4+.1*x/60], -1)


class EpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import jpath_fast, training_renderer
        from policy_guarded_v8 import GuardedNativeRenderer
        cfg = Path(os.environ.get('POLICY_TEST_CFG', '/path/to/jpath_20261019/cfg_final.json'))
        models = Path(os.environ.get('POLICY_TEST_MODELS', '/path/to/jpath_20261019/fast/models_s3g'))
        if not cfg.exists() or not models.exists(): raise unittest.SkipTest('measured numeric bundle absent')
        cv2.setNumThreads(1); training_renderer._ACTIVE_BUNDLE_SHA = None
        cls.renderer = GuardedNativeRenderer(jpath_fast.Fast(cfg, models), look_catalog={})

    def episode(self, **overrides):
        kwargs = dict(request_sha256=digest('synthetic request'), requirement_ids=['fulfillment', 'protection', 'quality'],
                      assessor_identity_sha256=digest('test assessor'), comparison_identity_sha256=digest('test independent comparison'))
        kwargs.update(overrides)
        return ReplacementEpisode(ToolsSession.diagnostic(self.renderer, image(), source_id='synthetic-fixture'), **kwargs)

    def program(self):
        return payload([{'op': 'mask', 'params': {'name': 'm', 'spec': {'kind': 'linear', 'zero': [0, 0], 'full': [1, 0]}}},
            {'op': 'exposure', 'params': {'Exposure2012': .2}},
            {'op': 'exposure', 'params': {'Exposure2012': .1, 'target': 'm'}}])

    def trigger(self, episode, initial):
        return {'episode_id': episode.episode_id, 'attempt_id': initial['attempt_id'],
            'output_sha256': initial['output_sha256'], 'assessor_identity_sha256': digest('test assessor'),
            'flags': ['partial'], 'evidence_sha256': digest('synthetic failure-injection fixture; not a label')}

    def comparison(self, episode, repair):
        return {'episode_id': episode.episode_id, 'candidate_attempt_id': repair['attempt_id'],
            'candidate_output_sha256': repair['output_sha256'], 'incumbent_output_sha256': pixel_sha256(episode.image()),
            'comparison_identity_sha256': digest('test independent comparison'),
            'evidence_sha256': digest('synthetic comparison-injection fixture; not a label'),
            'improvement': 'better', 'requirements': dict.fromkeys(['fulfillment', 'protection', 'quality'], True)}

    def test_replace_removes_omitted_controls_masks_and_caches(self):
        episode = self.episode(); initial = episode.submit(self.program())
        first = episode.execution(initial['attempt_id'])
        repair = episode.submit(payload([]), repair_trigger=self.trigger(episode, initial))
        second = episode.execution(repair['attempt_id'])
        self.assertEqual(repair['status'], 'valid'); self.assertEqual(repair['calls'], [])
        self.assertIsNot(first._context, second._context)
        self.assertIsNot(first._context._contexts, second._context._contexts)
        self.assertEqual(second.ordinary, 1); self.assertEqual(second.reflection, 0)
        expected, _ = self.renderer.prepare(image(), source_id='synthetic-fixture').render([])
        np.testing.assert_array_equal(episode.image('current'), expected)
        self.assertEqual(episode.snapshot()['selected'], initial['attempt_id'])
        self.assertEqual(repair['receipt']['runtime']['model_calls'], [])
        np.testing.assert_array_equal(episode.image('original'), image())
        with self.assertRaises(EpisodeClosed): episode.submit(payload([]))

    def test_invalid_initial_consumes_attempt_then_original_repair(self):
        episode = self.episode(); invalid = episode.submit({'calls': [{'op': 'unknown', 'params': {}}]})
        self.assertEqual(invalid['status'], 'invalid'); self.assertEqual(episode.snapshot()['attempts_used'], 1)
        np.testing.assert_array_equal(episode.image(), image())
        repair = episode.submit(payload([])); self.assertEqual(repair['status'], 'valid')
        self.assertEqual(episode.snapshot()['selected'], 'original')
        with self.assertRaises(EpisodeClosed): episode.submit(payload([]))

    def test_two_invalid_attempts_exhaust_budget(self):
        episode = self.episode()
        for _ in range(2): self.assertEqual(episode.submit({'calls': 'wrong'})['status'], 'invalid')
        with self.assertRaises(EpisodeClosed): episode.submit(payload([]))
        self.assertEqual(episode.snapshot()['attempts_used'], 2)

    def test_invalid_repair_preserves_incumbent(self):
        episode = self.episode(); initial = episode.submit(self.program()); saved = episode.image()
        repair = episode.submit({'calls': 'wrong'}, repair_trigger=self.trigger(episode, initial))
        self.assertEqual(repair['status'], 'invalid'); np.testing.assert_array_equal(episode.image(), saved)
        self.assertEqual(episode.retain_incumbent('repair invalid')['status'], 'closed')

    def test_repair_requires_bound_failure_evidence(self):
        for missing in (True, False):
            episode = self.episode(); initial = episode.submit(payload([]))
            trigger = self.trigger(episode, initial); trigger['output_sha256'] = '0'*64
            with self.assertRaises(EpisodePending): episode.submit(payload([]), repair_trigger=None if missing else trigger)
            self.assertEqual(episode.snapshot()['attempts_used'], 2)
            self.assertEqual(episode.snapshot()['status'], 'infrastructure_hold')
            with self.assertRaises(EpisodeClosed): episode.submit(payload([]), repair_trigger=self.trigger(episode, initial))

    def test_unknown_or_failed_requirement_retains_incumbent(self):
        for value in (None, False, 1):
            episode = self.episode(); initial = episode.submit(self.program())
            repair = episode.submit(payload([]), repair_trigger=self.trigger(episode, initial))
            evidence = self.comparison(episode, repair); evidence['requirements']['quality'] = value
            state = episode.select_repair(evidence)
            self.assertEqual(state['selected'], initial['attempt_id'])
            self.assertEqual(state['decision']['status'], 'incumbent_retained_unresolved')

    def test_only_bound_complete_independent_comparison_promotes(self):
        episode = self.episode(); initial = episode.submit(self.program())
        repair = episode.submit(payload([]), repair_trigger=self.trigger(episode, initial))
        evidence = self.comparison(episode, repair); bad = copy.deepcopy(evidence)
        bad['comparison_identity_sha256'] = digest('test assessor')
        with self.assertRaises(ValueError): episode.select_repair(bad)
        self.assertEqual(episode.select_repair(evidence)['selected'], repair['attempt_id'])
        with self.assertRaises(EpisodeClosed): episode.select_repair(evidence)

    def test_infrastructure_fault_holds_without_new_generation(self):
        episode = self.episode()
        with patch.object(type(episode._seed._context), 'render', side_effect=OSError('synthetic disk fault')):
            with self.assertRaises(EpisodePending): episode.submit(payload([]))
        self.assertEqual(episode.snapshot()['attempts_used'], 1)
        self.assertEqual(episode.snapshot()['status'], 'infrastructure_hold')
        with self.assertRaises(EpisodeClosed): episode.submit(payload([]))
        np.testing.assert_array_equal(episode.image(), image())

    def test_runtime_valueerror_is_pending_not_invalid_program(self):
        episode = self.episode()
        with patch.object(type(episode._seed._context), 'render', side_effect=ValueError('synthetic renderer fault')):
            with self.assertRaises(EpisodePending): episode.submit(payload([]))
        self.assertEqual(episode.snapshot()['attempts'][0]['status'], 'infrastructure_pending')

    def test_identity_failure_in_validation_is_not_invalid_program(self):
        episode = self.episode(); calls = ToolsSession._calls
        def fail_on_candidate(session, arguments):
            if arguments == {'calls': 'wrong'}: session.contract['tools_code_sha256'] = {}
            return calls(session, arguments)
        with patch.object(ToolsSession, '_calls', fail_on_candidate):
            with self.assertRaises(EpisodePending): episode.submit({'calls': 'wrong'})
        self.assertEqual(episode.snapshot()['attempts'][0]['status'], 'infrastructure_pending')

    def test_artifact_rejected_repair_consumes_attempt_and_keeps_incumbent(self):
        from policy_safety_v1 import ArtifactRejected
        episode = self.episode(); initial = episode.submit(self.program()); saved = episode.image()
        with patch.object(ToolsSession, '_quality', side_effect=ArtifactRejected({'passed': False, 'test_fault': True})):
            repair = episode.submit(payload([]), repair_trigger=self.trigger(episode, initial))
        self.assertEqual(repair['status'], 'invalid'); self.assertEqual(episode.snapshot()['attempts_used'], 2)
        np.testing.assert_array_equal(episode.image(), saved)
        with self.assertRaises(EpisodeClosed): episode.submit(payload([]))

    def test_mask_readback_corruption_holds(self):
        episode = self.episode(); original = ToolsSession.step
        def corrupt(session, *args, **kwargs):
            output, receipt = original(session, *args, **kwargs)
            receipt['runtime']['masks'] = {}
            return output, receipt
        with patch.object(ToolsSession, 'step', corrupt):
            with self.assertRaises(EpisodePending): episode.submit(self.program())
        self.assertEqual(episode.snapshot()['status'], 'infrastructure_hold')

    def test_readback_mismatch_holds(self):
        episode = self.episode(); original = ToolsSession.step
        def corrupt(session, *args, **kwargs):
            output, receipt = original(session, *args, **kwargs)
            receipt['runtime']['program_sha256'] = '0'*64
            return output, receipt
        with patch.object(ToolsSession, 'step', corrupt):
            with self.assertRaises(EpisodePending): episode.submit(payload([]))
        self.assertEqual(episode.snapshot()['status'], 'infrastructure_hold')

    def test_borrowed_execution_mutation_holds(self):
        episode = self.episode(); initial = episode.submit(payload([]))
        episode.execution(initial['attempt_id']).step(self.program())
        with self.assertRaises(EpisodePending): episode.submit(payload([]), repair_trigger=self.trigger(episode, initial))
        self.assertEqual(episode.snapshot()['attempts_used'], 1)

    def test_borrowed_invalid_attempt_also_holds_without_counter_change(self):
        episode = self.episode(); initial = episode.submit(payload([]))
        execution = episode.execution(initial['attempt_id']); before = execution.snapshot()
        with self.assertRaises(ValueError): execution.step({'calls': 'wrong'})
        self.assertEqual(execution.snapshot(), before)
        with self.assertRaises(EpisodePending): episode.retain_incumbent('outside invalid attempt')

    def test_returns_copies_and_legacy_merge_horizon_preserved(self):
        episode = self.episode(); initial = episode.submit(self.program())
        initial['calls'].clear(); exposed = episode.image(); exposed[:] = 0
        self.assertTrue(episode.snapshot()['attempts'][0]['calls'])
        self.assertGreater(float(episode.image().max()), 0)
        legacy = ToolsSession.diagnostic(self.renderer, image())
        legacy.step(self.program())
        legacy.step(payload([]))
        self.assertTrue(legacy.snapshot()['calls'])
        for _ in range(2): legacy.step(payload([]))
        with self.assertRaises(ValueError): legacy.step(payload([]))
        legacy.step(payload([]), phase='reflection')
        with self.assertRaises(ValueError): legacy.step(payload([]), phase='reflection')
        self.assertEqual(legacy.ordinary, 4); self.assertEqual(legacy.reflection, 1)

    def test_assessor_cannot_be_its_own_comparison(self):
        with self.assertRaises(ValueError): self.episode(comparison_identity_sha256=digest('test assessor'))

    def test_unique_episode_binding_refuses_old_trigger(self):
        first = self.episode(); a = first.submit(payload([]))
        second = self.episode(); second.submit(payload([]))
        self.assertNotEqual(first.episode_id, second.episode_id)
        with self.assertRaises(EpisodePending): second.submit(payload([]), repair_trigger=self.trigger(first, a))

    def test_output_mode_is_fixed_and_safety_cache_is_fresh(self):
        seed = ToolsSession.diagnostic(self.renderer, image(), reference_target=image())
        fresh = seed.fresh_from_original()
        self.assertIsNot(fresh._quality_reference, seed._quality_reference)
        self.assertIsNot(fresh._quality_reference._views, seed._quality_reference._views)
        episode = self.episode(); initial = episode.submit(payload([]))
        with self.assertRaises(EpisodePending):
            episode.submit(payload([]), repair_trigger=self.trigger(episode, initial), export=True)
        self.assertEqual(episode.snapshot()['attempts_used'], 2)

    def test_nonidentity_warp_is_not_inherited_by_repair(self):
        episode = self.episode(); calls = self.program()['calls']
        calls += [{'op': 'warp', 'params': {'quad': [[.03, .02], [.96, .02], [.97, .97], [.02, .98]]}}]
        initial = episode.submit(payload(calls))
        self.assertEqual(initial['status'], 'valid')
        context = episode.execution(initial['attempt_id'])._context
        self.assertNotEqual(context.frame.source_sha256, context.original_sha256)
        repair = episode.submit(payload([]), repair_trigger=self.trigger(episode, initial))
        self.assertEqual(repair['status'], 'valid')
        context = episode.execution(repair['attempt_id'])._context
        self.assertEqual(context.frame.source_sha256, context.original_sha256)


class V9EpisodeTests(EpisodeTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        directory = Path(__file__).parents[1]/'masks_20261021'
        if not (directory/'local_ops.npz').exists(): raise unittest.SkipTest('archived local numeric bundle absent')
        cls.renderer = ColourNativeRenderer(cls.renderer.F, look_catalog={})

    def program(self):
        calls = super().program()['calls']
        return payload(calls + [{'op': 'local_hue', 'params': {'target': 'm', 'LocalHue': .2, 'CorrectionAmount': 1}},
            {'op': 'local_toning', 'params': {'target': 'm', 'LocalToningHue': 240, 'LocalToningSaturation': .1, 'CorrectionAmount': 1}}])

    def test_explicit_v9_backend_registration(self):
        import training_executor as shared
        renderer = shared.policy_renderer('v9', self.renderer.F, {'synthetic_test_only': True})
        self.assertIs(type(renderer), ColourNativeRenderer)
        self.assertEqual(shared._backend(renderer), 'v9')
        self.assertEqual(shared._backend_from_contract({'policy_contract': renderer.identity['policy_contract']}), 'v9')
        with self.assertRaises(ValueError): shared.policy_renderer('arbitrary', self.renderer.F, {})

    def test_native_export_retains_source_and_full_program_readback(self):
        episode = self.episode(); initial = episode.submit(self.program(), export=True)
        self.assertEqual(initial['status'], 'valid'); self.assertEqual(initial['output_shape'], [40, 60, 3])
        self.assertTrue(initial['receipt']['runtime']['masks'])
        repair = episode.submit(payload([]), repair_trigger=self.trigger(episode, initial), export=True)
        expected, _ = self.renderer.prepare(image()).render([], export=True)
        np.testing.assert_array_equal(episode.image('current'), expected)
        self.assertEqual(repair['receipt']['runtime']['model_calls'], [])

    def test_actual_v9_current_state_target_distance(self):
        from policy_training_v3 import adapter
        from policy_training_v3.test_adapter import fixture_source
        from policy_terminal_reward_v1 import VerifiedNativeTarget, assess_current
        import training_renderer_io
        with tempfile.TemporaryDirectory() as tmp:
            selection, pair, stage, seal = fixture_source(Path(tmp)/'source')
            sources = adapter.SourceSet(selection, adapter.sources.sha_file(selection), scope_seal=seal)
            renderer = ColourNativeRenderer(self.renderer.F, look_catalog={},
                source_admission_registry_sha256=digest(sources.registry))
            source = training_renderer_io.decode_srgb((stage/'before.jpg').read_bytes())
            session = ToolsSession.diagnostic(renderer, source, source_id=pair)
            session.step(self.program()); before = session.snapshot()
            target = VerifiedNativeTarget.from_source_set(sources, pair)
            result = assess_current(session, target, diagnostic=True)
            self.assertTrue(result['native_quality_assessed'])
            self.assertFalse(result['training_admission_granted'])
            self.assertEqual(result['program_sha256'], digest(before['calls']))
            self.assertEqual(result['native']['shape'], [542, 722, 3])
            self.assertEqual(session.snapshot(), before)
            self.assertEqual(result['model_transactions_added'], 0)

    def test_guard_registration_retains_exact_identity_refusals(self):
        from policy_training_v3.adapter import require_training_safety
        require_training_safety(self.renderer)
        original = copy.deepcopy(self.renderer.identity)
        for change in ('training_safety', 'native_colour'):
            try:
                self.renderer.identity[change] = {'forged': True}
                with self.assertRaises(ValueError): require_training_safety(self.renderer)
            finally: self.renderer.identity = copy.deepcopy(original)
        class Subclass(ColourNativeRenderer): pass
        with self.assertRaises(ValueError): require_training_safety(object.__new__(Subclass))

    def test_original_synthetic_shared_admission_then_replace(self):
        # Existing real admission path, but every source/release is explicitly
        # a generated test fixture. No corpus row or owner label is created.
        import training_executor as shared
        from policy_training_v3 import adapter
        from policy_training_v3.test_adapter import fixture_source
        from training_executor_integration_v4.check import release_for
        from policy_tools_v4 import export_contract
        exclusion_path = Path(os.environ.get('POLICY_TEST_EXCLUSIONS',
            '/path/to/2026-10-22/can/work/native_v6_integration_inputs/training_exclusion_identity.json'))
        if not exclusion_path.exists(): self.skipTest('sealed study exclusion supplement absent')
        exclusions = adapter.checked(exclusion_path, adapter.STUDY_EXCLUSION_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection, pair, stage, seal = fixture_source(root/'source', cohort='train',
                original_actions=[{'op': 'exposure', 'params': {'Exposure2012': 1}}])
            registry = {'schema': 'training-source-registry/1', 'source_selection_sha256': adapter.sources.sha_file(selection),
                'source_receipts_sha256': seal['index_sha256'], 'evaluation_family_ids': [], 'renderer_fit_ids': [],
                'development_ids': exclusions['excluded_ids'], 'excluded_before_image_sha256': exclusions['before_image_sha256'],
                'study_exclusion_supplement': {'path': str(exclusion_path), 'sha256': adapter.STUDY_EXCLUSION_SHA256}}
            sources = adapter.SourceSet(selection, adapter.sources.sha_file(selection), scope_seal=seal, training_registry=registry)
            renderer = ColourNativeRenderer(self.renderer.F, look_catalog={}, source_admission_registry_sha256=digest(registry))
            contract = export_contract(renderer)
            with patch('training_relabel.fit', side_effect=AssertionError('original SFT must not fit')):
                built = shared.build_original_policy_candidate(sources, pair, renderer, root/'candidate', contract=contract)
            release = release_for(root, built, registry)
            execution = shared.load_policy_session(sources, pair, renderer, root/'candidate',
                contract=contract, release=release, training_registry=registry)
            original_example = execution.training_example()
            episode = ReplacementEpisode(execution, request_sha256=digest('synthetic request'), requirement_ids=['quality'],
                assessor_identity_sha256=digest('test assessor'), comparison_identity_sha256=digest('test independent comparison'))
            initial = episode.submit(payload([]))
            fresh = episode.execution(initial['attempt_id'])
            self.assertEqual(fresh.training_example()['tool_call'], original_example['tool_call'])
            np.testing.assert_array_equal(fresh.training_example()['input_rgb'], original_example['input_rgb'])
            self.assertEqual(episode.snapshot()['binding']['shared_executor_binding'], execution._binding)
            execution.step(payload([]))
            with self.assertRaises(EpisodePending): episode.retain_incumbent('bootstrap mutated outside episode')


if __name__ == '__main__': unittest.main()
