"""Real-runtime tool vocabulary checks; no image download, teacher or training."""
import argparse
import copy
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
import cv2
import numpy as np
import jpath_fast
import training_renderer
from action_units_v2 import canonical, digest
from policy_renderer_v3 import PolicyRenderer
from policy_detail_v4.runtime import DetailPolicyRenderer
from policy_geometry_v5.runtime import GeometryPolicyRenderer
from policy_geometry_v5.operators import IDENTITY
from policy_training_v3 import adapter
from policy_training_v3.test_adapter import fixture_source, fitted
from .schema import export_contract, validate_payload, payload, write_contract
from .runner import ToolsSession

_ARGS = None
_REPORT = {}


def image():
    y, x = np.mgrid[:542, :722].astype(np.float32)
    return np.stack([.1+.7*x/722, .15+.6*y/542, .4+.06*np.sin(x*.7)*np.cos(y*.6)], -1)


def mask():
    return {'op': 'mask', 'params': {'name': 'right', 'spec': {'kind': 'polygon',
        'points': [[.5, 0], [1, 0], [1, 1], [.5, 1]], 'opacity': .5}}}


def program():
    return [mask(), {'op': 'exposure', 'params': {'Exposure2012': .2}},
            {'op': 'clarity', 'params': {'amount': .2, 'target': 'right'}},
            {'op': 'blur', 'params': {'radius': 1, 'target': 'right'}},
            {'op': 'grain', 'params': {'GrainAmount': 15, 'GrainSeed': 7, 'target': 'right'}}]


class ToolChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(0)
        assert cv2.getNumThreads() == 1
        training_renderer._ACTIVE_BUNDLE_SHA = None
        cls.F = jpath_fast.Fast(_ARGS.cfg, _ARGS.models)
        from policy_native_v6 import NativePolicyRenderer
        cls.renderers = {'v3': PolicyRenderer(cls.F), 'v4': DetailPolicyRenderer(cls.F), 'v5': GeometryPolicyRenderer(cls.F),
                         'v6': NativePolicyRenderer(cls.F)}
        cls.contracts = {key: export_contract(renderer) for key, renderer in cls.renderers.items()}

    def test_registered_boundaries_and_all_mask_types(self):
        contract = self.contracts['v4']; renderer = self.renderers['v4']
        specifications = [
            {'kind': 'linear', 'zero': [0, 0], 'full': [1, 1]},
            {'kind': 'radial', 'center': [.5, .5], 'radius': [.2, .3]},
            {'kind': 'polygon', 'points': [[0, 0], [1, 0], [0, 1]]},
            {'kind': 'brush', 'dabs': [{'point': [.5, .5], 'radius': .1}]},
            {'kind': 'luminance', 'range': [0, .2, .8, 1]},
            {'kind': 'color', 'point': [.5, .5]}, {'kind': 'color', 'rgb': [.2, .3, .4]},
            {'kind': 'combine', 'components': [{'mode': 'add', 'spec': {'kind': 'radial', 'center': [.5, .5], 'radius': [.2, .2]}}]}]
        for spec in specifications:
            calls = [{'op': 'mask', 'params': {'name': 'm', 'spec': spec}}]
            validate_payload(contract, payload(calls)); validate_payload(contract, payload(renderer.normalize(calls)))
        for amount in [-1, 0, 1]:
            validate_payload(contract, payload([{'op': 'dehaze', 'params': {'amount': amount, 'color': 0}},
                                                 {'op': 'clarity', 'params': {'amount': amount}}]))
        for name, resource in renderer.look_catalog.items():
            for amount in resource['span']:
                validate_payload(contract, payload([{'op': 'look', 'params': {'name': name, 'amount': amount}}]))

    def test_hidden_payloads_and_strict_types_are_refused(self):
        bad = [
            [{'op': 'local', 'params': {'corrections': []}}], [{'op': 'profile', 'params': {'xml': '<x/>'}}],
            [{'op': 'dehaze', 'params': {'Dehaze': 50}}], [{'op': 'clarity', 'params': {'amount': True}}],
            [{'op': 'exposure', 'params': {'Exposure2012': float('nan')}}],
            [{'op': 'exposure', 'params': {'target': 'right'}}],
            [{'op': 'mask', 'params': {'name': 'r', 'spec': {'kind': 'raster', 'array': [[1]]}}}],
            [{'op': 'curves', 'params': {'curves': {'ToneCurvePV2012': [[0, 0, 0], [255, 255]]}}}],
            [{'op': 'mask', 'params': {'name': 'r', 'spec': {'kind': 'color', 'rgb': [0, 0, 0], 'point': [.5, .5]}}}],
            [{'op': 'blur', 'params': {'radius': 1, 'matrix': [[1]]}}],
            [{'op': 'grain', 'params': {'GrainAmount': 0, 'GrainSeed': .5}}]]
        for calls in bad:
            with self.assertRaises(ValueError): validate_payload(self.contracts['v4'], payload(calls))
        with self.assertRaises(ValueError): validate_payload(self.contracts['v4'], {'calls': [], 'backend': 'v5'})
        with self.assertRaises(ValueError): validate_payload(self.contracts['v4'], payload([{'op': 'look', 'params': {'name': 'unregistered'}}]))
        tampered = copy.deepcopy(self.contracts['v4']); tampered['schema_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'hash differs'): validate_payload(tampered, payload([]))

    def test_schema_and_runtime_failures_do_not_advance_state_or_horizon(self):
        session = ToolsSession.diagnostic(self.renderers['v4'], image())
        with self.assertRaisesRegex(ValueError, 'not an admitted'):
            session.training_example()
        session.step(payload([mask()]))
        # A real partial update may reference the preceding mask definition.
        session.step(payload([{'op': 'clarity', 'params': {'amount': .2, 'target': 'right'}}]))
        before = session.snapshot()
        bad = [payload([{'op': 'clarity', 'params': {'amount': 2}}]),
               payload([{'op': 'clarity', 'params': {'amount': .2, 'target': 'missing'}}]),
               payload([{'op': 'curves', 'params': {'curves': {'ToneCurvePV2012': [[255, 0], [0, 255]]}}}]),
               payload([{'op': 'curves', 'params': {'ParametricShadowSplit': 90}}])]
        for value in bad:
            with self.assertRaises(ValueError): session.step(value)
            assert session.snapshot() == before
        with self.assertRaises(ValueError): session.step(payload([]), phase='invalid')
        assert session.snapshot() == before
        session.step(payload([])); session.step(payload([]))
        before = session.snapshot()
        with self.assertRaises(ValueError): session.step(payload([]))
        assert session.snapshot() == before
        session.step(payload([]), phase='reflection'); before = session.snapshot()
        for phase in ['ordinary', 'reflection']:
            with self.assertRaises(ValueError): session.step(payload([]), phase=phase)
            assert session.snapshot() == before

    def test_sft_rl_full_program_and_native_share_the_real_v4_path(self):
        session = ToolsSession.diagnostic(self.renderers['v4'], image())
        full = payload(program()); sft, sr = session.sft(full)
        rl, rr = session.step(full); assert np.array_equal(sft, rl)
        native_sft, _ = session.sft(full, export=True)
        native_rl, _ = session.step(full, export=True)
        assert np.array_equal(native_sft, native_rl)
        assert sr['schema_sha256'] == rr['schema_sha256']

    def test_v5_is_explicit_and_preserves_v4_identity_and_absolute_geometry(self):
        old = ToolsSession.diagnostic(self.renderers['v4'], image())
        new = ToolsSession.diagnostic(self.renderers['v5'], image())
        expected, _ = old.sft(payload(program()))
        expected_native, _ = old.sft(payload(program()), export=True)
        for calls in [program(), [{'op': 'warp', 'params': {'quad': IDENTITY}}]+program()]:
            actual, _ = new.sft(payload(calls)); assert np.array_equal(expected, actual)
            native_identity, _ = new.sft(payload(calls), export=True)
            assert np.array_equal(native_identity, expected_native)
        warp = {'op': 'warp', 'params': {'quad': [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]}}
        with self.assertRaises(ValueError): validate_payload(self.contracts['v4'], payload([warp]))
        calls = [warp]+program(); a, _ = new.sft(payload(calls)); b, _ = new.step(payload(calls))
        assert np.array_equal(a, b) and not np.array_equal(a, expected)
        native, _ = new.sft(payload(calls), export=True); native_rl, _ = new.step(payload(calls), export=True)
        assert np.array_equal(native, native_rl)
        before = new.snapshot()
        for quad in [[[0, 0], [1, 1], [1, 0], [0, 1]], [[0, 0], [1, 0], [1, 0], [0, 1]]]:
            with self.assertRaises(ValueError): new.step(payload([{'op': 'warp', 'params': {'quad': quad}}]))
            assert new.snapshot() == before
        for extra in [{'H': [[1]]}, {'target': 'right'}, {'aspect': 1}]:
            with self.assertRaises(ValueError): validate_payload(self.contracts['v5'], payload([{'op': 'warp', 'params': {**warp['params'], **extra}}]))

    def test_v5_sidecar_binds_original_input_and_source_release_stays_closed(self):
        with tempfile.TemporaryDirectory(prefix='policy-v5-sidecar-') as folder:
            root = Path(folder); selection, pair, _, seal = fixture_source(root/'source')
            source_set = adapter.SourceSet(selection, adapter.sources.sha_file(selection), scope_seal=seal)
            renderer = GeometryPolicyRenderer(self.F, source_admission_registry_sha256=digest(source_set.registry))
            calls = [{'op': 'warp', 'params': {'quad': [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]}}]+program()
            out = root/'candidate'; adapter.build_candidate(source_set, pair, renderer, calls, out, fit_record=fitted())
            loaded = adapter.load_candidate(source_set, pair, renderer, out)
            _, _, context, _ = adapter._context(source_set, pair, renderer)
            assert np.array_equal(loaded['canonical_input'], context.frame.canonical_rgb)
            assert not np.array_equal(loaded['canonical_input'], loaded['context'].frame.canonical_rgb)
            replay, _ = context.render(loaded['model_target']); assert np.array_equal(replay, loaded['output'])
            with self.assertRaisesRegex(ValueError, 'training requires'):
                ToolsSession.from_admitted(source_set, pair, renderer, out, release={}, training_registry={})

    def test_cumulative_mask_and_point_failures_leave_counters_unchanged(self):
        session = ToolsSession.diagnostic(self.renderers['v4'], image()[::8, ::8])
        definitions = [{'op': 'mask', 'params': {'name': 'm'+str(i), 'spec': {
            'kind': 'radial', 'center': [.5, .5], 'radius': [.2, .2]}}} for i in range(16)]
        session.step(payload(definitions)); before = session.snapshot()
        extra = {'op': 'mask', 'params': {'name': 'extra', 'spec': {
            'kind': 'radial', 'center': [.5, .5], 'radius': [.2, .2]}}}
        validate_payload(session.contract, payload([extra]))
        with self.assertRaises(ValueError): session.step(payload([extra]))
        assert session.snapshot() == before
        session = ToolsSession.diagnostic(self.renderers['v4'], image()[::8, ::8])
        too_large = payload([{'op': 'mask', 'params': {'name': 'b', 'spec': {'kind': 'brush',
            'dabs': [{'point': [.123456789, .987654321], 'radius': .123456789}]*1024}}}])
        validate_payload(session.contract, too_large)
        assert len(canonical(too_large['calls'])) > 32768
        before = session.snapshot()
        with self.assertRaises(ValueError): session.step(too_large)
        assert session.snapshot() == before
        points = [[0, 0], [1, 0], [1, 1], [0, 1]]*256
        session = ToolsSession.diagnostic(self.renderers['v4'], image()[::8, ::8])
        session.step(payload([{'op': 'mask', 'params': {'name': 'full', 'spec': {'kind': 'polygon', 'points': points}}}]))
        before = session.snapshot()
        with self.assertRaises(ValueError): session.step(payload([extra]))
        assert session.snapshot() == before

    def test_admitted_sft_example_uses_original_input_and_shared_tool_arguments(self):
        # This is a synthetic release fixture, never a real source approval.
        with tempfile.TemporaryDirectory(prefix='policy-tool-release-') as folder:
            root = Path(folder); selection, pair, _, seal = fixture_source(root/'source', cohort='train',
                original_actions=[{'op': 'exposure', 'params': {'Exposure2012': 1}}])
            excluded_path = Path(getattr(_ARGS, 'study_exclusions', '/path/to/lrxm/jpath/target_fit_sources_20261023/training_exclusion_identity.json'))
            exclusions = adapter.checked(excluded_path, adapter.STUDY_EXCLUSION_SHA256)
            registry = {'schema': 'training-source-registry/1', 'source_selection_sha256': adapter.sources.sha_file(selection),
                'source_receipts_sha256': seal['index_sha256'], 'evaluation_family_ids': [], 'renderer_fit_ids': [],
                'development_ids': exclusions['excluded_ids'], 'excluded_before_image_sha256': exclusions['before_image_sha256'],
                'study_exclusion_supplement': {'path': str(excluded_path), 'sha256': adapter.STUDY_EXCLUSION_SHA256}}
            source_set = adapter.SourceSet(selection, adapter.sources.sha_file(selection), scope_seal=seal, training_registry=registry)
            from policy_guarded_v8 import GuardedNativeRenderer
            renderer = GuardedNativeRenderer(self.F, source_admission_registry_sha256=digest(registry))
            # Core §§13.3,14.6: only original human actions can become SFT
            # targets. The synthetic source fixture records literal exposure.
            out = root/'candidate'; record = adapter.build_original_candidate(source_set, pair, renderer, out)
            release = {'schema': adapter.RELEASE_SCHEMA, 'candidate_sha256': record['candidate_sha256'],
                'program_sha256': record['program_sha256'], 'executor_identity_sha256': record['executor_identity_sha256'],
                'source_binding_sha256': digest(record['source']), 'source_registry_sha256': digest(registry),
                'declared_by': 'SYNTHETIC TOOL TEST ONLY', 'purposes': ['sft', 'rl'], 'gates': {}}
            for gate in ['source_qualification', 'corpus_split_dedup', 'prompt_semantics', 'outcome_quality']:
                path = root/(gate+'.json'); path.write_text('{"fixture_only":true}')
                release['gates'][gate] = {'status': 'passed', 'criterion': 'synthetic fixture declaration only',
                    'evidence': {'path': str(path), 'sha256': adapter.sources.sha_file(path)}}
                if gate in ['source_qualification', 'corpus_split_dedup']:
                    authority = root/(gate+'_authority.json'); authority.write_text('{"synthetic_current_authority":true}')
                    release['gates'][gate]['current_completeness_authority'] = {
                        'status': 'complete_for_declared_training_population', 'population': 'synthetic fixture only',
                        'evidence_path': str(authority), 'evidence_sha256': adapter.sources.sha_file(authority)}
            session = ToolsSession.from_admitted(source_set, pair, renderer, out, release=release, training_registry=registry)
            example = session.training_example(); _, _, original_context, _ = adapter._context(source_set, pair, renderer)
            assert np.array_equal(example['input_rgb'], original_context.frame.canonical_rgb)
            assert example['tool_call']['name'] == 'edit_image'
            validate_payload(session.contract, example['tool_call']['arguments'])
            a, _ = session.sft(example['tool_call']['arguments']); b, _ = session.step(example['tool_call']['arguments'])
            assert np.array_equal(a, b)

    def test_model_size_bounds_and_schema_artifacts(self):
        calls = []
        for i in range(16):
            name = 'm'+str(i).zfill(2)+'x'*17
            points = [[0, 0], [1, 0], [1, 1], [0, 1]]*16
            calls.append({'op': 'mask', 'params': {'name': name, 'spec': {'kind': 'polygon', 'points': points}}})
        for op, key in [('exposure', 'Exposure2012'), ('contrast', 'Contrast2012'), ('highlights', 'Highlights2012'),
                        ('shadows', 'Shadows2012'), ('whites', 'Whites2012'), ('blacks', 'Blacks2012'), ('clarity', 'amount')]:
            for i in range(16): calls.append({'op': op, 'params': {key: 0, 'target': 'm'+str(i).zfill(2)+'x'*17}})
        normalized = self.renderers['v4'].normalize(calls)
        validate_payload(self.contracts['v4'], payload(normalized))
        assert len(normalized) == 128 and len(canonical(normalized)) <= 32768
        sizes = {'bounded_calls': len(normalized), 'bounded_geometry_points': 1024,
                 'bounded_calls_canonical_utf8_bytes': len(canonical(normalized)),
                 'bounded_wrapped_payload_canonical_utf8_bytes': len(canonical(payload(normalized))),
                 'context_reference_tokens': 24576, 'tokenizer_specific_context_fit': 'pending; bytes are not token counts'}
        for key, contract in self.contracts.items():
            path = Path(_ARGS.out)/(key+'_contract.json'); write_contract(self.renderers[key], path)
            sizes[key] = {'schema_canonical_utf8_bytes': contract['schema_canonical_utf8_bytes'], 'schema_sha256': contract['schema_sha256']}
        _REPORT['sizes'] = sizes

    def test_all_frozen_real_witnesses_match_the_actual_schema(self):
        results = []
        for path in _ARGS.witness:
            raw = Path(path).read_bytes(); calls = json.loads(raw)
            item = {'path': path, 'file_sha256': hashlib.sha256(raw).hexdigest(), 'calls': len(calls), 'backends': {}}
            for key, renderer in self.renderers.items():
                normalized = renderer.normalize(calls)
                validate_payload(self.contracts[key], payload(normalized))
                item['backends'][key] = {'status': 'schema_and_runtime_normalization_passed', 'program_sha256': digest(normalized),
                                         'wrapped_canonical_utf8_bytes': len(canonical(payload(normalized)))}
            results.append(item)
        _REPORT['real_witnesses'] = results


def main():
    global _ARGS
    p = argparse.ArgumentParser(); p.add_argument('--cfg', required=True); p.add_argument('--models', required=True)
    p.add_argument('--out', required=True); p.add_argument('--witness', action='append', default=[])
    p.add_argument('--study-exclusions', default='/path/to/lrxm/jpath/target_fit_sources_20261023/training_exclusion_identity.json')
    _ARGS = p.parse_args(); Path(_ARGS.out).mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); suite = unittest.defaultTestLoader.loadTestsFromTestCase(ToolChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    _REPORT.update(tests=result.testsRun, failed=len(result.failures)+len(result.errors), skipped=len(result.skipped),
                   seconds=time.monotonic()-started, scope='real operators on mathematical fixtures; real witness JSON only, no new photo decode')
    (Path(_ARGS.out)/'report.json').write_bytes(canonical(_REPORT)+b'\n')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__': raise SystemExit(main())
