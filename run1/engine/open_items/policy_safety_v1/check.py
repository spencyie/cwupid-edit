"""Focused case011 regression and synthetic integration checks; no fitting.

Run in a fresh worker with the real numeric bundle. Synthetic declarations in
this module exercise admission mechanics and do not release any corpus row.
"""
import argparse
import copy
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import jpath_fast
from action_units_v2 import digest
from training_renderer_io import decode_srgb
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_guarded_v8 import GuardedNativeRenderer
from policy_native_v6 import NativePolicyRenderer
from policy_tools_v4 import ToolsSession, export_contract, payload, validate_payload
from policy_training_v3 import adapter
from policy_training_v3.test_adapter import fixture_source, fitted
from policy_terminal_reward_v1 import VerifiedNativeTarget, assess_current, AssessmentPending
import training_executor
from . import ArtifactReference, ArtifactRejected, CurveRejected, validate_curves, constrain_advantages, identity


def curve(points, target=None):
    params = {'curves': {'ToneCurvePV2012': points}}
    if target is not None: params['target'] = target
    return {'op': 'curves', 'params': params}


def refused(function, error=ValueError):
    try: function()
    except error as caught: return str(caught)
    raise AssertionError('expected rejection did not occur')


def synthetic_release(root, record, registry):
    release = {'schema': adapter.RELEASE_SCHEMA, 'candidate_sha256': record['candidate_sha256'],
        'program_sha256': record['program_sha256'], 'executor_identity_sha256': record['executor_identity_sha256'],
        'source_binding_sha256': digest(record['source']), 'source_registry_sha256': digest(registry),
        'purposes': ['sft', 'rl'], 'declared_by': 'SYNTHETIC GUARD REGRESSION ONLY', 'gates': {}}
    for gate in ['source_qualification', 'corpus_split_dedup', 'prompt_semantics', 'outcome_quality']:
        evidence = root/(gate+'.json'); adapter.write(evidence, {'synthetic_fixture_only': True, 'gate': gate})
        release['gates'][gate] = {'status': 'passed', 'criterion': 'synthetic fixture only',
            'evidence': {'path': str(evidence), 'sha256': adapter.sources.sha_file(evidence)}}
        if gate in ['source_qualification', 'corpus_split_dedup']:
            authority = root/(gate+'_authority.json'); adapter.write(authority, {'synthetic_authority_only': gate})
            release['gates'][gate]['current_completeness_authority'] = {
                'status': 'complete_for_declared_training_population', 'population': 'synthetic fixture only',
                'evidence_path': str(authority), 'evidence_sha256': adapter.sources.sha_file(authority)}
    return release


def run(args):
    cv2.setNumThreads(1)
    results = {'scope': 'case011 plus focused synthetic controls; no 100-image rerun',
               'checks': {}, 'training_launched': False, 'fitting_launched': False}
    start = time.perf_counter()
    def check(name, function):
        t = time.perf_counter()
        value = function()
        results['checks'][name] = {'passed': True, 'seconds': time.perf_counter()-t, 'details': value}
        print('PASS '+name, flush=True)

    smooth = curve([[0, 0], [64, 58], [128, 128], [192, 198], [255, 255]])
    def boundaries():
        for kind in ['natural', 'clamped', 'pchip']:
            validate_curves([curve([[0, 0], [255, 255]]), smooth], spline=kind)
        cases = {'reversed_knots': curve([[0, 0], [128, 180], [192, 120], [255, 255]]),
            'monotone_knots_spline_reversal': curve([[0, 0], [64, 1], [128, 250], [255, 255]]),
            'steep_linear': curve([[0, 0], [50, 255]]),
            'fractional_knots': curve([[0, 0], [128.2, 128], [255, 255]]),
            'boolean_knots': curve([[0, False], [255, 255]]),
            'duplicate_x': curve([[0, 0], [0, 1], [255, 255]]),
            'local_reversal': curve([[0, 0], [128, 180], [192, 120], [255, 255]], 'subject')}
        return {name: refused(lambda c=c: validate_curves([c], spline='natural'), CurveRejected)
                for name, c in cases.items()}
    check('evaluated_spline_boundaries_global_and_local', boundaries)

    source = decode_srgb(args.case/'before.jpg'); target = decode_srgb(args.case/'final.jpg')
    old_calls = json.loads((args.case/'selected_native_state_receipt.json').read_text())['model_calls']
    with np.load(args.bad_output, allow_pickle=False) as stored: bad = stored['output']
    assert pixel_sha256(bad) == '282211e505a8b7bbcb8cf91096e5d3e9bbc021698458c3a0e9875dc574ba1e0c'
    reference = ArtifactReference(source, target)
    artifact_reports = {name: reference.check(value) for name, value in
                        [('archived_bad_native', bad), ('original_source', source), ('lightroom_final', target)]}
    def known_artifact():
        assert not artifact_reports['archived_bad_native']['passed']
        assert artifact_reports['original_source']['passed'] and artifact_reports['lightroom_final']['passed']
        regions = {'yellow_throat': (275, 520, 850, 820), 'head_beak_outline': (620, 300, 1200, 550)}
        regional = {}
        for name, (x0, y0, x1, y1) in regions.items():
            sl = np.s_[y0:y1, x0:x1]
            regional[name] = ArtifactReference(source[sl], target[sl]).check(bad[sl])
            assert not regional[name]['passed'], name
        return {'whole_image': artifact_reports, 'regions': regional,
                'thresholds_tuned_on_case': False, 'independent_corpus_validation': False}
    check('case011_native_breakup_and_dark_target_controls', known_artifact)

    F = jpath_fast.Fast(args.cfg, args.models)
    renderer = GuardedNativeRenderer(F)
    session = ToolsSession.diagnostic(renderer, source, source_id='case011-development-only', reference_target=target)
    def reject_program():
        before = session.snapshot()
        reasons = {'renderer': refused(lambda: renderer.normalize(old_calls), CurveRejected),
                   'schema': refused(lambda: validate_payload(session.contract, payload(old_calls)), CurveRejected)}
        with patch.object(session._context, 'render', side_effect=AssertionError('invalid curve reached renderer')):
            reasons['sft'] = refused(lambda: session.sft(payload(old_calls)), CurveRejected)
            reasons['rl'] = refused(lambda: session.step(payload(old_calls)), CurveRejected)
        assert session.snapshot() == before
        return {'rejections': reasons, 'state_and_horizon_unchanged': True, 'rejected_before_render': True}
    check('case011_schema_sft_rl_reject_before_render', reject_program)

    y, x = np.mgrid[:128, :128]
    neutral = np.repeat((.2+.55*x/127)[..., None], 3, axis=-1).astype(np.float32)
    def nonchromatic_control():
        noise = np.random.default_rng(0).normal(0, .025, (128, 128, 1)).astype(np.float32)
        grain = np.clip(neutral+noise, 0, 1)
        report = ArtifactReference(neutral, neutral).check(grain)
        assert report['passed']
        return report
    check('luminance_grain_is_not_generic_smoothing_penalty', nonchromatic_control)

    small = ToolsSession.diagnostic(renderer, neutral, reference_target=neutral)
    checker = np.where(((x+y) % 2)[..., None] == 0,
                       np.array([1., 0., 1.]), np.array([0., 1., 0.])).astype(np.float32)
    def atomic_veto():
        before = small.snapshot(); arguments = payload([{'op': 'exposure', 'params': {'Exposure2012': .1}}])
        with patch.object(small._context, 'render', return_value=(checker, {})):
            refused(lambda: small.sft(arguments), ArtifactRejected)
            refused(lambda: small.step(arguments), ArtifactRejected)
        assert small.snapshot() == before
        sft, _ = small.sft(arguments); rl, receipt = small.step(arguments)
        assert np.array_equal(sft, rl) and receipt['runtime']['artifact_guard']['passed']
        return {'fault_injection_only': True, 'state_and_horizon_unchanged_on_rejection': True,
                'next_valid_edit_sft_rl_identical': True}
    check('artifact_veto_atomic_transaction_and_sft', atomic_veto)

    def advantage_veto():
        bad_report = artifact_reports['archived_bad_native']; good_report = artifact_reports['lightroom_final']
        actual_hashes = [bad_report['output_sha256'], good_report['output_sha256'], bad_report['output_sha256']]
        values = constrain_advantages([2., 1., -3.], [bad_report, good_report, bad_report], output_sha256=actual_hashes)
        assert values.tolist() == [0., 1., -3.]
        refused(lambda: constrain_advantages([1.], [None], output_sha256=[bad_report['output_sha256']]))
        refused(lambda: constrain_advantages([1.], [good_report], output_sha256=[bad_report['output_sha256']]))
        stale = copy.deepcopy(good_report); stale['native_assessed'] = False
        stale.pop('sha256'); stale['sha256'] = digest(stale)
        refused(lambda: constrain_advantages([1.], [stale], output_sha256=[stale['output_sha256']]))
        return {'after_group_normalization': values.tolist(), 'missing_wrong_output_and_preview_refused': True}
    check('positive_advantage_veto_bound_to_actual_native_output', advantage_veto)

    def admission_and_terminal():
        with tempfile.TemporaryDirectory(prefix='guarded-synthetic-') as folder:
            root = Path(folder); selection, pair, stage, seal = fixture_source(root/'source', cohort='train')
            exclusions = adapter.checked(args.study_exclusions, adapter.STUDY_EXCLUSION_SHA256)
            registry = {'schema': 'training-source-registry/1', 'source_selection_sha256': adapter.sources.sha_file(selection),
                'source_receipts_sha256': seal['index_sha256'], 'evaluation_family_ids': [], 'renderer_fit_ids': [],
                'development_ids': exclusions['excluded_ids'], 'excluded_before_image_sha256': exclusions['before_image_sha256'],
                'study_exclusion_supplement': {'path': str(args.study_exclusions), 'sha256': adapter.STUDY_EXCLUSION_SHA256}}
            ss = adapter.SourceSet(selection, adapter.sources.sha_file(selection), scope_seal=seal, training_registry=registry)
            r = training_executor.policy_renderer('v8', F, registry); contract = export_contract(r)
            out = root/'candidate'; program = [smooth, {'op': 'exposure', 'params': {'Exposure2012': .05}}]
            built = training_executor.build_policy_candidate(ss, pair, r, payload(program), out,
                        contract=contract, fit_record=fitted())
            record = built['candidate']; quality = record['quality_guard']
            assert quality['passed'] and quality['native_assessed']
            release = synthetic_release(root, record, registry)
            release.update(shared_executor_binding_sha256=built['binding']['binding_sha256'],
                           tool_contract_sha256=built['binding']['tool_contract_sha256'])
            adapter.admit(ss, pair, r, out, release=release, training_registry=registry)
            execution = training_executor.load_policy_session(ss, pair, r, out, contract=contract,
                            release=release, training_registry=registry)
            example = execution.training_example(); before = execution.snapshot()
            assert before['calls'] == []
            a, _ = execution.sft(example['tool_call']['arguments'])
            b, _ = execution.step(example['tool_call']['arguments'])
            assert np.array_equal(a, b)
            verified = VerifiedNativeTarget.from_source_set(ss, pair)
            before = execution.snapshot(); terminal = assess_current(execution, verified)
            assert execution.snapshot() == before and terminal['artifact_guard']['native_assessed']
            assert training_executor.guarded_learning_advantages([1.], [terminal]).tolist() == [1.]
            # A rejected last action leaves pixels/state intact, but the learner
            # must not award that failed action credit from those retained pixels.
            before = execution.snapshot()
            refused(lambda: execution.step(payload([curve([[0, 0], [128, 200], [192, 100], [255, 255]])])), CurveRejected)
            assert execution.snapshot() == before
            retained = assess_current(execution, verified)
            assert not retained['positive_learning_eligible']
            assert training_executor.guarded_learning_advantages([2.], [retained]).tolist() == [0.]
            execution.step(example['tool_call']['arguments'])
            failed = copy.deepcopy(terminal); failed['artifact_guard'] = artifact_reports['archived_bad_native']
            refused(lambda: training_executor.guarded_learning_advantages([1.], [failed]))
            # A fault at the native quality boundary cannot be overridden by a
            # caller's otherwise-passed release declaration.
            blocked = copy.deepcopy(record); blocked['quality_guard']['passed'] = False
            refused(lambda: adapter._release({'candidate': blocked}, ss, release, registry))
            legacy = NativePolicyRenderer(F, source_admission_registry_sha256=digest(registry))
            refused(lambda: adapter.admit(ss, pair, legacy, out, release=release, training_registry=registry))
            # Terminal native failure must remain unassessed, not inherit the
            # last valid image's positive credit; no additional transaction.
            before = execution.snapshot()
            with patch.object(execution._session, '_quality', side_effect=ArtifactRejected(artifact_reports['archived_bad_native'])):
                refused(lambda: assess_current(execution, verified), AssessmentPending)
            assert execution.snapshot() == before
            return {'synthetic_fixture_only': True, 'native_quality': quality,
                    'shared_executor_build_load_sft_rl_terminal': True, 'terminal_output_sha256': terminal['native']['output_sha256_float32'],
                    'native_failure_retains_state_and_pending_assessment': True,
                    'rejected_action_cannot_credit_previous_valid_native_image': True,
                    'artifact_failure_and_unguarded_backend_cannot_be_released': True,
                    'study_exclusions_preserved_sha256': adapter.STUDY_EXCLUSION_SHA256}
    check('shared_training_admission_and_terminal_native_integration', admission_and_terminal)
    results.update(passed=True, seconds=time.perf_counter()-start, safety_identity=identity(),
                   guarded_executor_identity=renderer.identity)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', type=Path, required=True); parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--case', type=Path, required=True); parser.add_argument('--bad-output', type=Path, required=True)
    parser.add_argument('--study-exclusions', type=Path, required=True); parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(); result = run(args)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'passed': result['passed'], 'checks': len(result['checks']), 'seconds': result['seconds']}), flush=True)


if __name__ == '__main__': main()
