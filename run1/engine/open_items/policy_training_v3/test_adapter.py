"""Real PolicyRenderer pixels; synthetic native staging is explicitly test-only."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import unittest
import tempfile
from unittest.mock import patch

import jpath_fast
import training_renderer
from action_units_v2 import digest
from policy_renderer_v3 import PolicyRenderer
from training_scope import POLICY
from . import adapter as a


def obj(path):
    return {'sha256': a.sources.sha_file(path), 'bytes': Path(path).stat().st_size}


def fixture_source(root, cohort='engineering', heal_other_role=False, original_actions=None, translated_xmp=None):
    root.mkdir(); stage = root/'stage'; stage.mkdir(); (stage/'native_xml').mkdir()
    yy, xx = np.mgrid[:542, :722].astype(np.float32)
    image = np.stack([.12+.65*xx/722, .18+.52*yy/542,
                      .22+.3*xx/722+.03*np.sin(xx/5)*np.sin(yy/7)], -1)
    Image.fromarray(np.uint8(image*255)).save(stage/'before.jpg', quality=94)
    Image.fromarray(np.uint8(np.clip(image*1.04+.01, 0, 1)*255)).save(stage/'final.jpg', quality=94)
    resources = []
    for i, role in enumerate(['preview_before_settings', 'preview_after_settings', 'native_xmp']):
        xml = ('<x xmlns:c="http://ns.adobe.com/camera-raw-settings/1.0/" '
               'c:Exposure2012="'+str(i)+'"'+(' c:RemoveAreas="1"' if i == 2 and heal_other_role else '')+'/>').encode()
        temp = stage/f'role{i}.xmp'; temp.write_bytes(xml); resource = obj(temp)
        temp.rename(stage/'native_xml'/f"{resource['sha256']}.xmp")
        resources.append({'role': role, 'component_job_id': 'test-only-component:'+str(i), 'object': resource})
    for role, filename in [(0, 'before_xmp.xmp'), (1, 'after_xmp.xmp')]:
        (stage/filename).write_bytes((stage/'native_xml'/f"{resources[role]['object']['sha256']}.xmp").read_bytes())
    (stage/'translated.xmp').write_bytes(translated_xmp if translated_xmp is not None else b'<native-provenance Dehaze="80"/>')
    inventory = {'native_xml_resources': resources}
    source_binding = {'native_settings_inventory': inventory}
    a.write(stage/'source_binding.json', source_binding)
    pair = 'synthetic-policy-adapter-test:creator:v1'
    row = {'pair_id': pair, 'family_id': 'synthetic-policy-adapter-test', 'asset_id': 'synthetic-test-asset',
           'source_domain': 'rendered_proxy', 'split': 'train',
           'flags': {'renderer_fit_family': False, 'framing_matches': True, 'needs_homography': False,
                     'has_masks': True, 'has_local_edits': True},
           'r2': {k: obj(stage/v) for k, v in [('before_jpg', 'before.jpg'), ('final_jpg', 'final.jpg'),
                                               ('before_xmp', 'before_xmp.xmp'), ('after_xmp', 'after_xmp.xmp')]},
           'label': {'lr_jpeg_xmp_sha256': a.sources.sha_file(stage/'translated.xmp'),
                     'action': [{'op': 'dehaze', 'params': {'Dehaze': 80}},
                                {'op': 'local', 'params': {'native_provenance_only': True}}]},
           'source_build': {'scope_policy': POLICY, 'native_scope_revision': 'all-retained-native-xmp/20261022',
                            'native_settings_inventory_sha256': digest(inventory),
                            'all_native_xml_sha256_verified': sorted(r['object']['sha256'] for r in resources)}}
    if original_actions is not None:
        row['label']['action'] = copy.deepcopy(original_actions)
        row['flags'].update(has_masks=False, has_local_edits=False)
        if any(call['op'] == 'local' for call in original_actions):
            row['flags'].update(has_masks=True, has_local_edits=True)
    a.write(stage/'native_candidate_row.json', row)
    files = {str(p.relative_to(stage)): obj(p) for p in sorted(stage.rglob('*')) if p.is_file()}
    a.write(stage/'staging_receipt.json', {'files': files})
    assigned = {'pair_id': pair, 'family_id': row['family_id'], 'grp': row['family_id'],
                'asset_id': row['asset_id'], 'path': str(stage), 'status': 'native_source_verified',
                'source_projection_sha256': digest(row), 'metadata_files': files,
                'native_settings_inventory_sha256': digest(inventory), 'scope_policy': POLICY,
                'native_scope_revision': 'all-retained-native-xmp/20261022',
                'expected_images': {k: row['r2'][k] for k in ['before_jpg', 'final_jpg']},
                'native_translation_status': 'candidate_label_built', 'translation_pending': None,
                'stratum': 'local', 'geometry_and_capability_flags': row['flags']}
    a.write(stage/'metadata_receipt.json', assigned)
    assigned['metadata_receipt_sha256'] = a.sources.sha_file(stage/'metadata_receipt.json')
    selection = {'cohort': cohort, 'confirmation_pixels_locked': True,
                 'frame_counts_sha256': digest({'test-only': 1}), 'rows': [assigned]}
    if cohort == 'train': selection['schema'] = 'policy-training-source-selection/3'
    a.write(root/'selection.json', selection)
    supplement = {'pair_id': pair, 'native_settings_inventory_sha256': digest(inventory),
                  'selection_metadata_receipt_sha256': assigned['metadata_receipt_sha256'], 'resources': resources}
    a.write(root/'supplement.json', supplement)
    audit = {'rows': [{'pair_id': pair, 'status': 'source_bytes_inventory_scope_verified',
                       'supplement': {'path': str(root/'supplement.json'), **obj(root/'supplement.json')}}]}
    a.write(root/'audit.json', audit)
    a.write(root/'index.json', {'source_audit_sha256': a.sources.sha_file(root/'audit.json')})
    seal = {'index_path': str(root/'index.json'), 'index_sha256': a.sources.sha_file(root/'index.json'),
            'audit_path': str(root/'audit.json')}
    return root/'selection.json', pair, stage, seal


def fitted():
    return {'status': 'fitted', 'protocol': {'name': 'test-only known finite public program'},
            'label_semantics': 'independent_public_policy_fit', 'conversion_status': 'complete'}


def calls():
    return [{'op': 'mask', 'params': {'name': 'right', 'spec': {'kind': 'polygon',
             'points': [[.5, 0], [1, 0], [1, 1], [.5, 1]], 'opacity': .4}}},
            {'op': 'exposure', 'params': {'Exposure2012': .15}},
            {'op': 'exposure', 'params': {'Exposure2012': -.3, 'target': 'right'}},
            {'op': 'dehaze', 'params': {'amount': .2, 'color': .5, 'target': 'right'}},
            {'op': 'clarity', 'params': {'amount': .3, 'target': 'right'}}]


def renderer(source_set, backend='v3'):
    cfg = Path(os.environ.get('POLICY_TEST_CFG', '/path/to/jpath_20261019/cfg_final.json'))
    models = Path(os.environ.get('POLICY_TEST_MODELS', '/path/to/jpath_20261019/fast/models_s3g'))
    if not cfg.exists() or not models.exists(): raise unittest.SkipTest('measured renderer bundle absent')
    training_renderer._ACTIVE_BUNDLE_SHA = None
    factory = PolicyRenderer
    if backend == 'details-v4':
        from policy_detail_v4.runtime import DetailPolicyRenderer
        factory = DetailPolicyRenderer
    elif backend == 'v8':
        from policy_guarded_v8 import GuardedNativeRenderer
        factory = GuardedNativeRenderer
    return factory(jpath_fast.Fast(cfg, models), look_catalog={},
                   source_admission_registry_sha256=digest(source_set.registry))


def make_candidate(root):
    selection, pair, stage, seal = fixture_source(root/'source')
    sourceset = a.SourceSet(selection, a.sources.sha_file(selection), scope_seal=seal)
    executor = renderer(sourceset); out = root/'candidate'
    program = calls(); episode = [{'role': 'ordinary', 'calls': program[:2]},
                                  {'role': 'reflection', 'calls': program[2:]}]
    record = a.build_candidate(sourceset, pair, executor, program, out,
                               fit_record=fitted(), episode=episode)
    return sourceset, pair, stage, executor, out, record


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.storage = tempfile.TemporaryDirectory(prefix='policy-v3-adapter-')
        cls.root = Path(cls.storage.name)
        cls.candidate = make_candidate(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.storage.cleanup()

    def setUp(self):
        self.tmp_path = self.root/self._testMethodName
        self.tmp_path.mkdir()

    def patch_decode(self, message):
        handle = patch.object(a, 'decode_srgb', side_effect=AssertionError(message))
        handle.start()
        self.addCleanup(handle.stop)

    def test_actual_public_sft_rl_and_native_exact_replay(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, pair, stage, executor, out, record = candidate
        loaded = a.load_candidate(source, pair, executor, out)
        assert loaded['model_target'] == executor.normalize(calls())
        state = loaded['context'].state(); canonical, _ = state.step(loaded['model_target'])
        native, _ = state.step(loaded['model_target'], export=True)
        assert np.array_equal(canonical, loaded['output']) and np.array_equal(native, loaded['native_output'])
        assert record['metrics']['sft_rl_max_error'] == record['metrics']['native_sft_rl_max_error'] == 0
        assert len(record['source']['all_native_xml_sha256']) == 3


    def test_source_corruption_is_refused_before_decode(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, pair, stage, executor, out, _ = candidate
        original = (stage/'before.jpg').read_bytes()
        (stage/'before.jpg').write_bytes(original+b'corruption')
        self.patch_decode('decoded corrupt source')
        try:
            with self.assertRaisesRegex(ValueError, 'bytes differ'): a.load_candidate(source, pair, executor, out)
        finally: (stage/'before.jpg').write_bytes(original)


    def test_nonpreview_native_role_corruption_and_whole_heal_scope(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, pair, stage, executor, out, _ = candidate
        row = a.read(stage/'source_binding.json')['native_settings_inventory']['native_xml_resources'][2]
        path = stage/'native_xml'/f"{row['object']['sha256']}.xmp"; original = path.read_bytes()
        path.write_bytes(b'<corrupted-other-role/>')
        self.patch_decode('decoded invalid native scope')
        try:
            with self.assertRaises(ValueError): a.load_candidate(source, pair, executor, out)
        finally: path.write_bytes(original)
        selection, pair, _, seal = fixture_source(tmp_path/'heal', heal_other_role=True)
        ss = a.SourceSet(selection, a.sources.sha_file(selection), scope_seal=seal)
        with self.assertRaisesRegex(ValueError, 'excluded'): ss.verify(pair)


    def test_pending_units_hidden_local_and_hidden_raster_refused(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, pair, _, executor, _, _ = candidate
        for program in [[{'op': 'dehaze', 'params': {'Dehaze': 50}}],
                        [{'op': 'local', 'params': {'native': '<xml/>'}}],
                        [{'op': 'mask', 'params': {'name': 'm', 'spec': {'kind': 'raster', 'array': [[1]]}}}]]:
            with self.assertRaises(ValueError): executor.normalize(program)
        with self.assertRaisesRegex(ValueError, 'pending'):
            a.build_candidate(source, pair, executor, calls(), tmp_path/'pending', fit_record={'status': 'pending_conversion'})
        out = tmp_path/'pending-sidecar'; out.mkdir(); a.write(out/'candidate.json', a.pending('native local conversion pending'))
        with self.assertRaisesRegex(ValueError, 'pending'): a.load_candidate(source, pair, executor, out)


    def test_identity_and_artifact_tamper_refused_before_decode(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, pair, _, executor, out, _ = candidate
        self.patch_decode('decoded stale candidate')
        old = copy.deepcopy(executor.identity); executor.identity['mask_policy_sha256'] = '0'*64
        try:
            with self.assertRaisesRegex(ValueError, 'identity changed'): a.load_candidate(source, pair, executor, out)
        finally: executor.identity = old
        path = out/'fit.json'; original = path.read_bytes(); path.write_bytes(original+b' ')
        try:
            with self.assertRaisesRegex(ValueError, 'artifact bytes differ'): a.load_candidate(source, pair, executor, out)
        finally: path.write_bytes(original)


    def test_program_rehash_cannot_replace_actual_replay(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, pair, _, executor, out, record = candidate
        path = out/'candidate.json'; original = path.read_bytes(); altered = copy.deepcopy(record)
        altered['calls'][-1]['params']['amount'] = .8
        altered['program_sha256'] = digest(altered['calls']); altered['episode'][-1]['calls'][-1]['params']['amount'] = .8
        altered['episode_sha256'] = digest(altered['episode'])
        altered.pop('candidate_sha256'); altered['candidate_sha256'] = digest(altered); a.write(path, altered)
        try:
            with self.assertRaisesRegex(ValueError, 'different source/program/executor'): a.load_candidate(source, pair, executor, out)
        finally: path.write_bytes(original)

    def test_rehashed_program_and_fit_still_require_actual_replay(self):
        source, pair, _, executor, out, record = self.candidate
        path = out/'candidate.json'; original = path.read_bytes()
        fit_path = out/'fit.json'; original_fit = fit_path.read_bytes()
        altered = copy.deepcopy(record); altered['calls'][-1]['params']['amount'] = .8
        altered['program_sha256'] = digest(altered['calls'])
        altered['episode'][-1]['calls'][-1]['params']['amount'] = .8
        altered['episode_sha256'] = digest(altered['episode'])
        fit = a.read(fit_path); fit['verified_replay_binding']['program_sha256'] = altered['program_sha256']
        a.write(fit_path, fit); altered['artifacts']['fit.json']['sha256'] = a.sources.sha_file(fit_path)
        altered.pop('candidate_sha256'); altered['candidate_sha256'] = digest(altered); a.write(path, altered)
        try:
            with self.assertRaisesRegex(ValueError, 'receipts differ'): a.load_candidate(source, pair, executor, out)
        finally:
            path.write_bytes(original); fit_path.write_bytes(original_fit)


    def test_bounded_actual_episode(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        _, _, _, executor, _, _ = candidate
        too_long = [{'role': 'ordinary', 'calls': []}]*5
        with self.assertRaisesRegex(ValueError, 'four ordinary'): a._episode(executor, calls(), too_long)
        with self.assertRaisesRegex(ValueError, 'prior ordinary'):
            a._episode(executor, calls(), [{'role': 'reflection', 'calls': []}, {'role': 'ordinary', 'calls': []}])

    def test_only_measured_legacy_log_timings_are_nondeterministic(self):
        receipt = {'stages': ['exposure'], 'warnings': [],
                   'log': [{'lut': ['exposure'], 'build_s': .1, 'apply_s': .2, 'stage_s': {'exposure': .1}}],
                   'projection': {'seconds': 123, 'max_codes': .2}}
        changed = copy.deepcopy(receipt); changed['log'][0]['build_s'] = .9
        changed['log'][0]['stage_s']['exposure'] = .8
        assert a.semantic_receipt(receipt) == a.semantic_receipt(changed)
        changed['projection']['seconds'] = 124
        assert a.semantic_receipt(receipt) != a.semantic_receipt(changed)
        changed = copy.deepcopy(receipt); changed['log'][0]['lut'] = ['contrast']
        assert a.semantic_receipt(receipt) != a.semantic_receipt(changed)


    def test_engineering_cannot_be_admitted_even_with_claimed_release(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, pair, _, executor, out, record = candidate
        self.patch_decode('decoded training-excluded study')
        with self.assertRaisesRegex(ValueError, 'permanently training-excluded'):
            a.admit(source, pair, executor, out, release={'schema': a.RELEASE_SCHEMA}, training_registry={})


    def test_confirmation_is_locked_before_decode(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        source, _, _, _, _, _ = candidate
        selection = copy.deepcopy(source.selection); selection['cohort'] = 'confirmation'
        a.write(tmp_path/'locked.json', selection)
        with self.assertRaisesRegex(ValueError, 'not authorized'):
            a.SourceSet(tmp_path/'locked.json', a.sources.sha_file(tmp_path/'locked.json'), scope_seal=source.scope_seal)

    def test_only_explicit_runtime_classes_are_allowed(self):
        source, _, _, executor, _, _ = self.candidate
        class MetadataNamedSubclass(PolicyRenderer):
            pass
        forged = object.__new__(MetadataNamedSubclass)
        forged.identity = copy.deepcopy(executor.identity)
        with self.assertRaisesRegex(ValueError, 'whitelisted'):
            a.runtime_factory(forged)
        old = executor.identity['policy_contract']; executor.identity['policy_contract'] = 'arbitrary-metadata-factory'
        try:
            with self.assertRaisesRegex(ValueError, 'contract/version'):
                a.runtime_factory(executor)
        finally: executor.identity['policy_contract'] = old

    def test_actual_v4_detail_candidate_has_same_sft_rl_native_boundary(self):
        source, pair, _, _, _, _ = self.candidate
        executor = renderer(source, backend='details-v4')
        program = calls() + [
            {'op': 'blur', 'params': {'radius': 2, 'shape': 'gaussian', 'target': 'right'}},
            {'op': 'nr_luminance', 'params': {'LuminanceSmoothing': 50, 'target': 'right'}},
            {'op': 'nr_colour', 'params': {'ColorNoiseReduction': 40, 'target': 'right'}},
            {'op': 'sharpen', 'params': {'Sharpness': 60, 'target': 'right'}},
            {'op': 'grain', 'params': {'GrainAmount': 20, 'GrainSeed': 7, 'target': 'right'}}]
        out = self.tmp_path/'v4-candidate'
        record = a.build_candidate(source, pair, executor, program, out, fit_record=fitted())
        loaded = a.load_candidate(source, pair, executor, out)
        assert record['contract'] == executor.identity['policy_contract'] == 'policy-actions/20261023-v4-details'
        assert {c['op'] for c in loaded['model_target']} >= {'blur', 'nr_luminance', 'nr_colour', 'sharpen', 'grain'}
        state = loaded['context'].state(); output, _ = state.step(loaded['model_target'])
        native, _ = state.step(loaded['model_target'], export=True)
        assert np.array_equal(output, loaded['output']) and np.array_equal(native, loaded['native_output'])


    def test_future_release_gates_are_separate_and_shared_executor(self):
        candidate = self.candidate
        tmp_path = self.tmp_path
        # Synthetic train-selection fixture, never a real released corpus row.
        exclusion_path = Path(os.environ.get('POLICY_STUDY_EXCLUSIONS',
            '/path/to/lrxm/jpath/target_fit_sources_20261023/training_exclusion_identity.json'))
        if not exclusion_path.exists(): raise unittest.SkipTest('sealed real exclusion supplement absent')
        exclusions = a.checked(exclusion_path, a.STUDY_EXCLUSION_SHA256)
        selection, pair, _, seal = fixture_source(tmp_path/'future-train', cohort='train',
            original_actions=[{'op': 'exposure', 'params': {'Exposure2012': .05}}])
        registry = {'schema': 'training-source-registry/1', 'source_selection_sha256': a.sources.sha_file(selection),
                    'source_receipts_sha256': seal['index_sha256'], 'evaluation_family_ids': [], 'renderer_fit_ids': [],
                    'development_ids': exclusions['excluded_ids'], 'excluded_before_image_sha256': exclusions['before_image_sha256'],
                    'study_exclusion_supplement': {'path': str(exclusion_path), 'sha256': a.STUDY_EXCLUSION_SHA256}}
        ss = a.SourceSet(selection, a.sources.sha_file(selection), scope_seal=seal, training_registry=registry)
        executor = renderer(ss, backend='v8'); out = tmp_path/'future-candidate'
        record = a.build_original_candidate(ss, pair, executor, out)
        release = {'schema': a.RELEASE_SCHEMA, 'candidate_sha256': record['candidate_sha256'],
                   'program_sha256': record['program_sha256'], 'executor_identity_sha256': record['executor_identity_sha256'],
                   'source_binding_sha256': digest(record['source']), 'source_registry_sha256': digest(registry),
                   'purposes': ['sft', 'rl'], 'declared_by': 'SYNTHETIC TEST FIXTURE ONLY', 'gates': {}}
        for gate in ['source_qualification', 'corpus_split_dedup', 'prompt_semantics', 'outcome_quality']:
            path = tmp_path/(gate+'.json'); a.write(path, {'fixture': True, 'candidate_sha256': record['candidate_sha256']})
            release['gates'][gate] = {'status': 'passed', 'criterion': 'synthetic fixture exercises explicit caller declaration only',
                                       'evidence': {'path': str(path), 'sha256': a.sources.sha_file(path)}}
            if gate in ['source_qualification', 'corpus_split_dedup']:
                authority_path = tmp_path/(gate+'-current-authority.json')
                a.write(authority_path, {'fixture': 'synthetic current completeness declaration; not real corpus authority'})
                release['gates'][gate]['current_completeness_authority'] = {
                    'status': 'complete_for_declared_training_population', 'population': 'synthetic unit fixture only',
                    'evidence_path': str(authority_path), 'evidence_sha256': a.sources.sha_file(authority_path)}
        for gate in release['gates']:
            pending_release = copy.deepcopy(release); pending_release['gates'][gate]['status'] = 'pending'
            # Gate independence is checked without repeating expensive image
            # replay for each declaration; actual entry points are tested below.
            with self.assertRaisesRegex(ValueError, gate):
                a._release({'candidate': record}, ss, pending_release, registry)
        for gate in ['source_qualification', 'corpus_split_dedup']:
            snapshot_release = copy.deepcopy(release)
            snapshot_release['gates'][gate]['current_completeness_authority']['evidence_sha256'] = record['source']['scope_seal_index_sha256']
            with self.assertRaisesRegex(ValueError, 'not current corpus completeness'):
                a._release({'candidate': record}, ss, snapshot_release, registry)
        admitted = a.admit(ss, pair, executor, out, release=release, training_registry=registry)
        assert admitted['status'] == 'caller_released'
        loaded = a.load(ss, pair, executor, out, release=release, training_registry=registry)
        output, _ = a.execute(ss, pair, executor, out, release=release, training_registry=registry)
        assert np.array_equal(output, loaded['output'])
        state = loaded['context'].state(); rl, _ = state.step(loaded['model_target'])
        assert np.array_equal(output, rl)
        registry['development_ids'] = []
        with self.assertRaises(ValueError): a._source_admission(record['source'], ss, registry)

if __name__ == "__main__":
    unittest.main(verbosity=2)
