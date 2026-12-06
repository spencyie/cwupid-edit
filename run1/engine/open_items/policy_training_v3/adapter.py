"""Byte-bound v3 public-policy replay and explicit SFT/RL release boundary.

SFT serializes original source edits without optimization. Fitted public
programs remain diagnostic witnesses and cannot be released as SFT targets.
Study sources never become trainable. No teacher or training job is launched.
"""
import copy
import json
from pathlib import Path

import numpy as np

from action_units_v2 import canonical, digest
from algorithmic_tools_20261022.resolution_v2.context import resize, pixel_sha256
from joint_target_fit_20261023 import sources
from policy_renderer_v3 import PolicyRenderer, CONTRACT, VERSION as POLICY_VERSION
from training_renderer_io import decode_srgb
from training_scope import POLICY

VERSION = 'policy-training-adapter/20261025-v9-original-colour'
SCHEMA = 'fitted-public-policy-candidate/3'
ORIGINAL_SCHEMA = 'original-human-edit-policy-candidate/1'
RELEASE_SCHEMA = 'public-policy-training-release/3'
INPUT_SEMANTICS = 'original decoded source canonical preview before all public controls, including warp'
STUDY_EXCLUSION_SHA256 = '8424bd44f4255336f1a521756ec8bc62f5eb8e93d0829fb6ab337554210f574b'
EPISODE = {'ordinary_transactions': 4, 'reflection_transactions': 1,
           'semantics': 'bounded absolute updates from one original; offline fit evaluations are not policy steps'}


class AdmissionError(ValueError):
    pass


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    Path(path).write_bytes(canonical(value) + b'\n')


def safe(root, name):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise AdmissionError('artifact needs a relative path')
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise AdmissionError('artifact escapes its bound directory')
    return path


def checked(path, sha):
    if sources.sha_file(path) != sha:
        raise AdmissionError('bound artifact bytes differ: ' + str(path))
    return read(path)


def adapter_identity():
    files = [Path(__file__), Path(__file__).with_name('__init__.py'), Path(__file__).with_name('__main__.py'),
             Path(sources.__file__), Path(__file__).with_name('original_edits.py'),
             Path(__file__).with_name('original_local.py'), Path(__file__).with_name('original_settings.py')]
    return {'version': VERSION, 'files': {p.name: sources.sha_file(p) for p in files},
            'episode_limits': copy.deepcopy(EPISODE), 'decode': 'training_renderer_io.decode_srgb',
            'runtime_factory': ['policy_renderer_v3.PolicyRenderer', 'policy_detail_v4.runtime.DetailPolicyRenderer',
                                'policy_geometry_v5.runtime.GeometryPolicyRenderer', 'policy_native_v6.runtime.NativePolicyRenderer', 'policy_native_v7.runtime.DirectNativeRenderer', 'policy_guarded_v8.runtime.GuardedNativeRenderer', 'policy_colour_v9.runtime.ColourNativeRenderer'],
            'native_v7': 'explicit pointwise native backend; existing public controls and canonical preview, direct native pixels; mixed programs retain v6 fallback; no training release implied',
            'native_v6': 'explicit optional backend; canonical unchanged, native distinct; new identity sidecars must rebuild/replay; projection tails unqualified',
            'training_release': 'caller-declared, distinct source/corpus/prompt/outcome gates; no metric threshold inferred'}


class SourceSet:
    """Pinned actual source-agent staging selection, verified before decoding.

    The current real engineering selection uses sources.registry unchanged.
    A future train selection must explicitly declare schema
    policy-training-source-selection/3 and supply the actual current source
    admission registry. This is an interface, not an existing corpus release.
    Confirmation selections remain locked at this entry point.
    """
    def __init__(self, selection_path, selection_sha256, *, scope_seal, training_registry=None):
        self.path = Path(selection_path)
        self.sha256 = selection_sha256
        self.scope_seal = copy.deepcopy(scope_seal)
        selection = checked(self.path, selection_sha256)
        self.cohort = selection.get('cohort')
        if self.cohort == 'engineering':
            self.selection, self.registry = sources.registry(self.path, selection_sha256)
        elif self.cohort == 'train' and selection.get('schema') == 'policy-training-source-selection/3':
            if not isinstance(training_registry, dict) or training_registry.get('schema') != 'training-source-registry/1':
                raise AdmissionError('future train selection requires the actual source admission registry')
            self.selection = selection
            self.registry = copy.deepcopy(training_registry)
            if (self.registry.get('source_selection_sha256') != selection_sha256
                    or self.registry.get('source_receipts_sha256') != scope_seal['index_sha256']):
                raise AdmissionError('future train registry must bind the actual selection and complete-source seal')
        else:
            raise AdmissionError('confirmation/unknown selection is not authorized for image decoding')
        rows = self.selection.get('rows')
        if not isinstance(rows, list) or not rows or len({r['pair_id'] for r in rows}) != len(rows):
            raise AdmissionError('source selection needs unique concrete pair rows')
        self.rows = {r['pair_id']: copy.deepcopy(r) for r in rows}

    def verify(self, pair_id):
        # Reopen selection each time so stale SourceSet objects cannot authorize
        # changed manifests. The real verifier hashes *all* staged files/XML.
        selection = checked(self.path, self.sha256)
        assigned = copy.deepcopy(next(r for r in selection['rows'] if r['pair_id'] == pair_id))
        row, binding, staging = sources.verify(assigned)
        if assigned.get('scope_policy') != POLICY or assigned.get('native_scope_revision') != 'all-retained-native-xmp/20261022':
            raise AdmissionError('complete retained native scope is missing')
        if row['source_build'].get('native_scope_revision') != assigned['native_scope_revision']:
            raise AdmissionError('scope revision differs')
        if row['source_build']['native_settings_inventory_sha256'] != assigned['native_settings_inventory_sha256']:
            raise AdmissionError('native all-role inventory differs')
        seal = self.scope_seal
        index = checked(seal['index_path'], seal['index_sha256'])
        audit = checked(seal['audit_path'], index['source_audit_sha256'])
        matches = [r for r in audit['rows'] if r['pair_id'] == pair_id]
        if len(matches) != 1 or matches[0].get('status') != 'source_bytes_inventory_scope_verified':
            raise AdmissionError('independent complete native source seal is missing')
        audit_row = matches[0]; resource = audit_row['supplement']
        supplement = checked(resource['path'], resource['sha256'])
        if Path(resource['path']).stat().st_size != resource['bytes']:
            raise AdmissionError('scope supplement length differs')
        if (supplement['pair_id'] != pair_id or supplement['native_settings_inventory_sha256'] != assigned['native_settings_inventory_sha256']
                or supplement['selection_metadata_receipt_sha256'] != assigned['metadata_receipt_sha256']):
            raise AdmissionError('scope supplement is bound to different native source bytes')
        inventory = binding['native_settings_inventory']['native_xml_resources']
        roles = lambda resources: sorted((r['role'], r['component_job_id'], r['object']['sha256'], r['object']['bytes']) for r in resources)
        if roles(supplement['resources']) != roles(inventory):
            raise AdmissionError('independent all-role native inventory differs')
        # The assigned translated resource is provenance, not a hidden recipe.
        if (row.get('label') or {}).get('lr_jpeg_xmp_sha256'):
            path = Path(assigned['path']) / 'translated.xmp'
            if sources.sha_file(path) != row['label']['lr_jpeg_xmp_sha256']:
                raise AdmissionError('native translated provenance differs')
        result = {'selection_sha256': self.sha256, 'registry_sha256': digest(self.registry),
                  'cohort': self.cohort, 'scope_policy': POLICY,
                  'assigned_row_sha256': digest(assigned), 'native_row_sha256': digest(row),
                  'source_binding_sha256': digest(binding), 'staging_receipt_sha256': digest(staging),
                  'pair_id': row['pair_id'], 'family_id': row['family_id'],
                  'asset_id': row.get('asset_id'), 'grp': assigned.get('grp'), 'split': row['split'],
                  'before_jpg_sha256': row['r2']['before_jpg']['sha256'],
                  'final_jpg_sha256': row['r2']['final_jpg']['sha256'],
                  'before_xmp_sha256': row['r2']['before_xmp']['sha256'],
                  'after_xmp_sha256': row['r2']['after_xmp']['sha256'],
                  'native_settings_inventory_sha256': assigned['native_settings_inventory_sha256'],
                  'completeness_scope': 'complete retained-role bytes within the pinned frozen source snapshot; not final500k/final-family completeness',
                  'scope_seal_index_sha256': seal['index_sha256'],
                  'scope_seal_audit_sha256': index['source_audit_sha256'],
                  'scope_seal_supplement_sha256': resource['sha256'],
                  'all_native_xml_sha256': sorted(row['source_build']['all_native_xml_sha256_verified'])}
        return row, Path(assigned['path']), result


def runtime_factory(renderer):
    """Explicit class whitelist; never import a class named by sidecar metadata."""
    if type(renderer) is PolicyRenderer:
        factory, contract, version = PolicyRenderer, CONTRACT, POLICY_VERSION
    else:
        try:
            from policy_detail_v4.runtime import DetailPolicyRenderer, CONTRACT as DETAIL_CONTRACT, VERSION as DETAIL_VERSION
        except ImportError as error:
            raise AdmissionError('actual whitelisted policy runtime required') from error
        if type(renderer) is DetailPolicyRenderer:
            factory, contract, version = DetailPolicyRenderer, DETAIL_CONTRACT, DETAIL_VERSION
        else:
            try:
                from policy_geometry_v5.runtime import GeometryPolicyRenderer, CONTRACT as GEOMETRY_CONTRACT, VERSION as GEOMETRY_VERSION
            except ImportError as error:
                raise AdmissionError('actual whitelisted policy runtime required') from error
            if type(renderer) is GeometryPolicyRenderer:
                factory, contract, version = GeometryPolicyRenderer, GEOMETRY_CONTRACT, GEOMETRY_VERSION
            else:
                try:
                    from policy_native_v6.runtime import NativePolicyRenderer, CONTRACT as NATIVE_CONTRACT, VERSION as NATIVE_VERSION
                    from policy_native_v6.exports import VERSION as NATIVE_EXPORT_VERSION
                except ImportError as error:
                    raise AdmissionError('actual whitelisted policy runtime required') from error
                if type(renderer) is NativePolicyRenderer:
                    factory, contract, version = NativePolicyRenderer, NATIVE_CONTRACT, NATIVE_VERSION
                else:
                    from policy_native_v7.runtime import DirectNativeRenderer, CONTRACT as DIRECT_CONTRACT, VERSION as DIRECT_VERSION
                    if type(renderer) is DirectNativeRenderer:
                        factory, contract, version = DirectNativeRenderer, DIRECT_CONTRACT, DIRECT_VERSION
                        native_pointwise = renderer.identity.get('native_pointwise_export', {})
                        if (native_pointwise.get('version') != DIRECT_VERSION
                                or not {'__init__.py', 'runtime.py'} <= set(native_pointwise.get('code_sha256', {}))):
                            raise AdmissionError('explicit optional direct-native identity/code hashes required')
                    else:
                        from policy_guarded_v8 import GuardedNativeRenderer, CONTRACT as SAFE_CONTRACT, VERSION as SAFE_VERSION
                        from policy_safety_v1 import identity as safety_identity
                        from policy_colour_v9 import ColourNativeRenderer, CONTRACT as COLOUR_CONTRACT, VERSION as COLOUR_VERSION
                        if type(renderer) not in (GuardedNativeRenderer, ColourNativeRenderer) or renderer.identity.get('training_safety') != safety_identity():
                            raise AdmissionError('actual whitelisted guarded policy runtime required')
                        factory, contract, version = GuardedNativeRenderer, SAFE_CONTRACT, SAFE_VERSION
                        if type(renderer) is ColourNativeRenderer:
                            factory, contract, version = ColourNativeRenderer, COLOUR_CONTRACT, COLOUR_VERSION
                if (renderer.identity.get('native_base_version') != NATIVE_EXPORT_VERSION
                        or not {'exports.py', 'runtime.py'} <= set(renderer.identity.get('native_base_code_sha256', {}))):
                    raise AdmissionError('explicit optional native-base identity/code hashes required')
            if (renderer.identity.get('geometry_ops') != ['warp']
                    or not {'operators.py', 'runtime.py'} <= set(renderer.identity.get('geometry_code_sha256', {}))):
                raise AdmissionError('explicit geometry identity/code hashes required')
    if renderer.identity.get('policy_contract') != contract or renderer.identity.get('executor_version') != version:
        raise AdmissionError('actual selected policy runtime contract/version differs')
    if type(renderer).__name__ == 'ColourNativeRenderer':
        from functools import partial
        return partial(factory, native_colour_model_dir=renderer.native_colour_model_dir)
    return factory


def _context(source_set, pair_id, renderer, *, include_native_target=False):
    factory = runtime_factory(renderer)
    if renderer.identity.get('source_admission_registry_sha256') != digest(source_set.registry):
        raise AdmissionError('source registry is not pinned in the actual executor identity')
    fresh = factory(renderer.F, look_catalog=renderer.look_catalog,
                    source_admission_registry_sha256=digest(source_set.registry),
                    reconstruction=renderer.reconstruction)
    if fresh.identity != renderer.identity:
        raise AdmissionError('current policy/code/numeric/runtime identity differs from loaded executor')
    row, root, binding = source_set.verify(pair_id)  # Before any image decode.
    # Decode the same byte objects whose hashes were checked, closing a path
    # replacement gap between manifest verification and decoder reopening.
    from hashlib import sha256
    source_bytes = (root/'before.jpg').read_bytes()
    target_bytes = (root/'final.jpg').read_bytes()
    if (sha256(source_bytes).hexdigest() != binding['before_jpg_sha256']
            or sha256(target_bytes).hexdigest() != binding['final_jpg_sha256']):
        raise AdmissionError('source/target bytes changed before decode')
    source = decode_srgb(source_bytes)
    target = decode_srgb(target_bytes)
    if source.shape != target.shape:
        raise AdmissionError('source/final geometry conversion pending')
    context = renderer.prepare(source, source_id=pair_id)
    result = (row, binding, context, resize(target, context.frame.canonical_rgb.shape[:2]))
    return (*result, target) if include_native_target else result


def _episode(renderer, calls, episode):
    episode = copy.deepcopy(episode if episode is not None else [{'role': 'ordinary', 'calls': calls}])
    counts = {'ordinary': 0, 'reflection': 0}
    if not isinstance(episode, list) or not episode:
        raise AdmissionError('explicit nonempty policy transaction sequence required')
    reflected = False
    for transaction in episode:
        if not isinstance(transaction, dict) or set(transaction) != {'role', 'calls'} or transaction['role'] not in counts:
            raise AdmissionError('invalid policy transaction')
        role = transaction['role']; counts[role] += 1
        if role == 'reflection' and counts['ordinary'] == 0:
            raise AdmissionError('reflection requires a prior ordinary transaction')
        if reflected and role == 'ordinary':
            raise AdmissionError('ordinary transaction cannot follow reflection')
        reflected |= role == 'reflection'
        # Standalone normalization is intentionally left to PolicyState: partial
        # updates may reference masks defined in an earlier real transaction.
        canonical(transaction['calls'])
    if counts['ordinary'] > 4 or counts['reflection'] > 1:
        raise AdmissionError('policy episode exceeds four ordinary plus one reflection')
    return episode


def _replay(context, calls, episode):
    calls = context.renderer.normalize(calls)
    output, receipt = context.render(calls)
    state = context.state(); transaction_receipts = []
    for transaction in episode:
        rl, r = state.step(transaction['calls']); transaction_receipts.append(r)
    if state.calls != calls or not np.array_equal(output, rl):
        raise AdmissionError('actual bounded episode does not reproduce final public program')
    repeated, _ = state.step(calls)
    if not np.array_equal(output, repeated):
        raise AdmissionError('repeated absolute public RL calls differ from SFT')
    native, native_receipt = context.render(calls, export=True)
    rl_native, rl_native_receipt = state.step(calls, export=True)
    if (not np.array_equal(native, rl_native)
            or canonical(semantic_receipt(native_receipt)) != canonical(semantic_receipt(rl_native_receipt))):
        raise AdmissionError('native SFT/RL replay differs')
    if native.shape != context.frame.source_rgb.shape:
        raise AdmissionError('native export geometry differs')
    for image in [output, native]:
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise AdmissionError('invalid finite/range replay output')
    return calls, output, native, {'canonical': receipt, 'native': native_receipt,
                                 'transactions': transaction_receipts}


def _metrics(output, target, native):
    error = np.abs(resize(native, output.shape[:2]) - output) * 255
    return {'canonical_mse': float(np.mean((output.astype(np.float64)-target)**2)),
            'sft_rl_max_error': 0., 'native_sft_rl_max_error': 0.,
            'native_return_mean_code': float(error.mean()), 'native_return_max_code': float(error.max())}


def pending(reason):
    return {'schema': SCHEMA, 'status': 'pending_conversion', 'reason': str(reason)}


def semantic_receipt(value):
    """Pin every execution field while separating measured legacy wall times.

    jpath_fast records build_s/apply_s/stage_s/seconds inside legacy `log`
    entries. Those measurements remain hash-bound in receipts.json. They are
    not deterministic execution semantics and are not compared numerically
    across fresh runs. Log/stage names and every other receipt field remain.
    """
    if isinstance(value, dict):
        result = {key: semantic_receipt(child) for key, child in value.items()}
        if {'log', 'warnings', 'stages'} <= set(value):
            result['log'] = []
            for entry in value['log']:
                log = semantic_receipt(entry)
                for name in ['build_s', 'apply_s', 'seconds']:
                    if name in log: log[name] = 'measured runtime; raw artifact retained'
                if 'stage_s' in log:
                    log['stage_s'] = {key: 'measured runtime; raw artifact retained' for key in log['stage_s']}
                result['log'].append(log)
        return result
    if isinstance(value, (list, tuple)):
        return [semantic_receipt(child) for child in value]
    return value


def build_candidate(source_set, pair_id, renderer, calls, destination, *, fit_record, episode=None):
    """Persist a fitted diagnostic witness, permanently ineligible for SFT.

    fit_record is caller provenance. Its status must explicitly say fitted; it
    supplies no authority to promote outcome quality or native unit conversion.
    """
    if (not isinstance(fit_record, dict) or fit_record.get('status') != 'fitted'
            or not isinstance(fit_record.get('protocol'), dict) or not fit_record['protocol']
            or fit_record.get('label_semantics') != 'independent_public_policy_fit'
            or fit_record.get('conversion_status') != 'complete'):
        raise AdmissionError('pending conversion needs an actual caller fitted-program record')
    canonical(fit_record)
    return _build_candidate(source_set, pair_id, renderer, calls, destination,
                            provenance=fit_record, episode=episode, original=False)


def _original_program(source_set, pair_id, renderer):
    """Reopen verified source evidence; callers cannot provide substitute masks."""
    from .original_edits import compile_original
    row, root, _ = source_set.verify(pair_id)
    extra = {}
    if row['label'].get('unrendered'):
        extra.update(before_xmp=(root/'before_xmp.xmp').read_bytes(),
                     after_xmp=(root/'after_xmp.xmp').read_bytes())
    if any(call.get('op') == 'local' for call in row['label']['action']):
        import io
        from PIL import Image
        raw = (root/'before.jpg').read_bytes()
        if __import__('hashlib').sha256(raw).hexdigest() != row['r2']['before_jpg']['sha256']:
            raise AdmissionError('original source geometry bytes changed')
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
            # training_renderer_io.decode_srgb applies EXIF transpose first.
            if image.getexif().get(274, 1) in (5, 6, 7, 8): width, height = height, width
        extra.update(translated_xmp=(root/'translated.xmp').read_bytes(), source_shape=(height, width))
    return compile_original(row, renderer, **extra)


def build_original_candidate(source_set, pair_id, renderer, destination):
    """Build from the verified original edit list; no caller replacement calls."""
    calls, proof = _original_program(source_set, pair_id, renderer)
    return _build_candidate(source_set, pair_id, renderer, calls, destination,
                            provenance=proof, episode=None, original=True)


def _build_candidate(source_set, pair_id, renderer, calls, destination, *, provenance, episode, original):
    row, binding, context, target, native_target = _context(source_set, pair_id, renderer, include_native_target=True)
    if original:
        expected_calls, expected_proof = _original_program(source_set, pair_id, renderer)
        if canonical(calls) != canonical(expected_calls) or provenance != expected_proof:
            raise AdmissionError('original source edits changed during serialization')
    original_canonical_input = context.frame.canonical_rgb.copy()
    calls = renderer.normalize(calls)
    episode = _episode(renderer, calls, episode)
    calls, output, native, receipts = _replay(context, calls, episode)
    quality = _quality(renderer, context, native_target, native)
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=False)
    fit_record = copy.deepcopy(provenance)
    fit_record['verified_replay_binding'] = {'program_sha256': digest(calls),
        'executor_identity_sha256': digest(renderer.identity), 'source_binding_sha256': digest(binding)}
    provenance_name = 'original_edits.json' if original else 'fit.json'
    write(destination/provenance_name, fit_record)
    write(destination/'receipts.json', receipts)
    np.savez_compressed(destination/'replay.npz', canonical_input=original_canonical_input,
                        canonical_target=target, canonical_output=output, native_output=native)
    artifacts = {name: {'path': name, 'sha256': sources.sha_file(destination/name)}
                 for name in [provenance_name, 'receipts.json', 'replay.npz']}
    record = {'schema': ORIGINAL_SCHEMA if original else SCHEMA, 'status': 'executed_candidate',
              'training_admission': 'pending explicit release' if original else 'diagnostic fit; never an SFT target',
              'source': binding, 'executor_identity': copy.deepcopy(renderer.identity),
              'executor_identity_sha256': digest(renderer.identity), 'adapter_identity': adapter_identity(),
              'contract': renderer.identity['policy_contract'], 'calls': calls, 'program_sha256': digest(calls),
              'episode': episode, 'episode_limits': copy.deepcopy(EPISODE),
              'episode_sha256': digest(episode), 'artifacts': artifacts,
              'canonical_input_sha256': pixel_sha256(original_canonical_input),
              'canonical_input_semantics': INPUT_SEMANTICS,
              'canonical_target_sha256': pixel_sha256(target),
              'canonical_output_sha256': pixel_sha256(output), 'native_output_sha256': pixel_sha256(native),
              'metrics': _metrics(output, target, native), 'quality_guard': quality,
              'qualification': {'capacity': 'this finite executed program only',
                                'source': 'all retained native settings and concrete staged bytes verified',
                                'outcome_quality': 'caller release required; no inferred threshold'}}
    record['candidate_sha256'] = digest(record)
    write(destination/'candidate.json', record)
    return record


def load_candidate(source_set, pair_id, renderer, destination):
    """Reopen bytes and execute the same actual public SFT/RL/native path."""
    destination = Path(destination); record = read(destination/'candidate.json')
    if record.get('schema') not in {SCHEMA, ORIGINAL_SCHEMA} or record.get('status') != 'executed_candidate':
        raise AdmissionError('pending/unexecuted sidecar cannot be loaded')
    if record.get('canonical_input_semantics') != INPUT_SEMANTICS:
        raise AdmissionError('original-source canonical input semantics required')
    bare = copy.deepcopy(record); stored = bare.pop('candidate_sha256', None)
    if stored != digest(bare): raise AdmissionError('candidate content hash differs')
    if record.get('adapter_identity') != adapter_identity(): raise AdmissionError('adapter/source verifier identity changed')
    if record.get('executor_identity') != renderer.identity or record.get('executor_identity_sha256') != digest(renderer.identity):
        raise AdmissionError('selected executor identity changed; replay/relabel required')
    runtime_factory(renderer)
    if record.get('contract') != renderer.identity['policy_contract'] or record.get('program_sha256') != digest(record.get('calls')):
        raise AdmissionError('public program hash differs')
    if record.get('episode_limits') != EPISODE or record.get('episode_sha256') != digest(record.get('episode')):
        raise AdmissionError('declared policy episode differs')
    episode = _episode(renderer, record['calls'], record['episode'])
    files = {}
    original = record['schema'] == ORIGINAL_SCHEMA
    provenance_name = 'original_edits.json' if original else 'fit.json'
    if set(record['artifacts']) != {provenance_name, 'receipts.json', 'replay.npz'}:
        raise AdmissionError('complete fit/replay/native receipt artifacts required')
    for name, artifact in record['artifacts'].items():
        path = safe(destination, artifact['path'])
        if sources.sha_file(path) != artifact['sha256']: raise AdmissionError('fit/replay artifact bytes differ')
        files[name] = path
    fit_record = read(files[provenance_name])
    if not original and (fit_record.get('status') != 'fitted' or not isinstance(fit_record.get('protocol'), dict) or not fit_record['protocol']
            or fit_record.get('label_semantics') != 'independent_public_policy_fit'
            or fit_record.get('conversion_status') != 'complete'):
        raise AdmissionError('conversion remains pending')
    row, binding, context, target, native_target = _context(source_set, pair_id, renderer, include_native_target=True)
    original_canonical_input = context.frame.canonical_rgb.copy()
    if record['source'] != binding: raise AdmissionError('current source/native inventory binding changed')
    if original:
        expected_calls, expected_proof = _original_program(source_set, pair_id, renderer)
        saved_proof = copy.deepcopy(fit_record); saved_proof.pop('verified_replay_binding', None)
        if canonical(expected_calls) != canonical(record['calls']) or saved_proof != expected_proof:
            raise AdmissionError('SFT actions must equal the original source edits; fitted/replaced actions refused')
    if fit_record.get('verified_replay_binding') != {'program_sha256': record['program_sha256'],
            'executor_identity_sha256': record['executor_identity_sha256'], 'source_binding_sha256': digest(binding)}:
        raise AdmissionError('fit artifact is bound to a different source/program/executor')
    calls, output, native, receipts = _replay(context, record['calls'], episode)
    if (canonical(calls) != canonical(record['calls'])
            or canonical(semantic_receipt(receipts)) != canonical(semantic_receipt(read(files['receipts.json'])))):
        raise AdmissionError('actual normalized program or canonical/native receipts differ')
    with np.load(files['replay.npz'], allow_pickle=False) as arrays:
        if set(arrays.files) != {'canonical_input', 'canonical_target', 'canonical_output', 'native_output'}:
            raise AdmissionError('complete actual replay arrays required')
        for name, actual in [('canonical_input', original_canonical_input), ('canonical_target', target),
                             ('canonical_output', output), ('native_output', native)]:
            if pixel_sha256(actual) != record[name+'_sha256'] or not np.array_equal(actual, arrays[name]):
                raise AdmissionError('actual replay pixels differ: '+name)
    if _metrics(output, target, native) != record['metrics']:
        raise AdmissionError('recorded objective/export metrics differ')
    quality = _quality(renderer, context, native_target, native)
    if record.get('quality_guard') != quality: raise AdmissionError('native artifact assessment differs')
    return {'candidate': record, 'model_target': copy.deepcopy(calls), 'context': context, 'native_target': native_target,
            'canonical_input': original_canonical_input, 'canonical_target': target,
            'output': output, 'native_output': native, 'receipts': receipts}


def _quality(renderer, context, target, native):
    if 'training_safety' not in renderer.identity: return None
    from policy_safety_v1 import ArtifactReference
    original = context.original if hasattr(context, 'original') else context.frame.source_rgb
    return ArtifactReference(original, target).check(native)


def require_training_safety(renderer):
    from policy_guarded_v8 import GuardedNativeRenderer
    from policy_colour_v9 import ColourNativeRenderer
    from policy_safety_v1 import identity as safety_identity
    # Core §§13.3,14.6,18.2: exact guarded v8/v9 compatibility does not waive
    # original-action, source, prompt, outcome or caller-release admission.
    if type(renderer) not in (GuardedNativeRenderer, ColourNativeRenderer) or renderer.identity.get('training_safety') != safety_identity():
        raise AdmissionError('training requires an exact registered guarded v8/v9 backend')
    factory = runtime_factory(renderer)
    fresh = factory(renderer.F, look_catalog=renderer.look_catalog,
        source_admission_registry_sha256=renderer.identity.get('source_admission_registry_sha256'),
        reconstruction=renderer.reconstruction)
    if fresh.identity != renderer.identity:
        raise AdmissionError('current guarded code/numeric/runtime identity differs')


def _source_admission(binding, source_set, training_registry):
    if binding['cohort'] != 'train':
        raise AdmissionError('engineering/confirmation study witnesses are permanently training-excluded')
    if not isinstance(training_registry, dict) or training_registry.get('schema') != 'training-source-registry/1':
        raise AdmissionError('actual current training source registry required')
    if digest(training_registry) != binding['registry_sha256']:
        raise AdmissionError('release/current training source registry differs')
    identifiers = {binding.get(k) for k in ['pair_id', 'family_id', 'asset_id', 'grp']} - {None}
    for key in ['evaluation_family_ids', 'renderer_fit_ids', 'development_ids']:
        values = training_registry.get(key)
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise AdmissionError('explicit complete evaluation/fit/development refusal lists required')
        if identifiers.intersection(values): raise AdmissionError('study/evaluation/fit ID is training-excluded')
    if binding['before_jpg_sha256'] in training_registry.get('excluded_before_image_sha256', []):
        raise AdmissionError('source byte alias is training-excluded')
    # Caller must merge the source agent's sealed exclusion supplement into the
    # current training registry. Its hash is an explicit external trust input.
    supplement = training_registry.get('study_exclusion_supplement')
    if (not isinstance(supplement, dict) or supplement.get('sha256') != STUDY_EXCLUSION_SHA256
            or not supplement.get('path')):
        raise AdmissionError('actual sealed study exclusion supplement required')
    exclusions = checked(supplement['path'], supplement['sha256'])
    if exclusions.get('schema') != 'target-fit-study-training-exclusion/2':
        raise AdmissionError('unknown study exclusion evidence')
    if not set(exclusions['excluded_ids']) <= set(training_registry['development_ids']):
        raise AdmissionError('study exclusion identities were not completely merged')
    if not set(exclusions['before_image_sha256']) <= set(training_registry.get('excluded_before_image_sha256', [])):
        raise AdmissionError('study source byte aliases were not completely merged')


def _release(loaded, source_set, release, training_registry):
    record = loaded['candidate']; binding = record['source']
    if record.get('schema') != ORIGINAL_SCHEMA:
        raise AdmissionError('SFT requires original human edits; fitted study programs are diagnostic only')
    quality = record.get('quality_guard')
    if not isinstance(quality, dict) or quality.get('passed') is not True or quality.get('native_assessed') is not True:
        raise AdmissionError('native artifact guard must pass before positive SFT/RL admission')
    _source_admission(binding, source_set, training_registry)
    if not isinstance(release, dict) or release.get('schema') != RELEASE_SCHEMA:
        raise AdmissionError('explicit caller release required; diagnostics do not imply SFT admission')
    expected = {'candidate_sha256': record['candidate_sha256'], 'program_sha256': record['program_sha256'],
                'executor_identity_sha256': record['executor_identity_sha256'],
                'source_binding_sha256': digest(binding), 'source_registry_sha256': binding['registry_sha256']}
    if any(release.get(k) != v for k, v in expected.items()):
        raise AdmissionError('release is not bound to this source/program/executor/replay')
    if release.get('purposes') != ['sft', 'rl'] or not isinstance(release.get('declared_by'), str) or not release['declared_by'].strip():
        raise AdmissionError('release requires a named caller and explicit shared SFT/RL purpose')
    for gate in ['source_qualification', 'corpus_split_dedup', 'prompt_semantics', 'outcome_quality']:
        decision = release.get('gates', {}).get(gate, {})
        if decision.get('status') != 'passed' or not isinstance(decision.get('criterion'), str) or not decision['criterion'].strip():
            raise AdmissionError('caller gate pending: '+gate)
        # Verify the real caller gate artifact. The adapter verifies provenance
        # and replay; it does not substitute its own outcome threshold.
        evidence = decision.get('evidence', {})
        checked(evidence.get('path', ''), evidence.get('sha256'))
        if gate in ['source_qualification', 'corpus_split_dedup']:
            authority = decision.get('current_completeness_authority', {})
            if authority.get('status') != 'complete_for_declared_training_population':
                raise AdmissionError('current population/family completeness authority pending: '+gate)
            if not isinstance(authority.get('population'), str) or not authority['population'].strip():
                raise AdmissionError('explicit current training population authority required: '+gate)
            if authority.get('evidence_sha256') in {binding['scope_seal_index_sha256'], binding['scope_seal_audit_sha256'], binding['scope_seal_supplement_sha256']}:
                raise AdmissionError('diagnostic snapshot seal is not current corpus completeness authority')
            checked(authority.get('evidence_path', ''), authority.get('evidence_sha256'))
    return copy.deepcopy(release)


def admit(source_set, pair_id, renderer, destination, *, release, training_registry):
    require_training_safety(renderer)
    # Current study IDs/byte aliases fail before any training image decoding.
    _, _, binding = source_set.verify(pair_id)
    _source_admission(binding, source_set, training_registry)
    loaded = load_candidate(source_set, pair_id, renderer, destination)
    declared = _release(loaded, source_set, release, training_registry)
    return {'status': 'caller_released', 'candidate_sha256': loaded['candidate']['candidate_sha256'],
            'release_sha256': digest(declared), 'model_target': loaded['model_target']}


def load(source_set, pair_id, renderer, destination, *, release, training_registry):
    require_training_safety(renderer)
    _, _, binding = source_set.verify(pair_id)
    _source_admission(binding, source_set, training_registry)
    loaded = load_candidate(source_set, pair_id, renderer, destination)
    declared = _release(loaded, source_set, release, training_registry)
    loaded['release_sha256'] = digest(declared)
    return loaded


def execute(source_set, pair_id, renderer, destination, *, release, training_registry, export=False):
    """Shared released SFT/RL execution. No alternate policy implementation."""
    loaded = load(source_set, pair_id, renderer, destination,
                  release=release, training_registry=training_registry)
    return loaded['context'].render(loaded['model_target'], export=export)
