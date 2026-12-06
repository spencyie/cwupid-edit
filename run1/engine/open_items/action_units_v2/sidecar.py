"""Hash-bound native→algorithmic relabel records; fitting belongs to the caller."""
from collections import Counter
import math

from .contract import (CONTRACT_VERSION, TOOLS, NATIVE_NEW_KEYS, ContractError,
                       clone, compile_model_actions, digest,
                       execution_actions, require_sha, validate_identity)

BINDING_SCHEMA = 'native-executor-binding/1'
SIDECAR_SCHEMA = 'native-executor-sidecar/1'
SOURCE_HASH_PATHS = {
    'before_jpg_sha256': ('r2','before_jpg','sha256'),
    'final_jpg_sha256': ('r2','final_jpg','sha256'),
    'before_xmp_sha256': ('r2','before_xmp','sha256'),
    'after_xmp_sha256': ('r2','after_xmp','sha256'),
    'translated_xmp_sha256': ('label','lr_jpeg_xmp_sha256'),
}


class AdmissionError(ContractError): pass


def _get(value, path):
    for key in path:
        if not isinstance(value, dict) or key not in value: return None
        value = value[key]
    return value


def bind(native_row, executor_identity, *, source_hashes=None):
    """Bind exact source evidence without editing or interpreting native values.

    Explicit source_hashes may supply missing fields from another real row layout.
    They may not overwrite a conflicting existing native identity. Pass them again
    at admission; no absent source hash is manufactured or inherited implicitly.
    """
    row = clone(native_row); identity = validate_identity(executor_identity)
    if not isinstance(row, dict): raise ContractError('native_row must be a JSON object')
    overrides = clone(source_hashes or {})
    if not isinstance(overrides,dict): raise ContractError('source_hashes must be an explicit mapping')
    if set(overrides) - set(SOURCE_HASH_PATHS): raise ContractError('Unknown native source hash override')
    hashes = {}
    for name, path in SOURCE_HASH_PATHS.items():
        existing = _get(row,path); override = overrides.get(name)
        if existing is not None and override is not None and existing != override:
            raise ContractError('Native source hash override conflicts with '+name)
        hashes[name] = require_sha(existing if existing is not None else override, name)
    for name in ('pair_id','family_id','split'):
        if not isinstance(row.get(name),str) or not row[name]: raise ContractError('Native '+name+' required')
    if row['split'] not in ('train','val'): raise ContractError('Native family split must be explicit')
    source = {'pair_id':row['pair_id'],'family_id':row['family_id'],'split':row['split'],
              'native_row_sha256':digest(row),**hashes}
    result = {'schema':BINDING_SCHEMA,'contract_version':CONTRACT_VERSION,'native_source':source,
              'executor_identity':identity,'executor_identity_sha256':digest(identity)}
    result['binding_sha256'] = digest(result)
    return result


def _binding(binding, *, require_calibration=False):
    result = clone(binding)
    if not isinstance(result,dict) or result.get('schema') != BINDING_SCHEMA or result.get('contract_version') != CONTRACT_VERSION:
        raise AdmissionError('Unknown binding schema/contract')
    stored = result.pop('binding_sha256', None)
    if stored != digest(result): raise AdmissionError('Binding hash differs')
    identity = validate_identity(result['executor_identity'], require_calibration=require_calibration)
    if result['executor_identity_sha256'] != digest(identity): raise AdmissionError('Executor identity hash differs')
    source = result.get('native_source') or {}
    for key in (*SOURCE_HASH_PATHS,'native_row_sha256'): require_sha(source.get(key),key)
    result['binding_sha256'] = stored
    return result


def pending_sidecar(binding, *, reason='No calibrated per-pair conversion/replay evidence'):
    return {'schema':SIDECAR_SCHEMA,'contract_version':CONTRACT_VERSION,'status':'pending_conversion',
            'binding':_binding(binding),'legacy_recipe':None,'legacy_actions':None,'actions':None,
            'program_sha256':None,'replay_evidence':None,'replay_evidence_sha256':None,'reason':str(reason)}


def _nonzero_native(value):
    if isinstance(value,dict):
        for key,child in value.items():
            if key in NATIVE_NEW_KEYS:
                try: neutral = not isinstance(child,bool) and math.isfinite(float(child)) and float(child)==0
                except (TypeError,ValueError): neutral = False
                if not neutral: return True
            if _nonzero_native(child): return True
    elif isinstance(value,(list,tuple)):
        return any(_nonzero_native(child) for child in value)
    return False


def make_program(legacy_recipe, legacy_actions, actions, executor_identity):
    identity = validate_identity(executor_identity, require_calibration=True)
    recipe = clone(legacy_recipe)
    if not isinstance(recipe,dict): raise AdmissionError('Prepared legacy recipe scaffold required')
    if _nonzero_native(recipe): raise AdmissionError('Native global/local Dehaze/Clarity remain unconverted in the scaffold')
    normalized = execution_actions(actions,identity,calibrated=True)
    target = clone(legacy_actions)
    if not isinstance(target,list): raise AdmissionError('Explicit supported legacy action list required')
    if any(not isinstance(call,dict) or call.get('op') in TOOLS for call in target):
        raise AdmissionError('legacy_actions must contain only supported other action families')
    unified = target + [{'op':a['tool'],'params':{k:v for k,v in a.items() if k not in ('tool','version')}} for a in normalized]
    compiled = compile_model_actions(unified,identity)
    if compiled['legacy_actions'] != target or compiled['actions'] != normalized:
        raise AdmissionError('Program does not round-trip through the model action compiler')
    return {'contract_version':CONTRACT_VERSION,'legacy_recipe':recipe,
            'legacy_actions':target,'actions':normalized}


def program_sha256(legacy_recipe, legacy_actions, actions, executor_identity):
    return digest(make_program(legacy_recipe,legacy_actions,actions,executor_identity))


def _replay(binding, program, evidence):
    record = clone(evidence)
    if not isinstance(record,dict): raise AdmissionError('Real per-pair replay/fit evidence required')
    identity = binding['executor_identity']; source = binding['native_source']
    expected = {'binding_sha256':binding['binding_sha256'],'program_sha256':digest(program),
        'executor_identity_sha256':binding['executor_identity_sha256'],
        'calibration_sha256':identity['calibration_sha256'],
        'source_before_sha256':source['before_jpg_sha256'],'source_final_sha256':source['final_jpg_sha256']}
    if any(record.get(key)!=value for key,value in expected.items()):
        raise AdmissionError('Per-pair replay/calibration binding missing or mismatched')
    for key in ('replay_artifact_sha256','fit_artifact_sha256','canonical_input_sha256',
                'canonical_output_sha256','canonical_target_sha256'):
        require_sha(record.get(key),key)
    if record.get('accepted') is not True or record.get('finite') is not True:
        raise AdmissionError('Per-pair fit/replay was not explicitly accepted and finite')
    metrics = record.get('metrics')
    if not isinstance(metrics,dict) or not metrics or any(isinstance(v,bool) or not isinstance(v,(float,int))
            or not math.isfinite(v) for v in metrics.values()):
        raise AdmissionError('Actual finite per-pair fit/replay metrics required')
    return record


def calibrated_sidecar(binding, legacy_recipe, legacy_actions, actions, replay_evidence):
    """Record caller-fitted controls. Never derive them from native slider values."""
    binding = _binding(binding,require_calibration=True)
    program = make_program(legacy_recipe,legacy_actions,actions,binding['executor_identity'])
    evidence = _replay(binding,program,replay_evidence)
    return {'schema':SIDECAR_SCHEMA,'contract_version':CONTRACT_VERSION,'status':'calibrated',
            'binding':binding,**{k:v for k,v in program.items() if k!='contract_version'},
            'program_sha256':digest(program),'replay_evidence':evidence,'replay_evidence_sha256':digest(evidence)}


def _source_admission(native_row, binding, program, evidence, admission_registry):
    try:
        from ..training_scope import exclusion_reason, POLICY
    except ImportError:
        from training_scope import exclusion_reason, POLICY
    if native_row.get('source_domain') != 'rendered_proxy': raise AdmissionError('JPEG-origin native source required')
    if exclusion_reason(native_row): raise AdmissionError('Excluded native Heal/remove source')
    registry = clone(admission_registry)
    identity = binding['executor_identity']
    if not isinstance(registry,dict) or registry.get('schema') != 'training-source-registry/1':
        raise AdmissionError('Current evaluation/renderer-fit admission registry required')
    require_sha(registry.get('source_receipts_sha256'),'source registry receipts SHA')
    if identity.get('source_admission_registry_sha256') != digest(registry):
        raise AdmissionError('Current source admission registry differs from the bound executor identity')
    for key in ('evaluation_family_ids','renderer_fit_ids'):
        values = registry.get(key)
        if not isinstance(values,list) or any(not isinstance(v,str) or not v for v in values) or len(values)!=len(set(values)):
            raise AdmissionError('Explicit unique evaluation/fit ID lists required')
        if any(native_row.get(k) in values for k in ('pair_id','family_id','asset_id')):
            raise AdmissionError('Evaluation or renderer-fit source is excluded from training conversion admission')
    if (native_row.get('flags') or {}).get('renderer_fit_family') is True:
        raise AdmissionError('Native source explicitly belongs to renderer fitting')
    source_build = native_row.get('source_build') or {}
    if source_build.get('scope_policy') != POLICY or source_build.get('native_scope_revision') != 'all-retained-native-xmp/20261022':
        raise AdmissionError('Every-retained-native-XMP scope qualification is missing')
    require_sha(source_build.get('native_settings_inventory_sha256'),'native_settings_inventory_sha256')
    verified = source_build.get('all_native_xml_sha256_verified') or []
    if not verified or any(not isinstance(value,str) for value in verified): raise AdmissionError('Native XML scope bindings are missing')
    for value in verified: require_sha(value,'native XML SHA')
    if any(binding['native_source'][key] not in verified for key in ('before_xmp_sha256','after_xmp_sha256')):
        raise AdmissionError('Native before/after scope binding is missing')
    native_actions = (native_row.get('label') or {}).get('action')
    if not isinstance(native_actions,list) or any(not isinstance(a,dict) or not isinstance(a.get('op'),str) for a in native_actions):
        raise AdmissionError('Explicit native action-family evidence is missing or malformed')
    other_ops = Counter(a.get('op') for a in native_actions if a.get('op') not in TOOLS)
    converted_ops = Counter(a['op'] for a in program['legacy_actions'])
    if any(converted_ops[op]<n for op,n in other_ops.items()):
        raise AdmissionError('Other native action families were dropped from the training program')
    native_other = [a for a in native_actions if a.get('op') not in TOOLS]
    if program['legacy_actions'] != native_other:
        coverage = evidence.get('legacy_action_coverage') or {}
        if (coverage.get('covered') is not True or coverage.get('native_other_actions_sha256') != digest(native_other)
                or coverage.get('prepared_legacy_actions_sha256') != digest(program['legacy_actions'])):
            raise AdmissionError('Other native action payloads changed without explicit replay/materialization coverage')
        require_sha(coverage.get('artifact_sha256'),'legacy action materialization replay artifact')
    flags = native_row.get('flags') or {}
    geometry_ops = {'geometry','crop','upright','rotate','perspective'}
    values = (native_row.get('label') or {}).get('values') or {}
    geometry_values = any(key.startswith(('Crop','Perspective')) or key in ('StraightenAngle','Orientation') for key in values)
    geometry_unknown = (flags.get('framing_matches') is not True or flags.get('needs_homography') is not False
                        or bool(geometry_ops & set(other_ops)) or geometry_values)
    if geometry_unknown:
        coverage = evidence.get('geometry_conversion_coverage') or {}
        if (coverage.get('covered') is not True or coverage.get('program_sha256') != digest(program)
                or coverage.get('preprocess_sha256') != identity['preprocess_sha256']):
            raise AdmissionError('Framing/geometry conversion is pending without explicit replay coverage')
        require_sha(coverage.get('artifact_sha256'),'geometry conversion replay artifact')
    local_unknown = flags.get('has_masks') is not False or flags.get('has_local_edits') is not False
    targeted = any('target' in action for action in program['actions'])
    if local_unknown or targeted:
        coverage = evidence.get('native_local_coverage') or {}
        if coverage.get('covered') is not True or coverage.get('program_sha256') != digest(program):
            raise AdmissionError('Native local/mask conversion is unsupported/pending without explicit replay coverage')
        require_sha(coverage.get('artifact_sha256'),'native local/mask replay coverage artifact')
        if coverage.get('mask_policy_sha256') != binding['executor_identity']['mask_policy_sha256']:
            raise AdmissionError('Native local/mask coverage policy differs')


def admit(sidecar, native_row, executor_identity, *, source_hashes=None, admission_registry=None):
    """Validate conversion/executor admission; source/split/prompt gates still apply."""
    record = clone(sidecar)
    if not isinstance(record,dict) or record.get('schema')!=SIDECAR_SCHEMA or record.get('contract_version')!=CONTRACT_VERSION or record.get('status')!='calibrated':
        raise AdmissionError('Converted calibrated sidecar required; pending actions are not a training target')
    binding = _binding(record['binding'],require_calibration=True)
    expected = bind(native_row,executor_identity,source_hashes=source_hashes)
    if binding != expected: raise AdmissionError('Native source or current executor identity changed; relabel/replay required')
    program = make_program(record['legacy_recipe'],record['legacy_actions'],record['actions'],executor_identity)
    if record.get('program_sha256')!=digest(program): raise AdmissionError('Converted program hash differs')
    if record.get('replay_evidence_sha256')!=digest(record.get('replay_evidence')):
        raise AdmissionError('Replay evidence content hash differs')
    evidence = _replay(binding,program,record.get('replay_evidence'))
    _source_admission(native_row,binding,program,evidence,admission_registry)
    return record


def model_target(sidecar, native_row, executor_identity, *, source_hashes=None, admission_registry=None):
    """Expose only uniform model calls, with versions/hashes owned by executor."""
    record = admit(sidecar,native_row,executor_identity,source_hashes=source_hashes,admission_registry=admission_registry)
    return clone(record['legacy_actions']) + [{'op':a['tool'],
        'params':{key:value for key,value in a.items() if key not in ('tool','version')}} for a in record['actions']]


def reusable(sidecar, native_row, executor_identity, *, source_hashes=None, admission_registry=None):
    try: admit(sidecar,native_row,executor_identity,source_hashes=source_hashes,admission_registry=admission_registry)
    except (ContractError,KeyError,TypeError): return False
    return True
