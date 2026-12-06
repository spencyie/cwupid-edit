"""Model-visible schemas derived from the real registered policy domains."""
import copy
import hashlib
from pathlib import Path

import jpath_fast
import policy_masks_v3
from action_units_v2 import canonical, digest
from policy_renderer_v3 import parameter_bounds
from policy_masks_v3 import MAX_MASKS, MAX_POINTS, MAX_CALLS, MAX_PROGRAM_BYTES, MAX_DEPTH
from policy_training_v3.adapter import runtime_factory, adapter_identity, EPISODE
from .validation import validate

VERSION = 'policy-tools/20261023-v8-guarded'
CONTEXT_REFERENCE_TOKENS = 24576


def number(lo, hi, *, integer=False):
    return {'type': 'integer' if integer else 'number', 'minimum': lo, 'maximum': hi}


def obj(properties, required=()):
    return {'type': 'object', 'properties': properties, 'required': list(required), 'additionalProperties': False}


def vector(count, lo, hi):
    return {'type': 'array', 'minItems': count, 'maxItems': count, 'items': number(lo, hi)}


def _mask_defs():
    # Preserve the exact primitive domains once. Combine nesting remains finite:
    # JOINT_TARGET_FIT_PROTOCOL_20261023 §4; mask0..mask4, no recursive cycle.
    common = {'kind': {}, 'invert': {'type': 'boolean'}, 'opacity': number(0, 1)}
    kinds = []
    def add(kind, properties, required):
        kinds.append(obj({**common, 'kind': {'const': kind}, **properties}, ['kind', *required]))
    point = {**vector(2, -2, 3), 'description': 'Normalized x,y in the current source canvas; after an explicit warp. Frame edges are 0 and 1.'}
    add('linear', {'zero': point, 'full': point}, ['zero', 'full'])
    add('radial', {'center': point, 'radius': vector(2, .0001, 4),
                   'angle': number(-180, 180), 'feather': number(0, 1)}, ['center', 'radius'])
    add('polygon', {'points': {'type': 'array', 'minItems': 3, 'maxItems': MAX_POINTS, 'items': point},
                    'feather': number(0, .25)}, ['points'])
    dab = obj({'point': point, 'radius': number(.0001, 2), 'opacity': number(0, 1),
               'hardness': number(0, 1), 'erase': {'type': 'boolean'}}, ['point', 'radius'])
    add('brush', {'dabs': {'type': 'array', 'minItems': 1, 'maxItems': MAX_POINTS, 'items': dab}}, ['dabs'])
    add('luminance', {'range': vector(4, 0, 1)}, ['range'])
    color_common = {'radius': number(.01, 150), 'softness': number(0, 1)}
    add('color', {**color_common, 'point': vector(2, 0, 1)}, ['point'])
    add('color', {**color_common, 'rgb': vector(3, 0, 1)}, ['rgb'])
    definitions = {'mask_atoms': {'oneOf': kinds}}
    for depth in range(MAX_DEPTH, -1, -1):
        atoms = {'$ref': '#/$defs/mask_atoms'}
        if depth == MAX_DEPTH:
            definitions['mask'+str(depth)] = atoms
        else:
            component = obj({'mode': {'enum': ['add', 'subtract', 'intersect']},
                             'spec': {'$ref': '#/$defs/mask'+str(depth+1)}}, ['mode', 'spec'])
            combine = obj({**common, 'kind': {'const': 'combine'},
                           'components': {'type': 'array', 'minItems': 1, 'maxItems': MAX_MASKS, 'items': component}},
                          ['kind', 'components'])
            definitions['mask'+str(depth)] = {'oneOf': [atoms, combine]}
    return definitions


def _call(op, params):
    return obj({'op': {'const': op}, 'params': params}, ['op', 'params'])


def _schemas(renderer):
    target = {'type': 'string', 'minLength': 1, 'maxLength': 64}
    switch = {'oneOf': [{'type': 'boolean'}, {'enum': ['True', 'False']}]}
    calls = [_call('mask', obj({'name': target, 'spec': {'$ref': '#/$defs/mask0'}}, ['name', 'spec']))]
    registered = []
    for op in [*renderer.legacy_order, 'dehaze', 'clarity']:
        if op in registered: continue
        registered.append(op)
        if op == 'look':
            groups = {}
            for name, resource in renderer.look_catalog.items():
                groups.setdefault(tuple(resource['span']), []).append(name)
            for span, names in sorted(groups.items()):
                calls.append(_call(op, obj({'name': {'type': 'string', 'enum': sorted(names)},
                    'amount': number(*span), 'OverrideLookVignette': switch, 'target': target}, ['name'])))
            continue
        if op in ('dehaze', 'clarity'):
            properties = {'amount': number(-1, 1), 'target': target}
            properties['amount']['description'] = ('Absolute independent normalized amount; 0 is identity. Positive removes haze, negative adds haze.'
                if op == 'dehaze' else 'Absolute independent normalized amount; 0 is identity. Positive enhances midscale structure, negative softens it.')
            if op == 'dehaze': properties['color'] = number(0, 1)
            if op == 'dehaze': properties['color']['description'] = '0 uses neutral airlight; 1 uses the automatic colored-airlight correction.'
            calls.append(_call(op, obj(properties, ['amount'])))
            continue
        if op == 'blur':
            calls.append(_call(op, obj({'radius': {**number(0, 32), 'description': 'Blur radius in pixels of a 512-long-edge frame; 0 is identity. Native optical footprint scales with frame size.'}, 'shape': {'enum': ['gaussian', 'disk']},
                                       'boost': number(0, 1), 'target': target}, ['radius'])))
            continue
        if op == 'warp':
            calls.append(_call(op, obj({'quad': {'type': 'array', 'minItems': 4, 'maxItems': 4,
                                               'description': 'Original-source x,y for output top-left, top-right, bottom-right, bottom-left. Strictly convex orientation-preserving quad; same canvas/aspect. Identity is[[0,0],[1,0],[1,1],[0,1]].',
                                               'items': vector(2, 0, 1)}}, ['quad'])))
            continue
        stage = jpath_fast.rr.STAGE[op]
        keys = sorted({k for k in stage.keys if not k.startswith('_')} - {'dmired', 'dtint'})
        properties = {'target': target}
        for key in keys:
            if key == 'ConvertToGrayscale': properties[key] = switch
            elif key == 'curves':
                point = vector(2, 0, 255)
                if 'training_safety' in renderer.identity: point['items']['type'] = 'integer'
                properties[key] = obj({channel: {'type': 'array', 'minItems': 2, 'maxItems': 64, 'items': point}
                    for channel in jpath_fast.rr.CURVE_KEYS})
            else:
                properties[key] = number(*parameter_bounds(key), integer=key == 'GrainSeed' and renderer.identity.get('detail_primitive_version') is not None)
        params = obj(properties)
        # At least one actual control, rather than a target-only empty action.
        params['anyOf'] = [{'required': [key]} for key in keys]
        calls.append(_call(op, params))
    if 'native_colour' in renderer.identity:
        # Core §18.2: literal native positions with explicit mask and amount.
        calls += [_call('local_hue', obj({'target': target, 'LocalHue': number(-1, 1),
            'CorrectionAmount': number(0, 2)}, ['target','LocalHue','CorrectionAmount'])),
            _call('local_toning', obj({'target': target, 'LocalToningHue': number(0, 360),
                'LocalToningSaturation': number(0, 1), 'CorrectionAmount': number(0, 2)},
                ['target','LocalToningHue','LocalToningSaturation','CorrectionAmount']))]
    return calls


def code_identity():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ['__init__.py', 'schema.py', 'validation.py', 'runner.py']}


def export_contract(renderer):
    factory = runtime_factory(renderer)
    fresh = factory(renderer.F, look_catalog=renderer.look_catalog,
                    source_admission_registry_sha256=renderer.identity.get('source_admission_registry_sha256'),
                    reconstruction=renderer.reconstruction)
    if fresh.identity != renderer.identity:
        raise ValueError('actual current runtime identity differs from selected renderer')
    definitions = _mask_defs()
    definitions['call'] = {'oneOf': _schemas(renderer)}
    schema = {'$schema': 'https://json-schema.org/draft/2020-12/schema',
              'title': 'Absolute public photo editing transaction', '$defs': definitions,
              **obj({'calls': {'type': 'array', 'maxItems': MAX_CALLS, 'items': {'$ref': '#/$defs/call'}}}, ['calls'])}
    contract = {'schema': 'policy-tools-contract/4', 'version': VERSION,
                'policy_contract': renderer.identity['policy_contract'],
                'executor_identity': copy.deepcopy(renderer.identity), 'executor_identity_sha256': digest(renderer.identity),
                'adapter_identity': adapter_identity(), 'tools_code_sha256': code_identity(),
                'mask_schema_encoding': {'version': 'finite-depth-shared-mask-atoms/1',
                    'primitive_definition': 'mask_atoms', 'combine_depth_limit': MAX_DEPTH,
                    'semantics': 'unchanged strict primitive alternatives; bounded mask0..mask4 references, no recursive cycle'},
                'domain_provenance': {'legacy_keys': 'actual selected renderer legacy_op_order and recipe_renderer.STAGE keys',
                    'numeric_bounds': 'actual policy_renderer_v3.parameter_bounds', 'look_names_spans': 'actual selected renderer.look_catalog',
                    'mask_domains': 'audited explicit policy_masks_v3.validate domains; runtime remains final validator',
                    'mask_source_sha256': hashlib.sha256(Path(policy_masks_v3.__file__).read_bytes()).hexdigest(),
                    'detail_code_sha256': renderer.identity.get('detail_code_sha256'),
                    'geometry_code_sha256': renderer.identity.get('geometry_code_sha256'),
                    'native_base_version': renderer.identity.get('native_base_version'),
                    'native_base_code_sha256': renderer.identity.get('native_base_code_sha256')},
                'model_tool': {'name': 'edit_image',
                    'description': 'Set absolute public controls and explicit masks. Repeated controls replace values from the same original; partial transactions retain other controls. Dehaze/Clarity amount uses independent normalized[-1,1] units. When registered, warp reads the original source and masks refer to the post-warp canvas. Runtime validates references, order and cumulative limits.',
                    'input_schema': schema},
                'schema_sha256': digest(schema), 'schema_canonical_utf8_bytes': len(canonical(schema)),
                'limits': {'masks': MAX_MASKS, 'geometry_points': MAX_POINTS, 'calls_per_transaction': MAX_CALLS,
                           'canonical_calls_json_bytes': MAX_PROGRAM_BYTES, 'mask_combine_depth': MAX_DEPTH,
                           'episode': copy.deepcopy(EPISODE), 'context_reference_tokens': CONTEXT_REFERENCE_TOKENS,
                           'tokenizer_specific_context_fit': 'pending pinned tokenizer, prompt/image/tool framing and total context accounting'},
                'runtime_final_checks': ['mask references and uniqueness', 'full-program order', 'curve x and parametric split ordering',
                    'luminance range ordering', 'cumulative mask/point/byte/call caps', 'actual resource availability', 'finite/range output', 'atomic state/horizon'],
                'optional_geometry': {'v5_v6': 'explicit registered geometry-capable class only; source-only convex quad; same native canvas/aspect',
                    'selected': renderer.identity.get('geometry_ops') == ['warp']},
                'optional_native_export': {'v7': 'explicit DirectNativeRenderer; actual native point operators and one source-mask blend; mixed programs/native grid restrictions retain recorded v6 fallback; separate identity/replay',
                    'v6': 'explicit NativePolicyRenderer; full-native legacy global base, unchanged canonical actions; new native identity/replay',
                    'selected': renderer.identity.get('native_base_version') is not None,
                    'qualification': 'optional engineering backend; native projection tails unqualified; no training release inferred'},
                'pending_capabilities': {'other_geometry': 'aspect change, reflection, arbitrary matrix/native geometry payloads are not accepted'},
                'source_admission': 'diagnostic construction is explicit; training sessions require policy_training_v3.load and its separate actual release gates'}
    if 'training_safety' in renderer.identity:
        contract['training_safety'] = copy.deepcopy(renderer.identity['training_safety'])
        bound = renderer.identity['training_safety']['policy']['curve']['max_slope']
        kind = renderer.identity['bundle_manifest']['effective_configuration']['curve_spline']
        contract['model_tool']['description'] += (f' Natural retouching: integer curve knots in [0,255], nondecreasing y, and an evaluated {kind} spline with derivative in [0,{bound:g}] and no overshoot. '
            'Reference-bound artifact checks reject color breakup. Rejected transactions do not consume the edit horizon.')
        contract['runtime_final_checks'] += ['evaluated curve monotonicity/slope/overshoot', 'reference-bound artifact guard']
    contract['contract_sha256'] = digest(contract)
    return contract


def payload(calls):
    """The SFT target and RL tool arguments use this identical wrapper."""
    return {'calls': copy.deepcopy(calls)}


def validate_payload(contract, value):
    bare = copy.deepcopy(contract); stored = bare.pop('contract_sha256', None)
    if stored != digest(bare) or digest(contract['model_tool']['input_schema']) != contract['schema_sha256']:
        raise ValueError('tool contract/schema content hash differs')
    # canonical() also rejects non-JSON containers and all nonfinite values.
    canonical(value)
    validate(value, contract['model_tool']['input_schema'])
    if 'training_safety' in contract:
        from policy_safety_v1 import validate_curves, identity as safety_identity
        if contract['training_safety'] != safety_identity(): raise ValueError('safety contract changed')
        spline = contract['executor_identity']['bundle_manifest']['effective_configuration']['curve_spline']
        validate_curves(value['calls'], spline=spline)
    return copy.deepcopy(value['calls'])


def write_contract(renderer, destination):
    contract = export_contract(renderer)
    with Path(destination).open('xb') as stream:
        stream.write(canonical(contract)+b'\n')
    return contract
