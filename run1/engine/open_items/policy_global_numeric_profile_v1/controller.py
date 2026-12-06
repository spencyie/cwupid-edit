"""Round13 §§2–4/core §18.2: a restricted multi-operation global profile.

Fifteen existing global numeric operations, literal field omissions,
general joint field sets and actual executable defaults. Larger HSL and
non-numeric/mask/curve domains remain outside this explicit profile. This is qualification scope,
not a repertoire restriction for the complete campaign or source admission.
"""
import copy
import hashlib
from pathlib import Path
import recipe_renderer
from policy_detail_v4 import operators as detail_operators
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_layout_v1 import SchemaLayout, encode_program_slots, restore_program_slots
from policy_probability_v1 import completion_bound
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec, QueryKey, StageSession, observe_rasters
from policy_branching_v1 import Branch, BranchPlan, Condition

OPERATIONS = tuple(sorted(('wb', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'texture', 'vibsat',
    'calibration', 'grade', 'nr_luminance', 'nr_colour', 'sharpen', 'vignette')))
DETAIL_OPERATIONS = ('nr_luminance', 'nr_colour', 'sharpen')


def _fields(schema):
    layout = SchemaLayout(schema); definitions = {}; defaults = {}
    for op in OPERATIONS:
        d = next(a for a in schema['$defs']['call']['oneOf'] if a['properties']['op']['const'] == op)['properties']['params']
        domain = layout.subsets[op]
        if domain.categories > 16383 or set(d['properties'])-{'target'} != set(domain.fields) or d['required']:
            raise ValueError('complete optional numeric field-set domain differs')
        definitions[op] = {f: copy.deepcopy(d['properties'][f]) for f in domain.fields}
        defaults[op] = {}
        for field, spec in definitions[op].items():
            # Core §18.2/Round13 §4: source actual executable defaults. Detail
            # primitives have an independent native dictionary; legacy colour
            # stages use recipe_renderer.DEFAULTS and num(None)==0.
            value = detail_operators.DEFAULTS[field] if op in DETAIL_OPERATIONS else recipe_renderer.DEFAULTS.get(field, 0)
            if (spec['type'] != 'number' or not spec['minimum'] <= value <= spec['maximum']
                    or isinstance(value, bool) or recipe_renderer.num(None) != 0):
                raise ValueError('actual bounded numeric/default measure differs')
            defaults[op][field] = value
    return layout, definitions, defaults


def numeric_config(schema, *, memory_width, memory_layers, width, layers, attention_heads, feedforward_width):
    layout, definitions, defaults = _fields(schema); heads = []
    for op in OPERATIONS:
        heads.extend((HeadSpec(op+'_presence', 'presence', ('S',)),
            HeadSpec(op+'_fields', 'categorical', ('S',), values=layout.subsets[op].categorical_values(max_categories=16383))))
        for f, spec in definitions[op].items(): heads.append(HeadSpec(f, 'normal', ('V',),
            low=spec['minimum'], high=spec['maximum'], defaults=(defaults[op][f],)))
    return DecoderConfig(memory_width=memory_width, memory_layers=memory_layers, width=width, layers=layers,
        attention_heads=attention_heads, feedforward_width=feedforward_width,
        operations=tuple(OperationSpec(op, True, False) for op in OPERATIONS), heads=tuple(heads))


def project_original(calls, schema):
    transport = encode_integer_observations(calls, schema); semantic = transport['semantic_calls']; layout, _, _ = _fields(schema)
    root = encode_program_slots(semantic, layout)
    if any(layout.slots[s['slot']][0] not in OPERATIONS or layout.slots[s['slot']][1] != -1 for s in root['slots']):
        raise ValueError('whole original outside declared fifteen-global-numeric-operation profile; do not drop masks/curves/other controls')
    return dict(transport=transport, root=root, layout=layout, original_sha256=digest(calls),
        semantic_sha256=digest(semantic), params={c['op']: copy.deepcopy(c['params']) for c in semantic})


def run_numeric(decoder, memory, renderer, source_rgb, schema, *, max_fingerprint_bytes,
             generator=None, teacher_calls=None, replay=None):
    if (len(memory.source_sha256) != 1 or memory.source_sha256[0] != pixel_sha256(source_rgb)
            or teacher_calls is not None and (generator is not None or replay is not None)
            or replay is not None and generator is not None):
        raise ValueError('one immutable source and exact collection mode required')
    expected = numeric_config(schema, **{k: getattr(decoder.config, k) for k in
        ('memory_width', 'memory_layers', 'width', 'layers', 'attention_heads', 'feedforward_width')})
    if digest(expected.to_dict()) != digest(decoder.config.to_dict()): raise ValueError('exact numeric profile/default registry required')
    original = project_original(teacher_calls, schema) if teacher_calls is not None else None
    observed = original['params'] if original is not None else {}; renderer_sha = digest(renderer.identity)
    if renderer.identity['detail_code_sha256']['operators.py'] != hashlib.sha256(Path(detail_operators.__file__).read_bytes()).hexdigest():
        raise ValueError('native detail source differs from pinned renderer')
    decoder_sha = decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    grammar = digest({'scope': 'restricted fifteen-global-numeric operations only', 'operations': OPERATIONS,
        'schema': digest(schema), 'controller': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_zero_default_source': hashlib.sha256(Path(recipe_renderer.__file__).read_bytes()).hexdigest(),
        'fieldsets': 'complete joint categorical, literal omitted values unscored; selected defaults are actual native atoms', 'selected_defaults': _fields(schema)[2], 'native_detail_source': hashlib.sha256(Path(detail_operators.__file__).read_bytes()).hexdigest()})
    session = StageSession(decoder, memory, expected_decoder_sha256=decoder_sha,
        expected_backbone_component_sha256=memory.component_sha256, expected_context_sha256=memory.context_sha256,
        renderer_sha256=renderer_sha, grammar_sha256=grammar,
        distribution_identity_sha256=digest({'decoder': decoder_sha, 'backbone': memory.component_sha256}),
        max_fingerprint_bytes=max_fingerprint_bytes, replay=replay['trace'] if replay is not None else None,
        replay_plans=replay['plan_receipt'] if replay is not None else None)
    def bound(stage, prefix):
        selected = sum(r.value is True for r in prefix if r.stage == 'S' and r.query.head.endswith('_presence'))
        return completion_bound({'calls': 128, 'points': 1024, 'masks': 16}, operation_calls=selected, masks=0, fixed_points=0)
    def options(values):
        if replay is not None: return {}
        return {'teacher_forced': True, 'observations': values} if original is not None else {'generator': generator}
    queries = []; branches = []; values = {}
    for op in OPERATIONS:
        p = QueryKey(op+'_presence', op, -1); f = QueryKey(op+'_fields', op, -1)
        queries.extend((p, f)); branches.extend((Branch(p), Branch(f, (Condition(p.event_path('S'), 'equals', True),))))
        values[p.event_path('S')] = op in observed
        if op in observed: values[f.event_path('S')] = tuple(sorted(observed[op]))
    session.begin('S', tuple(queries), branch_plan=BranchPlan('S', tuple(branches)))
    session.commit(**options(values), completion=bound)
    for stage in ('T1', 'T2', 'T3', 'T4', 'G'): session.begin(stage, ()); session.commit(completion=bound)
    selected = {r.query.operation: r.value for r in session.prefix if r.query.head.endswith('_fields')}
    queries = tuple(QueryKey(f, op, -1) for op in OPERATIONS for f in selected.get(op, ()))
    raster = observe_rasters(renderer, source_rgb, [], expected_renderer_sha256=renderer_sha)
    session.begin('V', queries, raster=raster, structural_program_sha256=digest([]))
    values = {q.event_path('V'): observed[q.operation][q.head] for q in queries} if original is not None else {}
    sampled = session.commit(**options(values)); params = {op: {} for op in selected}
    for q, value in zip(queries, sampled): params[q.operation][q.head] = value
    program = [{'op': op, 'params': params[op]} for op in OPERATIONS if op in params]
    result = session.finish(); result.update(program=program, grammar_sha256=grammar,
        sampled_structural_program=[], raster_observation=raster.body,
        profile='restricted fifteen-global-numeric multi-operation profile', full_program_legality_checked=False)
    if original is not None:
        root = copy.deepcopy(original['root']); layout = original['layout']
        root['slots'] = [{'slot': layout.call_slot(c), 'call': copy.deepcopy(c)} for c in program]
        semantic = restore_program_slots(root, layout, original_program_sha256=original['semantic_sha256'])
        transport = copy.deepcopy(original['transport']); transport['semantic_calls'] = semantic
        result['restored_original_calls'] = restore_integer_observations(transport, schema, original_program_sha256=original['original_sha256'])
        if digest(teacher_calls) != original['original_sha256']: raise RuntimeError('original controls changed')
    return result
