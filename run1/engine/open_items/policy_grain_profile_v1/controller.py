"""Round13 §§2–4: exact anyOf field sets and defaults for global grain.

This covers one complete operation domain, not complete multi-operation/mask
grammar. Whole originals outside that domain are rejected without dropping calls.
"""
import copy
import hashlib
from pathlib import Path
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_detail_v4 import operators
from policy_layout_v1 import SchemaLayout, encode_program_slots, restore_program_slots
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from policy_probability_v1 import completion_bound
from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec, QueryKey, StageSession, observe_rasters
from policy_branching_v1 import Branch, BranchPlan, Condition

P = QueryKey('presence', 'grain', -1)
F = QueryKey('fields', 'grain', -1)
FIELDS = ('GrainAmount', 'GrainFrequency', 'GrainSeed', 'GrainSize')


def defaults():
    actual = {k: operators.DEFAULTS[k] for k in FIELDS}
    if actual != {'GrainAmount': 0, 'GrainFrequency': 50, 'GrainSeed': 0, 'GrainSize': 25}:
        raise ValueError('native grain defaults differ; do not silently change the action measure')
    return actual


def grain_config(schema, *, memory_width, memory_layers, width, layers, attention_heads, feedforward_width):
    layout = SchemaLayout(schema); domain = layout.subsets['grain']; native = defaults()
    params = next(a for a in schema['$defs']['call']['oneOf'] if a['properties']['op']['const'] == 'grain')['properties']['params']['properties']
    if domain.fields != FIELDS or domain.categories != 15: raise ValueError('complete original grain field-set domain differs')
    heads = [HeadSpec('presence', 'presence', ('S',)), HeadSpec('fields', 'categorical', ('S',),
        values=domain.categorical_values(max_categories=15))]
    for field in FIELDS:
        definition = params[field]
        if field == 'GrainSeed':
            if (definition['type'], definition['minimum'], definition['maximum']) != ('integer', 0, 2147483647):
                raise ValueError('original seed interval differs')
            heads.append(HeadSpec(field, 'uniform_integer', ('V',), low=0, high=2147483647))
        else:
            if (definition['type'], definition['minimum'], definition['maximum']) != ('number', 0, 100):
                raise ValueError('original continuous grain interval differs')
            # The normalizer inserts these exact defaults. A selected field has
            # one default atom, merged with a boundary by CensoredNormal; an
            # absent field is omitted/forced and never becomes a scored value.
            heads.append(HeadSpec(field, 'normal', ('V',), low=0, high=100, defaults=(native[field],)))
    return DecoderConfig(memory_width=memory_width, memory_layers=memory_layers, width=width, layers=layers,
        attention_heads=attention_heads, feedforward_width=feedforward_width,
        operations=(OperationSpec('grain', True, False),), heads=tuple(heads))


def project_original(calls, schema):
    transport = encode_integer_observations(calls, schema); semantic = transport['semantic_calls']; layout = SchemaLayout(schema)
    root = encode_program_slots(semantic, layout)
    if any(tuple(layout.slots[s['slot']]) != ('grain', -1) for s in root['slots']):
        raise ValueError('complete original is outside the global-grain-only profile; no dropping/merging')
    return {'layout': layout, 'root': root, 'transport': transport,
        'params': copy.deepcopy(semantic[0]['params']) if semantic else None,
        'original_sha256': digest(calls), 'semantic_sha256': digest(semantic)}


def run_grain(decoder, memory, renderer, source_rgb, schema, *, max_fingerprint_bytes,
              generator=None, teacher_calls=None, replay=None):
    if (len(memory.source_sha256) != 1 or memory.source_sha256[0] != pixel_sha256(source_rgb)
            or teacher_calls is not None and (generator is not None or replay is not None)
            or replay is not None and generator is not None):
        raise ValueError('one immutable source and exact collection mode required')
    config = grain_config(schema, **{k: getattr(decoder.config, k) for k in
        ('memory_width', 'memory_layers', 'width', 'layers', 'attention_heads', 'feedforward_width')})
    if digest(config.to_dict()) != digest(decoder.config.to_dict()): raise ValueError('actual grain head/default registry differs')
    native = defaults(); native_sha = digest(native); operator_sha = hashlib.sha256(Path(operators.__file__).read_bytes()).hexdigest()
    if renderer.identity['detail_code_sha256']['operators.py'] != operator_sha:
        raise ValueError('actual native operator code differs from renderer identity')
    original = project_original(teacher_calls, schema) if teacher_calls is not None else None
    observed = original['params'] if original is not None else None
    renderer_sha = digest(renderer.identity); decoder_sha = decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    grammar = digest({'scope': 'complete global-grain field-set domain only', 'schema_sha256': digest(schema), 'native_defaults_sha256': native_sha,
        'native_operator_sha256': operator_sha, 'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'integer_bridge': 'existing reversible original-schema transport', 'absent_fields': 'literal omission, forced native defaults, unscored'})
    session = StageSession(decoder, memory, expected_decoder_sha256=decoder_sha,
        expected_backbone_component_sha256=memory.component_sha256, expected_context_sha256=memory.context_sha256,
        renderer_sha256=renderer_sha, grammar_sha256=grammar,
        distribution_identity_sha256=digest({'decoder': decoder_sha, 'backbone': memory.component_sha256}),
        max_fingerprint_bytes=max_fingerprint_bytes, replay=replay['trace'] if replay is not None else None,
        replay_plans=replay['plan_receipt'] if replay is not None else None)
    def bound(stage, prefix):
        present = next((p.value for p in prefix if p.query == P), False)
        return completion_bound({'calls': 128, 'points': 1024, 'masks': 16}, operation_calls=int(present), masks=0, fixed_points=0)
    def options(values):
        if replay is not None: return {}
        return {'teacher_forced': True, 'observations': values} if original is not None else {'generator': generator}
    plan = BranchPlan('S', (Branch(P), Branch(F, (Condition(P.event_path('S'), 'equals', True),))))
    session.begin('S', (P, F), branch_plan=plan)
    values = {P.event_path('S'): observed is not None}
    if observed is not None: values[F.event_path('S')] = tuple(sorted(observed))
    session.commit(**options(values), completion=bound)
    for stage in ('T1', 'T2', 'T3', 'T4', 'G'): session.begin(stage, ()); session.commit(completion=bound)
    selected = next((p.value for p in session.prefix if p.query == F), ())
    queries = tuple(QueryKey(field, 'grain', -1) for field in selected)
    raster = observe_rasters(renderer, source_rgb, [], expected_renderer_sha256=renderer_sha)
    session.begin('V', queries, raster=raster, structural_program_sha256=digest([]))
    values = {q.event_path('V'): observed[q.head] for q in queries} if original is not None else {}
    sampled = session.commit(**options(values))
    program = [{'op': 'grain', 'params': {q.head: value for q, value in zip(queries, sampled)}}] if selected else []
    result = session.finish(); result.update(program=program, grammar_sha256=grammar,
        sampled_structural_program=[], raster_observation=raster.body,
        profile='complete global-grain field sets only', full_program_legality_checked=False)
    if digest(defaults()) != native_sha or hashlib.sha256(Path(operators.__file__).read_bytes()).hexdigest() != operator_sha:
        raise ValueError('native default/code identity changed during the attempt')
    if original is not None:
        layout = original['layout']; root = copy.deepcopy(original['root'])
        root['slots'] = [{'slot': layout.call_slot(c), 'call': copy.deepcopy(c)} for c in program]
        semantic = restore_program_slots(root, layout, original_program_sha256=original['semantic_sha256'])
        transport = copy.deepcopy(original['transport']); transport['semantic_calls'] = semantic
        result['restored_original_calls'] = restore_integer_observations(transport, schema, original_program_sha256=original['original_sha256'])
        if digest(teacher_calls) != original['original_sha256']: raise RuntimeError('original grain controls changed')
    return result
