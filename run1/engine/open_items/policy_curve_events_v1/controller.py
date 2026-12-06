"""Restricted single-global-channel grammar through the guarded stage controller.

Round 13 §§2–3; core §18.2. This is a narrow integration fixture/profile, not
the complete v9 compiler, training admission or authority to label/train. Full
program legality remains the actual renderer/REPLACE executor's responsibility.
"""
import copy
import hashlib
from pathlib import Path
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_probability_v1 import completion_bound
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from policy_decoder_v1.core import DecoderConfig, HeadSpec, OperationSpec, QueryKey
from policy_decoder_v1.session import StageSession
from policy_decoder_v1.raster import observe_rasters
from policy_branching_v1 import Branch, BranchPlan, IntegerChain
from .events import project_curve, POSITIONS, MINIMUM, MAXIMUM

S = QueryKey('curve_presence', 'curves', -1)
X = QueryKey('curve_x', 'curves', -1)


def curve_config(*, memory_width, memory_layers, width, layers, attention_heads, feedforward_width):
    return DecoderConfig(memory_width=memory_width, memory_layers=memory_layers, width=width, layers=layers,
        attention_heads=attention_heads, feedforward_width=feedforward_width,
        operations=(OperationSpec('curves', True, False),),
        heads=(HeadSpec('curve_presence', 'presence', ('S',)),
            HeadSpec('curve_x', 'knot_vector', ('G',), size=POSITIONS, minimum=MINIMUM, maximum=MAXIMUM),
            HeadSpec('curve_y', 'categorical', ('V',), values=tuple(range(POSITIONS)))))


def _schema(schema, channel):
    alternatives = [a for a in schema['$defs']['call']['oneOf'] if a['properties']['op']['const'] == 'curves']
    if len(alternatives) != 1: raise ValueError('one actual curve schema required')
    properties = alternatives[0]['properties']['params']['properties']['curves']['properties']
    if channel not in properties: raise ValueError('channel not in the actual frozen schema')
    definition = properties[channel]; point = definition['items']; coordinate = point['items']
    if (definition['type'] != 'array' or definition['minItems'] != MINIMUM or definition['maxItems'] != MAXIMUM
            or point['type'] != 'array' or point['minItems'] != 2 or point['maxItems'] != 2
            or coordinate['type'] != 'integer' or coordinate['minimum'] != 0 or coordinate['maximum'] != POSITIONS-1):
        raise ValueError('actual curve event domains differ from this restricted grammar')


def run_single_curve(decoder, memory, renderer, source_rgb, schema, *, channel, max_fingerprint_bytes,
                     generator=None, teacher_calls=None, replay=None):
    _schema(schema, channel)
    if (len(memory.source_sha256) != 1 or memory.source_sha256[0] != pixel_sha256(source_rgb)
            or teacher_calls is not None and (generator is not None or replay is not None)
            or replay is not None and generator is not None):
        raise ValueError('one immutable source and one exact collection mode required')
    expected = curve_config(**{k: getattr(decoder.config, k) for k in
        ('memory_width', 'memory_layers', 'width', 'layers', 'attention_heads', 'feedforward_width')})
    if digest(expected.to_dict()) != digest(decoder.config.to_dict()): raise ValueError('actual decoder does not implement this exact restricted head registry')
    bridge = None; original_sha = None; projection = None
    if teacher_calls is not None:
        original_sha = digest(teacher_calls); bridge = encode_integer_observations(teacher_calls, schema)
        semantic = bridge['semantic_calls']
        if semantic:
            if (len(semantic) != 1 or semantic[0]['op'] != 'curves' or set(semantic[0]['params']) != {'curves'}
                    or set(semantic[0]['params']['curves']) != {channel}):
                raise ValueError('original lies outside this restricted profile; do not drop operations/channels/masks')
            projection = project_curve(semantic[0]['params']['curves'][channel])
    renderer_sha = digest(renderer.identity)
    grammar = digest({'scope': 'restricted single global curve channel, not complete v9 compiler', 'channel': channel,
        'schema_sha256': digest(schema), 'event_units': {'G': 'one complete x vector', 'V': 'one y per actual selected x, forced values skipped'},
        'controller_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    decoder_sha = decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    session = StageSession(decoder, memory, expected_decoder_sha256=decoder_sha,
        expected_backbone_component_sha256=memory.component_sha256, expected_context_sha256=memory.context_sha256,
        renderer_sha256=renderer_sha, grammar_sha256=grammar,
        distribution_identity_sha256=digest({'decoder_sha256': decoder_sha, 'backbone_sha256': memory.component_sha256}),
        max_fingerprint_bytes=max_fingerprint_bytes,
        replay=replay['trace'] if replay is not None else None,
        replay_plans=replay['plan_receipt'] if replay is not None else None)
    def bound(stage, prefix):
        present = next((p.value for p in prefix if p.stage == 'S' and p.query == S), False)
        # No masks/warp in this restricted grammar. Curve count is independently
        # limited to2–64 by the exact G law; final spline safety is still open.
        return completion_bound({'calls': 128, 'points': 1024, 'masks': 16}, operation_calls=int(present), masks=0, fixed_points=0)
    def options(observations):
        if replay is not None: return {}
        if teacher_calls is not None: return {'teacher_forced': True, 'observations': observations}
        return {'generator': generator}
    session.begin('S', (S,)); (present,) = session.commit(**options({S.event_path('S'): projection is not None}), completion=bound)
    for stage in ('T1', 'T2', 'T3', 'T4'):
        session.begin(stage, ()); session.commit(completion=bound)
    session.begin('G', (X,) if present else ())
    sampled = session.commit(**options({X.event_path('G'): projection['x_knots']} if present and projection is not None else {}), completion=bound)
    indices = [i for i, chosen in enumerate(sampled[0]) if chosen] if present else []
    queries = tuple(QueryKey('curve_y', 'curves', -1, record_index=x) for x in indices)
    branches = tuple(Branch(query, integer_chain=IntegerChain(queries[i-1].event_path('V') if i else None, 0, POSITIONS-1))
        for i, query in enumerate(queries))
    previous_paths = tuple(sorted([S.event_path('S')]+([X.event_path('G')] if present else [])))
    plan = BranchPlan('V', branches, previous_paths=previous_paths)
    observation = observe_rasters(renderer, source_rgb, [], expected_renderer_sha256=renderer_sha)
    session.begin('V', queries, branch_plan=plan, raster=observation, structural_program_sha256=digest([]))
    values = session.commit(**options({q.event_path('V'): y for q, y in zip(queries, projection['y_values'])}
        if projection is not None else {}))
    program = [{'op': 'curves', 'params': {'curves': {channel: [[x, y] for x, y in zip(indices, values)]}}}] if present else []
    result = session.finish(); result.update(program=program, grammar_sha256=grammar,
        profile='restricted single global curve channel', full_program_legality_checked=False)
    if bridge is not None:
        bridge = copy.deepcopy(bridge); bridge['semantic_calls'] = copy.deepcopy(program)
        result['restored_original_calls'] = restore_integer_observations(bridge, schema, original_program_sha256=original_sha)
        if digest(teacher_calls) != original_sha: raise RuntimeError('teacher original changed')
    return result
