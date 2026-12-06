"""Adopted Round13 §§2--4 and core §§3.1,18.2: one neural S/T/G/raster/V law.

Scope is all native mask kinds plus the original fifteen numeric operations,
with actual native global/local permissions. Every selected structural/operation
decision is scored by ONE trace. This is an executable development profile,
not full-grammar, pretrained comprehension, campaign or photographic release.
As in the existing S/T subprofile, dab optional-field parameters are shared per
node while every actual record has a distinct scored event. No target value is
used in a current-stage query, prefix, or placeholder scaffold.
"""
import copy
from dataclasses import asdict
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_decoder_v1 import (DecoderConfig, HeadSpec, MemoryBank, OperationSpec,
                               PrefixDecision, QueryKey, SharedDecoder, observe_rasters)
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_global_numeric_profile_v1.controller import OPERATIONS, _fields
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_mask_structure_events_v1 import StructureRegistry, project_structure
from policy_mask_structure_events_v1.structure import STAGES
from policy_mask_structure_decoder_v1.controller import potential_queries, _signature
from policy_masks_v3 import (MAX_MASKS, MAX_POINTS, MAX_DEPTH, MAX_CALLS,
                             MAX_PROGRAM_BYTES, definitions)
from policy_probability_v1 import TraceSession, completion_bound
from policy_probability_v1.integer_transport import (encode_integer_observations,
                                                     restore_integer_observations)
from policy_symbols_v1 import encode_mask_symbols, restore_mask_symbols
from policy_symbols_v1.binding import ALIASES
from policy_tools_v4.validation import validate

VERSION = 'joint-native-mask-fifteen-numeric-editor/1'
LIMITS = {'calls': MAX_CALLS, 'points': MAX_POINTS, 'masks': MAX_MASKS}


class JointEditorHeld(ValueError):
    pass


def _code():
    import policy_decoder_v1.core as core
    import policy_decoder_v1.raster as raster
    import policy_mask_structure_decoder_v1.controller as structure_decoder
    import policy_mask_structure_events_v1.structure as structure
    import policy_mask_geometry_events_v1.geometry as geometry
    import policy_global_numeric_profile_v1.controller as numeric
    import policy_symbols_v1.binding as symbols
    import policy_masks_v3 as masks
    import policy_probability_v1.integer_transport as transport
    import policy_colour_v9.runtime as runtime
    import recipe_renderer
    modules = (core, raster, structure_decoder, structure, geometry, numeric,
               symbols, masks, transport, runtime, recipe_renderer)
    return {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in modules} | {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ('__init__.py', 'controller.py')}


def _slots(schema, masks):
    layout, _, _ = _fields(schema)
    return tuple((op, target) for op in OPERATIONS
                 for target in (*((-1,) if (op, -1) in layout.slots else ()),
                                *(range(masks) if (op, 0) in layout.slots else ())))


def joint_config(schema, *, memory_width, memory_layers, width, layers,
                 attention_heads, feedforward_width):
    """Exact union registry owned by this controller; old guards stay strict."""
    structure = StructureRegistry(schema); geometry = GeometryRegistry(schema)
    layout, values, defaults = _fields(schema)
    heads = [structure.heads[n] for n in sorted(structure.heads)]
    heads.extend(geometry.heads[n] for n in sorted(geometry.heads))
    operations = [OperationSpec('mask', True, True)]
    for op in OPERATIONS:
        operations.append(OperationSpec(op, (op, -1) in layout.slots, (op, 0) in layout.slots))
        heads.extend((HeadSpec(op+'_presence', 'presence', ('S',)),
                      HeadSpec(op+'_fields', 'categorical', ('S',),
                               values=layout.subsets[op].categorical_values(max_categories=16383))))
        heads.extend(HeadSpec(field, 'normal', ('V',), low=spec['minimum'],
                              high=spec['maximum'], defaults=(defaults[op][field],))
                     for field, spec in values[op].items())
    return DecoderConfig(memory_width, memory_layers, width, layers, attention_heads,
                         feedforward_width, tuple(operations), tuple(heads)).checked()


def resource_bounds(schema):
    """Conservative allowances, not GPU-fit claims; all domain bounds pre-RNG."""
    registry = StructureRegistry(schema)
    per_node = max(sum(stage in h.stages and n != 'mask_count'
                       for n, h in registry.heads.items()) for stage in STAGES)
    selection = 2*len(_slots(schema, MAX_MASKS))
    # At a fitting checkpoint, each unresolved subtree requires >=1 point.
    # At most depth*points combine nodes and six G scalars per physical point.
    geometry = (MAX_DEPTH+6)*MAX_POINTS
    structure = 1+6*(MAX_MASKS+MAX_DEPTH*MAX_POINTS)+MAX_POINTS
    return {'max_stage_queries': max(1+MAX_MASKS*per_node+selection,
                                     MAX_POINTS*per_node, geometry),
            'max_prefix_events': structure+selection+geometry}


def project_teacher(calls, schema):
    """Exact whole-program support check; no partial source target substitution."""
    if type(calls) is not list or any(type(c) is not dict or
                                       c.get('op') not in (*OPERATIONS, 'mask') for c in calls):
        raise JointEditorHeld('whole original outside native-mask/fifteen-numeric scope')
    before = digest(calls)
    transport = encode_integer_observations(calls, schema)
    symbols = encode_mask_symbols(transport['semantic_calls'], schema)
    bound = symbols['bound_calls']; specs = {}; selected = {}
    _, field_specs, _ = _fields(schema)
    for call in bound:
        op = call['op']; params = call['params']
        if op == 'mask':
            specs[params['name']] = copy.deepcopy(params['spec']); continue
        target = -1 if 'target' not in params else ALIASES.index(params['target'])
        fields = tuple(sorted(set(params)-{'target'})); key = (op, target)
        if key in selected or not set(fields) <= set(field_specs[op]):
            raise JointEditorHeld('complete unique native numeric operation/field support required')
        selected[key] = {'fields': fields, 'params': copy.deepcopy(params)}
    if set(specs) != set(ALIASES[:len(specs)]) or not set(selected) <= set(_slots(schema, len(specs))):
        raise JointEditorHeld('native target permission or canonical original slots differ')
    ordered = [specs[ALIASES[i]] for i in range(len(specs))]
    if digest(calls) != before:
        raise JointEditorHeld('source original changed during projection')
    return {'transport': transport, 'symbols': symbols, 'calls': copy.deepcopy(bound),
            'specs': ordered, 'selected': selected, 'structure': project_structure(ordered, schema),
            'original_sha256': before}


def structure_scaffolds(structure, schema):
    """Build shape-only private scaffolds from COMMITTED S/T events.

    Numeric midpoints are never model input, output, labels, or renderer calls.
    GeometryRegistry extracts addresses only; G replaces every numeric position
    and dab erase before any public materialization or rasterization.
    """
    registry = StructureRegistry(schema)
    by_address = {(r['mask_slot'], tuple(r['tree_path'])): r for r in structure['nodes']}

    def numeric_shape(definition):
        if definition.get('type') == 'number':
            return (definition['minimum']+definition['maximum'])/2
        if definition.get('type') == 'boolean':
            return False
        if definition.get('type') == 'array' and definition['minItems'] == definition['maxItems']:
            return [numeric_shape(definition['items']) for _ in range(definition['minItems'])]
        raise JointEditorHeld('unmapped private geometry shape; no invented executed controls')

    def build(slot, path):
        row = by_address[(slot, path)]; kind = row['kind']
        key = kind+'_'+row['color_source'] if kind == 'color' else kind
        props = registry.variants[key]['properties']; result = {}
        for field in row['present_fields']:
            if field == 'kind': result[field] = kind
            elif field == 'invert': result[field] = row['inversion']['value']
            elif field == 'components':
                result[field] = [{'mode': by_address[(slot, path+(i,))]['incoming_mode'],
                                  'spec': build(slot, path+(i,))} for i in range(row['record_count'])]
            elif field == 'points':
                result[field] = [numeric_shape(props[field]['items']) for _ in range(row['record_count'])]
            elif field == 'dabs':
                dab_props = props[field]['items']['properties']
                result[field] = [{f: numeric_shape(dab_props[f]) for f in fields}
                                 for fields in row['dab_fields']]
            else: result[field] = numeric_shape(props[field])
        return result
    specs = [build(slot, ()) for slot in range(structure['mask_count'])]
    if project_structure(specs, schema) != structure:
        raise JointEditorHeld('shape-only scaffold differs from actual committed structure')
    return specs


def _restore_teacher(program, projection, schema):
    masks = {c['params']['name']: c for c in program if c['op'] == 'mask'}
    numeric = {(c['op'], c['params'].get('target')): c for c in program if c['op'] != 'mask'}
    ordered = [copy.deepcopy(masks[c['params']['name']] if c['op'] == 'mask' else
                             numeric[(c['op'], c['params'].get('target'))]) for c in projection['calls']]
    symbols = copy.deepcopy(projection['symbols']); symbols['bound_calls'] = ordered
    semantic = restore_mask_symbols(symbols, schema,
                                   original_program_sha256=projection['symbols']['original_program_sha256'])
    transport = copy.deepcopy(projection['transport']); transport['semantic_calls'] = semantic
    return restore_integer_observations(transport, schema,
                                       original_program_sha256=projection['original_sha256'])


def _storage(tensors):
    return sorted({t.untyped_storage().data_ptr() for t in tensors if t.numel()})


def _make_joint_editor_steps():
    # Definition-time closure capture is independent of all later public core
    # class/tuple rebinding. Core imports this engine only inside runtime calls.
    from policy_joint_continuation_v1 import terminal as authority
    authority.function_binding()
    _, _, _, _, _, owning_factory = authority._core_binding()
    validate_owner, engine_entry, engine_ready, engine_accept, engine_boundary = owning_factory()
    def _joint_editor_steps(decoder, memory, renderer, source_rgb, schema, *, numerical_profile,
                            max_stage_queries, max_prefix_events, max_fingerprint_bytes,
                            teacher_calls=None, generator=None, replay=None, _numeric_profile=None,
                            _continuation=None):
        """Execute one complete/stopped attempt; source image is always immutable.

        Complete native program validation precedes returned executability. Program
        bytes can invalidate an attempt deterministically after G or V; its actual
        prefix remains scored, with no descendants, drop, retry, or resampling.
        """
        if _continuation is not None:
            validate_owner(_continuation)
            engine_entry(_continuation, decoder, memory, renderer, source_rgb, schema,
                numerical_profile=numerical_profile, max_stage_queries=max_stage_queries,
                max_prefix_events=max_prefix_events, max_fingerprint_bytes=max_fingerprint_bytes,
                teacher_calls=teacher_calls, generator=generator, replay=replay, _numeric_profile=_numeric_profile)
        if (type(source_rgb) is not np.ndarray or source_rgb.dtype != np.float32 or source_rgb.ndim != 3
                or source_rgb.shape[-1] != 3 or min(source_rgb.shape[:2]) <= 0
                or not np.isfinite(source_rgb).all()):
            raise JointEditorHeld('literal immutable finite float32 RGB required before neural work')
        if (type(decoder) is not SharedDecoder or type(memory) is not MemoryBank or decoder.training
                or decoder.role != memory.role or memory.source_sha256 != (pixel_sha256(source_rgb),)
                or type(numerical_profile) is not DecoderNumericalProfile
                or sum(x is not None for x in (teacher_calls, generator, replay)) != 1):
            raise JointEditorHeld('one exact own-role immutable source and explicit mode/numerical profile required')
        memory.verify(); numerical = numerical_profile.verify()
        if decoder.role == 'reference' and (any(p.requires_grad for p in decoder.parameters())
                                            or any(t.requires_grad for t in memory.hidden_states)):
            raise JointEditorHeld('reference decoder and own-backbone memory must remain frozen')
        # Explicit source-bound development registry seam. The default fifteen-op
        # path retains its exact builders/guards; a new profile supplies only the
        # numerical domain while this engine owns the entire S/T/G/raster/V trace.
        operations = OPERATIONS; slots = _slots; config_builder = joint_config
        projection_builder = project_teacher; bounds_builder = resource_bounds
        value_head = lambda operation, field: field
        value_field = lambda operation, head: head
        fieldset_observed = lambda operation, fields: fields
        fieldset_selected = lambda operation, value: value
        profile_identity = None; profile_methods = None; curve_profile = None; observed_profile = None
        if _numeric_profile is not None:
            # Only this explicitly approved development profile can extend the
            # numerical domain. Lazy import leaves the original default independent.
            from policy_joint_native_editor_v1.controller import NativeJointProfile
            approved_class = NativeJointProfile
            if type(_numeric_profile) is not approved_class:
                from policy_joint_hsl_editor_v1.controller import HSLJointProfile
                approved_class = HSLJointProfile
                if type(_numeric_profile) is not approved_class:
                    from policy_joint_mixed_editor_v1.controller import MixedJointProfile
                    approved_class = MixedJointProfile
                    if type(_numeric_profile) is not approved_class:
                        from policy_joint_curve_editor_v1.controller import CurveJointProfile
                        approved_class = CurveJointProfile
                        if type(_numeric_profile) is not approved_class:
                            from policy_joint_observed_editor_v1.controller import ObservedJointProfile
                            approved_class = ObservedJointProfile
                            if type(_numeric_profile) is not approved_class:
                                raise JointEditorHeld('exact approved numerical profile required')
                            observed_profile = _numeric_profile
                        curve_profile = _numeric_profile
            names = ('verify', 'slots', 'config', 'project_teacher', 'resource_bounds', 'value_head', 'value_field')
            if approved_class is not NativeJointProfile:
                names += ('fieldset_observed', 'fieldset_selected')
            if curve_profile is not None:
                names += ('phase_S_queries', 'phase_S_selection', 'phase_bound', 'phase_G_plan', 'phase_V_plan',
                          'phase_observed', 'phase_validate_V', 'phase_V_law', 'phase_sample_value',
                          'phase_materialize', 'phase_points', 'phase_finish_V')
            if any(getattr(getattr(_numeric_profile, name), '__self__', None) is not _numeric_profile
                   or getattr(getattr(_numeric_profile, name), '__func__', None) is not approved_class.__dict__[name]
                   for name in names):
                raise JointEditorHeld('numeric profile methods must retain their exact approved receiver/functions')
            _numeric_profile.verify(schema)
            if observed_profile is not None and (
                    digest(renderer.identity) != observed_profile.identity['renderer_identity_sha256']
                    or renderer.identity.get('look_catalog_sha256') != observed_profile.identity['catalog_sha256']
                    or digest(getattr(renderer, 'look_catalog', None)) != observed_profile.identity['catalog_sha256']):
                raise JointEditorHeld('actual renderer/catalog differs from bound authenticated look resources before forward/RNG')
            profile_methods = {name: getattr(_numeric_profile, name).__func__ for name in names}
            profile_identity = copy.deepcopy(_numeric_profile.identity)
            operations = _numeric_profile.operations; slots = _numeric_profile.slots
            config_builder = _numeric_profile.config; projection_builder = _numeric_profile.project_teacher
            bounds_builder = _numeric_profile.resource_bounds
            value_head = _numeric_profile.value_head; value_field = _numeric_profile.value_field
            if approved_class is not NativeJointProfile:
                fieldset_observed = _numeric_profile.fieldset_observed
                fieldset_selected = _numeric_profile.fieldset_selected
        required = bounds_builder(schema)
        if any(type(v) is not int or v < required[k] for k, v in
               (('max_stage_queries', max_stage_queries), ('max_prefix_events', max_prefix_events))):
            raise JointEditorHeld('complete conservative domain allowances required before forward/RNG')
        dims = {k: getattr(decoder.config, k) for k in
                ('memory_width', 'memory_layers', 'width', 'layers', 'attention_heads', 'feedforward_width')}
        if digest(decoder.config.to_dict()) != digest(config_builder(schema, **dims).to_dict()):
            raise JointEditorHeld('exact coherent joint registry differs; old controller guards remain unchanged')
        projection = projection_builder(teacher_calls, schema) if teacher_calls is not None else None
        observed = {(r['mask_slot'], tuple(r['tree_path'])): r for r in projection['structure']['nodes']} if projection else {}
        structure_registry = StructureRegistry(schema); geometry_registry = GeometryRegistry(schema)
        source_sha = pixel_sha256(source_rgb); renderer_sha = digest(renderer.identity)
        qualification = copy.deepcopy(getattr(renderer, 'qualification_identity', None))
        if qualification is None:
            raise JointEditorHeld('explicit bounded public-render qualification meter required')
        code = _code(); signature = _signature(decoder)
        before = decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
        storage = {'pid': os.getpid(), 'decoder': _storage(decoder.parameters()),
                   'memory': _storage((*memory.hidden_states, memory.attention_mask))}
        if replay is not None and decoder.role == 'reference':
            previous = replay['storage_integrity']
            if replay['backbone_component_sha256'] == memory.component_sha256 or (
                    previous['pid'] == os.getpid() and
                    (set(previous['decoder']) & set(storage['decoder']) or
                     set(previous['memory']) & set(storage['memory']))):
                raise JointEditorHeld('reference requires independent own-role component and tensor storage')
        condition = {'version': VERSION, 'schema_sha256': digest(schema), 'source_sha256': source_sha,
                     'context_sha256': memory.context_sha256, 'renderer_sha256': renderer_sha,
                     'render_qualification_identity': qualification, 'code': code,
                     'numerical_profile': numerical, 'max_stage_queries': max_stage_queries,
                     'max_prefix_events': max_prefix_events, 'count_limits': LIMITS,
                     'program_byte_limit': MAX_PROGRAM_BYTES, 'numeric_operations': list(operations),
                     'dab_field_parameters': 'one vector per node; independently scored record events',
                     'structural_registry': structure_registry.identity,
                     'geometry_registry': geometry_registry.identity,
                     'canonical_execution_order': 'sorted mask slots, sorted op then global/local target'}
        if profile_identity is not None:
            condition['numeric_profile'] = profile_identity
        trace = TraceSession(digest(condition), digest({'decoder': before, 'component': memory.component_sha256,
                             'context': memory.context_sha256}), anchor=decoder.query_head.weight.sum()*0,
                             replay=replay['trace'] if replay is not None else None)
        prefix = []; plans = []; stage_raws = {}; nodes = []; selected = {}; fixed_points = 0
        mask_count = None; frontier = [(slot, ()) for slot in range(MAX_MASKS)]
        complete = True; program = []; structural = []; geometry_prefix = []; raster = None
        invalid_reason = None; G_queries = V_queries = 0; normalized_program = None
        curve_selections = []; curve_G = {}; curve_V = {}; curve_G_queries = curve_V_queries = 0
        curve_V_context_receipt = None

        def guard():
            if _numeric_profile is not None:
                if (digest(_numeric_profile.identity) != digest(profile_identity)
                        or any(getattr(getattr(_numeric_profile, name), '__self__', None) is not _numeric_profile
                               or getattr(getattr(_numeric_profile, name), '__func__', None) is not fn
                               for name, fn in profile_methods.items())):
                    raise JointEditorHeld('numeric profile identity/callable binding changed')
                _numeric_profile.verify(schema)
                if observed_profile is not None and (
                        digest(renderer.identity) != observed_profile.identity['renderer_identity_sha256']
                        or renderer.identity.get('look_catalog_sha256') != observed_profile.identity['catalog_sha256']
                        or digest(getattr(renderer, 'look_catalog', None)) != observed_profile.identity['catalog_sha256']):
                    raise JointEditorHeld('actual renderer/catalog differs from bound authenticated look resources during attempt')
            memory.verify(); numerical_profile.verify(); structure_registry.verify(); geometry_registry.verify()
            if (signature != _signature(decoder) or code != _code() or pixel_sha256(source_rgb) != source_sha
                    or digest(renderer.identity) != renderer_sha
                    or digest(getattr(renderer, 'qualification_identity', None)) != digest(qualification)):
                raise JointEditorHeld('source/model/memory/numerical/runtime identity drift during attempt')

        def forward(stage, queries, *, raster_value=None):
            guard()
            if len(queries) > max_stage_queries or len(prefix) > max_prefix_events:
                raise JointEditorHeld('actual complete query/prefix domain exceeds registered allowance')
            options = {} if raster_value is None else {'rasters': (raster_value,),
                                                      'structural_program_sha256': (digest(structural),)}
            if _continuation is None:
                values = decoder(stage, (tuple(queries),), memory, prefixes=(tuple(prefix),), **options)[0] if queries else ()
            else:
                ready = engine_ready(_continuation, stage, tuple(queries), tuple(prefix),
                    raster_value=raster_value,
                    structural_program_sha256=digest(structural) if raster_value is not None else None)
                delivery = yield ready
                values = engine_accept(_continuation, ready, delivery)
            guard()
            if len(values) != len(queries) or any(
                    raw.shape != (decoder.config.heads[decoder._heads[q.head]].output_width,)
                    or not bool(torch.isfinite(raw).all()) for q, raw in zip(queries, values)):
                raise JointEditorHeld('complete finite potential head bundle required before stage RNG')
            if queries:
                plans.append({'stage': stage, 'queries': [asdict(q) for q in queries],
                              'prior_events': [asdict(p) for p in prefix]})
            stage_raws[stage] = values
            return values

        def decide(stage, query, raw, value=None, law=None, sampler=None):
            if law is None: law = decoder.config.heads[decoder._heads[query.head]].distribution(raw)
            if sampler is not None and generator is not None:
                # Internally generated guarded quantile; the observed route scores
                # the SAME actual sample/law. This is not an original/owner label.
                sampled = sampler(law, generator)
                result = trace.decision(query.event_path(stage), stage, law, teacher_forced=True, observed=sampled)
            else:
                result = trace.decision(query.event_path(stage), stage, law, generator=generator,
                                        teacher_forced=projection is not None,
                                        observed=value if projection is not None else None)
            return result, PrefixDecision(stage, query, copy.deepcopy(result))

        def count_bound(unresolved=()):
            if curve_profile is not None:
                return curve_profile.phase_bound(selected, curve_selections, curve_G, masks=mask_count,
                    noncurve_points=fixed_points, unresolved=unresolved, limits=LIMITS)
            return completion_bound(LIMITS, operation_calls=len(selected), masks=mask_count,
                                    fixed_points=fixed_points, unresolved=unresolved)

        def curve_query(entry):
            value = copy.deepcopy(entry['query']); value['tree_path'] = tuple(value['tree_path'])
            query = QueryKey(**value)
            if query.operation != 'curves' or query.event_path(entry['stage']) != entry['event_path']:
                raise JointEditorHeld('actual complete curve query descriptor required')
            return query

        for depth, stage in enumerate(STAGES):
            if depth and not frontier: break
            queries = list(potential_queries(structure_registry, stage, frontier))
            if depth == 0:
                queries.extend(QueryKey(op+suffix, op, target) for op, target in slots(schema, MAX_MASKS)
                               for suffix in ('_presence', '_fields'))
                if curve_profile is not None:
                    queries.extend(curve_profile.phase_S_queries(schema, MAX_MASKS))
            raws = yield from forward(stage, queries)
            bank = {(q.operation, q.target_slot, q.tree_path, q.head): raw for q, raw in zip(queries, raws)}
            committed = []

            def choose(name, slot=0, path=(), record=0, value=None, operation='mask'):
                raw = bank[(operation, slot, path, name)]
                q = QueryKey(name, operation, slot, tree_path=path, record_index=record)
                result, decision = decide(stage, q, raw, value)
                committed.append(decision); return result

            if depth == 0:
                mask_count = choose('mask_count', -1, value=projection['structure']['mask_count'] if projection else None)
                for op, slot in slots(schema, mask_count):
                    target = projection['selected'].get((op, slot)) if projection else None
                    present = choose(op+'_presence', slot, value=target is not None, operation=op)
                    if present:
                        fieldset = choose(op+'_fields', slot,
                                          value=fieldset_observed(op, target['fields']) if target else None, operation=op)
                        selected[(op, slot)] = fieldset_selected(op, fieldset)
                if curve_profile is not None:
                    curve_selections = curve_profile.phase_S_selection(selected, projection, choose)
                active = frontier[:mask_count]
            else: active = frontier
            current = []; following = []
            for slot, path in active:
                target = observed.get((slot, path), {})
                mode = choose('edge_mode', slot, path, value=target.get('incoming_mode')) if depth else None
                kind = choose('leaf_kind' if depth == MAX_DEPTH else 'node_kind', slot, path, value=target.get('kind'))
                color = choose('color_source', slot, path, value=target.get('color_source')) if kind == 'color' else None
                key = kind+'_'+color if color else kind
                optional = choose('fields_'+key, slot, path,
                                  value=tuple(k for k in target.get('present_fields', []) if k not in structure_registry.required[key]))
                fields = sorted((*structure_registry.required[key], *optional))
                invert = choose('invert_value', slot, path, value=target.get('inversion', {}).get('value')) if 'invert' in fields else None
                count = choose('count_'+key, slot, path, value=target.get('record_count')) if key in structure_registry.counts else None
                row = {'mask_slot': slot, 'tree_path': list(path), 'stage': stage, 'kind': kind,
                       'present_fields': fields, 'incoming_mode': mode, 'record_count': count,
                       'inversion': {'present': 'invert' in fields, 'value': invert},
                       'color_source': color, 'dab_fields': [] if kind == 'brush' else None}
                current.append(row)
                if kind == 'combine': following.extend((slot, path+(i,)) for i in range(count))
                else: fixed_points += count if kind in ('brush', 'polygon') else 2 if kind in ('linear', 'radial') else 1
            nodes.extend(current)
            bound = count_bound(unresolved=('leaf',)*len(following))
            if not trace.checkpoint(stage, bound):
                prefix.extend(committed); complete = False; break
            for row in current:
                if row['kind'] != 'brush': continue
                slot = row['mask_slot']; path = tuple(row['tree_path']); target = observed.get((slot, path), {})
                for index in range(row['record_count']):
                    optional = choose('dab_fields', slot, path, index,
                                      value=tuple(k for k in target.get('dab_fields', [[]]*row['record_count'])[index]
                                                  if k not in structure_registry.dab_required))
                    row['dab_fields'].append(sorted((*structure_registry.dab_required, *optional)))
            if any(r['kind'] == 'brush' for r in current): trace.checkpoint(stage, bound)
            prefix.extend(committed); frontier = following

        def publish():
            receipt = trace.finish(); scores = trace.scores(); guard()
            after = decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
            if before != after or projection is not None and digest(teacher_calls) != projection['original_sha256']:
                raise JointEditorHeld('model bytes or original source changed during complete action trace')
            restored = _restore_teacher(program, projection, schema) if projection and complete and invalid_reason is None else None
            if restored is not None and digest(restored) != projection['original_sha256']:
                raise JointEditorHeld('exact original restoration differs')
            result = {'trace': receipt, 'scores': scores, 'program': program if complete and invalid_reason is None else None,
                    'restored_original_calls': restored, 'structure': structure, 'selected': selected,
                    'normalized_execution_program': normalized_program if invalid_reason is None else None,
                    'terminal': 'stopped' if not complete else 'invalid' if invalid_reason else 'complete',
                    'invalid_reason': invalid_reason, 'executable': complete and invalid_reason is None,
                    'condition': condition, 'plans': plans, 'stage_raws': stage_raws,
                    'literal_prefix': prefix, 'G_queries': G_queries, 'V_queries': V_queries,
                    'neural_passes': len(plans), 'physical_points': fixed_points+(curve_profile.phase_points(curve_G) if curve_profile is not None else 0),
                    'sampled_structural_program': structural if complete and invalid_reason is None else None,
                    'raster_observation': raster.body if raster is not None else None,
                    'structural_render_invocations': int(raster is not None),
                    'storage_integrity': storage, 'backbone_component_sha256': memory.component_sha256,
                    'decoder_fingerprint_before': before, 'decoder_fingerprint_after': after,
                    'whole_action_policy_implemented_within_declared_scope': True,
                    'S_T_selection_G_V_probability_implemented': True,
                    'dab_fields_parameterization': 'node-shared; separate scored record events',
                    'record_conditioned_dab_neural_head': False,
                    'full_neural_grammar_qualified': False, 'pretrained_model_qualified': False,
                    'full_program_legality_checked_within_declared_scope': complete and invalid_reason is None,
                    'training_updates': 0, 'optimizer_steps': 0, 'production_labels': 0,
                    'source_photo_calls': 0}
            if curve_profile is not None:
                result.update(curve_selections=copy.deepcopy(curve_selections), curve_G=copy.deepcopy(curve_G),
                              curve_V=copy.deepcopy(curve_V), curve_G_queries=curve_G_queries, curve_V_queries=curve_V_queries,
                              curve_V_context_receipt=copy.deepcopy(curve_V_context_receipt))
            return result

        structure = {'mask_count': mask_count, 'nodes': nodes}
        if complete:
            if frontier: raise JointEditorHeld('complete depth-four frontier must terminate')
            if projection is not None and structure != projection['structure']:
                raise JointEditorHeld('teacher structure/types/omissions changed')
            scaffolds = structure_scaffolds(structure, schema)
            prepared = [geometry_registry.prepare(spec, mask_slot=i) for i, spec in enumerate(scaffolds)]
            teacher_geometry = [geometry_registry.prepare(spec, mask_slot=i) for i, spec in enumerate(projection['specs'])] if projection else []
            entries = [(slot, index, e) for slot, events in enumerate(prepared)
                       for index, e in enumerate(events.packet['queries'])]
            gqueries = []
            for _, _, entry in entries:
                q = copy.deepcopy(entry['query']); q['tree_path'] = tuple(q['tree_path']); gqueries.append(QueryKey(**q))
            curve_g_plan = curve_profile.phase_G_plan(curve_selections) if curve_profile is not None else []
            mask_G_queries = len(gqueries); curve_G_queries = len(curve_g_plan)
            gqueries.extend(curve_query(entry) for entry in curve_g_plan)
            G_queries = len(gqueries); graws = yield from forward('G', gqueries)
            curve_prefix = []
            for entry, query, raw in zip(curve_g_plan, gqueries[mask_G_queries:], graws[mask_G_queries:]):
                value, decision = decide('G', query, raw, curve_profile.phase_observed(projection, 'G', entry))
                curve_G[entry['event_path']] = value; curve_prefix.append(decision)
                # Retain full2..64 law: actual vector +2for every remaining channel.
                # No later draw, geometry materialization, raster or V after a stop.
                if not trace.checkpoint('G', count_bound()):
                    prefix.extend(curve_prefix); complete = False
                    return publish()
            prefix.extend(curve_prefix)
            values = [[] for _ in prepared]
            for (slot, index, entry), query, raw in zip(entries, gqueries[:mask_G_queries], graws[:mask_G_queries]):
                expected = teacher_geometry[slot].packet['queries'][index] if projection else None
                if expected is not None and expected['query'] != entry['query']:
                    raise JointEditorHeld('original geometry address differs from sampled structure')
                value, decision = decide('G', query, raw, expected['value'] if expected else None,
                                         law=prepared[slot].distribution(index, raw, prior_values=values[slot]))
                values[slot].append(value); geometry_prefix.append(decision)
            if entries:
                if not trace.checkpoint('G', count_bound()):
                    raise JointEditorHeld('committed structure cannot gain physical points during G')
            actual_specs = [events.materialize(v) for events, v in zip(prepared, values)]
            structural = [{'op': 'mask', 'params': {'name': ALIASES[i], 'spec': spec}}
                          for i, spec in enumerate(actual_specs)]
            prefix.extend(geometry_prefix)
            try: definitions(structural)
            except ValueError as error: invalid_reason = 'structural_native_validation: '+str(error)
            if invalid_reason is None:
                numeric_selected = {key: fields for key, fields in selected.items()
                                    if curve_profile is None or key[0] != 'curves'}
                vqueries = tuple(QueryKey(value_head(op, field), op, target)
                                 for (op, target), fields in sorted(numeric_selected.items()) for field in fields)
                numeric_V_queries = len(vqueries)
                curve_v_plan = curve_profile.phase_V_plan(curve_selections, curve_G) if curve_profile is not None else []
                curve_V_queries = len(curve_v_plan)
                # Parallel collection order does not define scalar split/y order.
                curve_collection = sorted(curve_v_plan, key=lambda e: (e['target_slot'], e['query']['head'],
                    e['query']['component_index'], e['query']['record_index']))
                vqueries += tuple(curve_query(entry) for entry in curve_collection)
                V_queries = len(vqueries)
                if _continuation is not None:
                    native_request = engine_boundary(_continuation, tuple(prefix), trace,
                        structural_program=structural, queries=tuple(vqueries),
                        expected_renderer_sha256=renderer_sha)
                    native_permission = yield native_request
                    engine_accept(_continuation, native_request, native_permission)
                if vqueries:
                    guard()
                    raster = observe_rasters(renderer, source_rgb, structural, expected_renderer_sha256=renderer_sha)
                    guard()
                vraws = yield from forward('V', vqueries, raster_value=raster)
                curve_raws = {entry['event_path']: raw for entry, raw in zip(curve_collection, vraws[numeric_V_queries:])}
                collection_guard = curve_profile.phase_validate_V(curve_v_plan, curve_raws,
                    selections=curve_selections, g_values=curve_G) if curve_v_plan else None
                params = {(op, target): ({} if target == -1 else {'target': ALIASES[target]}) for op, target in numeric_selected}
                for query, raw in zip(vqueries[:numeric_V_queries], vraws[:numeric_V_queries]):
                    expected = projection['selected'][(query.operation, query.target_slot)]['params'][value_field(query.operation, query.head)] if projection else None
                    value, _ = decide('V', query, raw, expected)
                    params[(query.operation, query.target_slot)][value_field(query.operation, query.head)] = value
                for entry in curve_v_plan:
                    collection_guard.verify()
                    raw = curve_raws[entry['event_path']]
                    law = curve_profile.phase_V_law(entry, raw, selections=curve_selections,
                                                    g_values=curve_G, previous_values=curve_V, context=collection_guard)
                    value, _ = decide('V', curve_query(entry), raw,
                        curve_profile.phase_observed(projection, 'V', entry), law=law,
                        sampler=curve_profile.phase_sample_value)
                    curve_V[entry['event_path']] = value
                if collection_guard is not None:
                    curve_V_context_receipt = curve_profile.phase_finish_V(collection_guard, curve_V)
                try:
                    calls = {key: {'op': key[0], 'params': params[key]} for key in params}
                    if curve_profile is not None:
                        for call in curve_profile.phase_materialize(curve_selections, curve_G, curve_V):
                            target = -1 if 'target' not in call['params'] else ALIASES.index(call['params']['target'])
                            key = (call['op'], target)
                            if key in calls: raise JointEditorHeld('curve/native materialization slot collision')
                            calls[key] = call
                    program = structural+[calls[key] for key in sorted(calls)]
                    validate({'calls': program}, schema); definitions(program)
                    # Actual native normalizer performs the remaining cross-field
                    # and post-expansion byte checks, without generating pixels.
                    # Its expanded execution readback is distinct from the exact
                    # literal policy action whose omissions/values are scored.
                    normalized_program = renderer.normalize(copy.deepcopy(program))
                except ValueError as error: invalid_reason = 'complete_native_validation: '+str(error)
        return publish()

    return _joint_editor_steps


_joint_editor_steps = _make_joint_editor_steps()



def run_joint_editor(decoder, memory, renderer, source_rgb, schema, *, numerical_profile,
                     max_stage_queries, max_prefix_events, max_fingerprint_bytes,
                     teacher_calls=None, generator=None, replay=None, _numeric_profile=None):
    """Synchronous drive of the single owning scalar-law body; no public yield."""
    steps = _joint_editor_steps(decoder, memory, renderer, source_rgb, schema,
        numerical_profile=numerical_profile, max_stage_queries=max_stage_queries,
        max_prefix_events=max_prefix_events, max_fingerprint_bytes=max_fingerprint_bytes,
        teacher_calls=teacher_calls, generator=generator, replay=replay, _numeric_profile=_numeric_profile)
    try:
        next(steps)
    except StopIteration as done:
        return done.value
    else:
        raise JointEditorHeld('synchronous owning body must not publish continuation work')
    finally:
        steps.close()
