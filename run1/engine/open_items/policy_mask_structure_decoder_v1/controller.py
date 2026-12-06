"""Node-conditioned S/T neural mechanics; adopted Round13 sections2--4.

This explicit qualification profile shares a node's dab-field head parameters
over its records. Each actual record still has a separate scored event. It is
not a qualification of record-conditioned neural heads or the complete policy.
"""
import copy
from dataclasses import asdict
import hashlib
import os
from pathlib import Path

import torch
from action_units_v2 import digest
from action_units_v2.contract import require_sha
from policy_decoder_v1 import (DecoderConfig, MemoryBank, OperationSpec,
                               PrefixDecision, QueryKey, SharedDecoder)
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_mask_structure_events_v1 import StructureRegistry, project_structure
from policy_mask_structure_events_v1.structure import STAGES
from policy_masks_v3 import MAX_MASKS, MAX_POINTS, MAX_DEPTH
from policy_probability_v1 import TraceSession, completion_bound

VERSION = 'node-conditioned-native-mask-structure-decoder/1'


class StructureDecoderHeld(ValueError):
    pass


def _code():
    import policy_mask_structure_events_v1.structure as structure
    return {'structure_arithmetic': hashlib.sha256(Path(structure.__file__).read_bytes()).hexdigest(),
            **{name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ('__init__.py', 'controller.py')}}


def structure_config(schema, *, memory_width, memory_layers, width, layers,
                     attention_heads, feedforward_width):
    registry = StructureRegistry(schema)
    return DecoderConfig(memory_width, memory_layers, width, layers, attention_heads,
                         feedforward_width, (OperationSpec('mask', True, True),),
                         tuple(registry.heads[n] for n in sorted(registry.heads))).checked()


def resource_bounds(schema):
    """Conservative full-native-domain preflight, independent of current targets.

    A fitting preceding checkpoint admits at most1024 unresolved next nodes.
    There are at most16 roots and four further levels. Six structural events
    per node plus1024 leaf-dab events bound every complete/stopped prefix.
    These are count/storage allowances, not measured full-decoder GPU capacity.
    """
    registry = StructureRegistry(schema)
    heads = max(sum(stage in h.stages and name != 'mask_count'
                    for name, h in registry.heads.items()) for stage in STAGES)
    return {'max_stage_queries': max(1 + MAX_MASKS * heads, MAX_POINTS * heads),
            'max_prefix_events': 1 + 6 * (MAX_MASKS + MAX_DEPTH * MAX_POINTS) + MAX_POINTS}


def potential_queries(registry, stage, frontier):
    """All possible heads at existing nodes; no current-stage target selection."""
    if type(registry) is not StructureRegistry or stage not in STAGES:
        raise StructureDecoderHeld('actual structural registry and stage required')
    registry.verify()
    depth = STAGES.index(stage)
    if (type(frontier) not in (tuple, list)
            or any(type(slot) is not int or not 0 <= slot < MAX_MASKS
                   or type(path) is not tuple or len(path) != depth
                   or any(type(i) is not int or not 0 <= i < MAX_MASKS for i in path)
                   for slot, path in frontier)
            or len(set(frontier)) != len(frontier)):
        raise StructureDecoderHeld('unique literal current frontier addresses required')
    result = [QueryKey('mask_count', 'mask', -1)] if stage == 'S' else []
    for slot, path in frontier:
        result.extend(QueryKey(name, 'mask', slot, tree_path=path)
                      for name, head in sorted(registry.heads.items())
                      if name != 'mask_count' and stage in head.stages)
    return tuple(result)


def _signature(decoder):
    return (decoder.role, tuple((n, m.training) for n, m in decoder.named_modules()),
            tuple((n, id(p), p.data_ptr(), str(p.device), str(p.dtype), tuple(p.shape),
                   p._version, p.requires_grad) for n, p in decoder.named_parameters()))


def _storage(tensors):
    return sorted({t.untyped_storage().data_ptr() for t in tensors if t.numel()})


def run_structure_decoder(decoder, memory, schema, *, expected_source_sha256,
                          max_stage_queries, max_prefix_events, max_fingerprint_bytes,
                          numerical_profile, teacher_specs=None, generator=None, replay=None):
    require_sha(expected_source_sha256, 'immutable source')
    if type(numerical_profile) is not DecoderNumericalProfile:
        raise StructureDecoderHeld('explicit source-bound numerical profile required')
    numerical_identity = numerical_profile.verify()
    if (type(decoder) is not SharedDecoder or type(memory) is not MemoryBank or decoder.training
            or decoder.role != memory.role or memory.source_sha256 != (expected_source_sha256,)
            or sum(v is not None for v in (teacher_specs, generator, replay)) != 1):
        raise StructureDecoderHeld('one exact own-role source and collection mode required')
    memory.verify()
    if decoder.role == 'reference' and (any(p.requires_grad for p in decoder.parameters())
                                       or any(t.requires_grad for t in memory.hidden_states)):
        raise StructureDecoderHeld('reference parameters and memory must remain independently frozen')
    limits = resource_bounds(schema)
    if any(type(value) is not int or value < limits[name] for name, value in
           (('max_stage_queries', max_stage_queries), ('max_prefix_events', max_prefix_events))):
        raise StructureDecoderHeld('complete native potential-domain bound required before neural/RNG work')
    dims = {k: getattr(decoder.config, k) for k in
            ('memory_width', 'memory_layers', 'width', 'layers', 'attention_heads', 'feedforward_width')}
    if digest(structure_config(schema, **dims).to_dict()) != digest(decoder.config.to_dict()):
        raise StructureDecoderHeld('actual complete native structural head registry differs')
    registry = StructureRegistry(schema)
    original = project_structure(teacher_specs, schema) if teacher_specs is not None else None
    original_sha = digest(teacher_specs) if teacher_specs is not None else None
    observed = {(r['mask_slot'], tuple(r['tree_path'])): r for r in original['nodes']} if original else {}
    code = _code(); signature = _signature(decoder)
    before = decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    storage = {'pid': os.getpid(), 'decoder': _storage(decoder.parameters()),
               'memory': _storage(memory.hidden_states)}
    if replay is not None and decoder.role == 'reference':
        previous = replay['storage_integrity']
        if replay['backbone_component_sha256'] == memory.component_sha256:
            raise StructureDecoderHeld('reference requires its own backbone component')
        if previous['pid'] == os.getpid() and (set(previous['memory']) & set(storage['memory'])
                                             or set(previous['decoder']) & set(storage['decoder'])):
            raise StructureDecoderHeld('same-process reference borrows actor tensor storage')
    condition = {'schema_sha256': digest(schema), 'source_sha256': expected_source_sha256,
                 'context_sha256': memory.context_sha256, 'numerical_profile': numerical_identity,
                 'max_stage_queries': max_stage_queries, 'max_prefix_events': max_prefix_events,
                 'dab_field_parameters': 'one vector per node; separately scored record events',
                 'version': VERSION, 'code': code, 'registry': registry.identity}
    trace = TraceSession(digest(condition), digest({'decoder': before, 'component': memory.component_sha256,
                         'context': memory.context_sha256}), anchor=decoder.query_head.weight.sum()*0,
                         replay=replay['trace'] if replay is not None else None)
    prefixes = []; plans = []; stage_raws = {}; nodes = []; fixed_points = 0
    count = None; complete = True
    frontier = [(slot, ()) for slot in range(MAX_MASKS)]

    for depth, stage in enumerate(STAGES):
        if depth and not frontier:
            break
        queries = potential_queries(registry, stage, frontier)
        if len(queries) > max_stage_queries or len(prefixes) > max_prefix_events:
            raise StructureDecoderHeld('native conservative resource accounting differs')
        numerical_profile.verify(); memory.verify()
        if _signature(decoder) != signature or _code() != code:
            raise StructureDecoderHeld('source/mode/parameter graph drift before structural forward')
        raw_values = decoder(stage, (queries,), memory, prefixes=(tuple(prefixes),))[0]
        if len(raw_values) != len(queries):
            raise StructureDecoderHeld('complete one-pass structural outputs required')
        bank = {}
        for q, raw in zip(queries, raw_values):
            head = registry.heads[q.head]
            if raw.shape != (head.output_width,) or not bool(torch.isfinite(raw).all()):
                raise StructureDecoderHeld('complete finite structural parameters required before stage RNG')
            bank[(q.target_slot, q.tree_path, q.head)] = raw
        stage_raws[stage] = raw_values
        plans.append({'stage': stage, 'queries': [asdict(q) for q in queries],
                      'prior_events': [asdict(p) for p in prefixes]})
        current_prefix = []

        def decide(name, slot=0, path=(), record=0, value=None):
            # Only dab-field DISTRIBUTION PARAMETERS are shared across records.
            # The event address retains each actual record index and likelihood.
            parameter_slot = -1 if name == 'mask_count' else slot
            raw = bank[(parameter_slot, path, name)]
            q = QueryKey(name, 'mask', parameter_slot, tree_path=path, record_index=record)
            result = trace.decision(q.event_path(stage), stage, registry.heads[name].distribution(raw),
                                    generator=generator, teacher_forced=teacher_specs is not None,
                                    observed=value if teacher_specs is not None else None)
            current_prefix.append(PrefixDecision(stage, q, copy.deepcopy(result)))
            return result

        if depth == 0:
            count = decide('mask_count', value=original['mask_count'] if original else None)
            active = frontier[:count]
        else:
            active = frontier
        current = []; following = []
        for slot, path in active:
            target = observed.get((slot, path), {})
            mode = decide('edge_mode', slot, path, value=target.get('incoming_mode')) if depth else None
            kind = decide('leaf_kind' if depth == MAX_DEPTH else 'node_kind', slot, path,
                          value=target.get('kind'))
            source = decide('color_source', slot, path, value=target.get('color_source')) if kind == 'color' else None
            key = kind + '_' + source if source else kind
            optional = decide('fields_' + key, slot, path,
                              value=tuple(k for k in target.get('present_fields', []) if k not in registry.required[key]))
            fields = sorted((*registry.required[key], *optional))
            invert = decide('invert_value', slot, path, value=target.get('inversion', {}).get('value')) if 'invert' in fields else None
            records = decide('count_' + key, slot, path, value=target.get('record_count')) if key in registry.counts else None
            row = {'mask_slot': slot, 'tree_path': list(path), 'stage': stage, 'kind': kind,
                   'present_fields': fields, 'incoming_mode': mode, 'record_count': records,
                   'inversion': {'present': 'invert' in fields, 'value': invert},
                   'color_source': source, 'dab_fields': [] if kind == 'brush' else None}
            current.append(row)
            if kind == 'combine':
                following.extend((slot, path + (i,)) for i in range(records))
            else:
                fixed_points += records if kind in ('brush', 'polygon') else 2 if kind in ('linear', 'radial') else 1
        nodes.extend(current)
        bound = completion_bound({'calls': 128, 'points': MAX_POINTS, 'masks': MAX_MASKS},
                                 operation_calls=0, masks=count, fixed_points=fixed_points,
                                 unresolved=('leaf',)*len(following))
        if not trace.checkpoint(stage, bound):
            prefixes.extend(current_prefix); complete = False
            break
        for row in current:
            if row['kind'] != 'brush':
                continue
            slot = row['mask_slot']; path = tuple(row['tree_path']); target = observed.get((slot, path), {})
            for index in range(row['record_count']):
                optional = decide('dab_fields', slot, path, index,
                                  value=tuple(k for k in target.get('dab_fields', [[]]*row['record_count'])[index]
                                              if k not in registry.dab_required))
                row['dab_fields'].append(sorted((*registry.dab_required, *optional)))
        if any(row['kind'] == 'brush' for row in current):
            trace.checkpoint(stage, bound)
        prefixes.extend(current_prefix)
        frontier = following
    structure = {'mask_count': count, 'nodes': nodes}
    if complete and frontier:
        raise StructureDecoderHeld('depth-four frontier must terminate')
    receipt = trace.finish(); scores = trace.scores()
    if teacher_specs is not None and (digest(teacher_specs) != original_sha
                                     or complete and structure != original):
        raise StructureDecoderHeld('original structure or omissions changed')
    memory.verify(); registry.verify(); numerical_profile.verify()
    after = decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    if before != after or _signature(decoder) != signature or _code() != code:
        raise StructureDecoderHeld('decoder/source/mode changed during structural attempt')
    return {'trace': receipt, 'scores': scores, 'structure': structure, 'condition': condition,
            'plans': plans, 'stage_raws': stage_raws, 'neural_passes': len(plans),
            'terminal': 'complete' if complete else 'stopped', 'literal_prefix': prefixes,
            'storage_integrity': storage, 'backbone_component_sha256': memory.component_sha256,
            'decoder_fingerprint_before': before, 'decoder_fingerprint_after': after,
            'S_T_neural_implemented': True, 'node_conditioned_dab_field_parameters': True,
            'record_conditioned_dab_neural_head': False, 'G_V_implemented': False,
            'whole_action_policy_implemented': False, 'pretrained_model_qualified': False,
            'source_photo_calls': 0, 'training_updates': 0, 'optimizer_steps': 0}
