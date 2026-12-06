"""Round13 §§2–3: lossless S/T1–T4 node and G record layout.

This is a layout, not a probability law, sampler or complete neural grammar.
Omitted optional fields stay omitted; no default/omission policy is adopted.
"""
import copy
from dataclasses import asdict
from action_units_v2 import digest
from policy_decoder_v1.core import QueryKey
from policy_masks_v3 import MAX_DEPTH, MAX_MASKS, MAX_POINTS, point_count
from policy_masks_v3 import validate as validate_runtime
from policy_probability_v1.audit_support import resolve
from policy_tools_v4.validation import validate

VERSION = 'reversible-mask-tree-stage-layout/1'
MARKER = '__geometry_event__'


def encode_mask_layout(spec, schema, *, mask_slot):
    """Map every present original field to structure or an indexed G event.

    Boolean dab erase belongs to its indexed geometry record. Node inversion is
    retained in the S/T descriptor. These locations carry no learned probability.
    Luminance queries explicitly require an ordered conditional law, not four
    independent normals. The caller still owes whole-program caps/bytes/slots.
    """
    if type(mask_slot) is not int or not 0 <= mask_slot < MAX_MASKS:
        raise ValueError('one exact declared mask slot required')
    before = digest(spec)
    validate(spec, schema['$defs']['mask0'], schema)
    validate_runtime(spec)  # Check native semantic constraints, discard normalization.
    if point_count(spec) > MAX_POINTS: raise ValueError('mask exceeds actual physical point cap')
    nodes = []; queries = []

    def visit(value, definition, path, tree_path, field, record, component, ordered_parent=None):
        definition = resolve(value, definition, schema)
        if definition.get('type') == 'number' or definition.get('type') == 'boolean' and field == 'erase':
            if not field: raise ValueError('geometry scalar has no field identity')
            field_identity = ('dab_' if 'dabs' in path else '')+field
            head = 'mask_'+current_kind[0]+'_'+field_identity
            key = asdict(QueryKey(head, 'mask', mask_slot, tree_path=tree_path, record_index=record, component_index=component))
            key['tree_path'] = list(key['tree_path'])
            support = ({'kind': 'boolean'} if definition['type'] == 'boolean' else
                {'kind': 'bounded_number', 'low': definition['minimum'], 'high': definition['maximum']})
            entry = {'stage': 'G', 'query': key, 'json_path': list(path), 'value': copy.deepcopy(value), 'support': support}
            if current_kind[0] == 'luminance' and field == 'range':
                entry['constraint'] = {'kind': 'nondecreasing_conditional_censoring', 'previous_query_index': ordered_parent,
                    'first_lower': 0, 'upper': 1, 'tie_atom': True, 'collapsed_interval': 'forced_unscored'}
            index = len(queries); queries.append(entry); return {MARKER: index}
        if type(value) is list:
            result = []; previous = None
            fixed = definition.get('minItems') == definition.get('maxItems') and definition.get('maxItems', 5) <= 4
            for i, item in enumerate(value):
                item_def = definition.get('prefixItems', [])[i] if i < len(definition.get('prefixItems', [])) else definition['items']
                result.append(visit(item, item_def, path+(i,), tree_path, field, record if fixed else i, i if fixed else component, previous))
                if current_kind[0] == 'luminance' and field == 'range': previous = len(queries)-1
            return result
        if type(value) is dict:
            properties = definition['properties']
            return {k: visit(v, properties[k], path+(k,), tree_path, k if k != 'spec' else field, record, component)
                for k, v in value.items()}
        if definition.get('type') == 'boolean' or 'const' in definition or 'enum' in definition:
            return copy.deepcopy(value)
        raise ValueError('unmapped present mask field; no silent dropping')

    # Recursion is confined to actual combine children. Other arrays only index
    # physical records/components, so a 1024-dab brush never consumes T levels.
    def node(value, depth, tree_path, path, incoming_mode=None):
        if depth > MAX_DEPTH: raise ValueError('actual combine depth exceeded')
        definition = resolve(value, schema['$defs']['mask'+str(depth)], schema)
        # resolve() can return the shared mask_atoms oneOf through another ref.
        kind = value['kind']; count_field = {'combine': 'components', 'brush': 'dabs', 'polygon': 'points'}.get(kind)
        descriptor = {'mask_slot': mask_slot, 'tree_path': list(tree_path), 'stage': 'S' if depth == 0 else 'T'+str(depth),
            'kind': kind, 'present_fields': sorted(value), 'incoming_mode': incoming_mode,
            'record_count': len(value[count_field]) if count_field else None,
            'physical_points_here': 0 if kind == 'combine' else point_count(value),
            'inversion': {'present': 'invert' in value, 'value': value.get('invert')},
            'color_source': ('point' if 'point' in value else 'rgb') if kind == 'color' else None}
        nodes.append(descriptor)
        result = {}
        for field, item in value.items():
            if field == 'components':
                result[field] = [{'mode': child['mode'], 'spec': node(child['spec'], depth+1,
                    tree_path+(i,), path+('components', i, 'spec'), child['mode'])} for i, child in enumerate(item)]
            else:
                current_kind[0] = kind
                result[field] = visit(item, definition['properties'][field], path+(field,), tree_path, field, 0, 0)
        return result

    current_kind = [None]
    template = node(spec, 0, (), ())
    # Stable schema-field traversal gives the same event addresses independent
    # of JSON object insertion order. Values and omitted fields are untouched.
    def query_order(pair):
        q = pair[1]['query']
        return (q['tree_path'], q['head'], q['record_index'], q['component_index'])
    indexed = sorted(enumerate(queries), key=query_order)
    remap = {old: new for new, (old, entry) in enumerate(indexed)}
    canonical_queries = [copy.deepcopy(entry) for old, entry in indexed]
    for entry in canonical_queries:
        if 'constraint' in entry and entry['constraint']['previous_query_index'] is not None:
            entry['constraint']['previous_query_index'] = remap[entry['constraint']['previous_query_index']]
    if len({digest(entry['query']) for entry in canonical_queries}) != len(canonical_queries):
        raise ValueError('distinct original fields collided at one G query address')
    def renumber(value):
        if type(value) is dict:
            if set(value) == {MARKER}: return {MARKER: remap[value[MARKER]]}
            return {k: renumber(v) for k, v in value.items()}
        if type(value) is list: return [renumber(v) for v in value]
        return value
    # Nodes are sorted by actual breadth/depth, preserving incoming edge order.
    nodes.sort(key=lambda item: (len(item['tree_path']), item['tree_path']))
    body = {'schema': VERSION, 'schema_sha256': digest(schema), 'mask_slot': mask_slot,
        'original_spec_sha256': before, 'template': renumber(template), 'nodes': nodes,
        'queries': canonical_queries, 'physical_points': point_count(spec),
        'probability_law_implemented': False, 'optional_omissions': 'preserved literally; learned law unresolved'}
    if digest(spec) != before: raise RuntimeError('original mask changed during layout')
    return {**body, 'projection_sha256': digest(body)}


def restore_mask_layout(packet, schema, *, original_spec_sha256):
    fields = {'schema', 'schema_sha256', 'mask_slot', 'original_spec_sha256', 'template', 'nodes', 'queries',
        'physical_points', 'probability_law_implemented', 'optional_omissions', 'projection_sha256'}
    if type(packet) is not dict or set(packet) != fields: raise ValueError('complete exact mask-stage layout required')
    body = {k: v for k, v in packet.items() if k != 'projection_sha256'}
    if (packet['schema'] != VERSION or packet['schema_sha256'] != digest(schema)
            or packet['original_spec_sha256'] != original_spec_sha256 or packet['projection_sha256'] != digest(body)):
        raise ValueError('source/schema/layout identity differs')
    queries = packet['queries']; used = set()
    def fill(value, path):
        if type(value) is dict:
            if set(value) == {MARKER}:
                index = value[MARKER]
                if type(index) is not int or not 0 <= index < len(queries) or index in used:
                    raise ValueError('geometry event missing, repeated or out of bounds')
                entry = queries[index]
                if entry['stage'] != 'G' or entry['json_path'] != list(path): raise ValueError('geometry event address differs')
                used.add(index); return copy.deepcopy(entry['value'])
            return {k: fill(v, path+(k,)) for k, v in value.items()}
        if type(value) is list: return [fill(v, path+(i,)) for i, v in enumerate(value)]
        return copy.deepcopy(value)
    restored = fill(packet['template'], ())
    if used != set(range(len(queries))) or digest(restored) != original_spec_sha256:
        raise ValueError('original mask hash or complete geometry event set differs')
    if digest(encode_mask_layout(restored, schema, mask_slot=packet['mask_slot'])) != digest(packet):
        raise ValueError('layout is not the canonical reversible mask projection')
    return restored
