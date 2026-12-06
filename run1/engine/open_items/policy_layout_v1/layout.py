"""Adopted Round 13 §§2–3: original slots and general nonempty subsets.

This is an exact representation/layout, not a complete staged grammar or a
compact neural law for the large subset domains. Original-order sidecars do
not assign learned probabilities to serialization or mask names.
"""
import copy
from dataclasses import dataclass
from action_units_v2 import digest
from policy_masks_v3 import MAX_MASKS
from policy_symbols_v1 import encode_mask_symbols, restore_mask_symbols
from policy_symbols_v1.binding import ALIASES

VERSION = 'reversible-schema-root-slots/1'


@dataclass(frozen=True)
class FieldSetDomain:
    fields: tuple

    def __post_init__(self):
        if (type(self.fields) is not tuple or not self.fields or any(type(v) is not str or not v for v in self.fields)
                or tuple(sorted(set(self.fields))) != self.fields):
            raise ValueError('complete distinct sorted schema field names required')

    @property
    def categories(self): return (1 << len(self.fields))-1

    def encode(self, fields):
        if (type(fields) not in (list, tuple) or not fields or any(type(f) is not str for f in fields)
                or len(set(fields)) != len(fields) or any(f not in self.fields for f in fields)):
            raise ValueError('one complete nonempty legal field set required')
        return sum(1 << self.fields.index(f) for f in fields)-1

    def decode(self, category):
        if type(category) is not int or not 0 <= category < self.categories:
            raise ValueError('exact full-support field-set category required')
        bits = category+1
        return tuple(f for i, f in enumerate(self.fields) if bits & (1 << i))

    def categorical_values(self, *, max_categories):
        if type(max_categories) is not int or max_categories < self.categories:
            raise ValueError('complete subset enumeration exceeds explicit category bound; no top-k/restriction')
        return tuple(self.decode(i) for i in range(self.categories))

    def flat_head_cost(self, width, *, bytes_per_parameter=2):
        if type(width) is not int or width <= 0 or type(bytes_per_parameter) is not int or bytes_per_parameter <= 0:
            raise ValueError('explicit positive width and logical parameter byte size required')
        parameters = (width+1)*self.categories
        return {'fields': len(self.fields), 'categories': self.categories, 'width': width,
            'parameters_with_bias': parameters, 'logical_parameter_bytes': parameters*bytes_per_parameter,
            'bytes_per_parameter': bytes_per_parameter,
            'scope': 'one shared flat categorical head; excludes trunk, other heads, gradients/optimizer/logits and all runtime allocations'}


class SchemaLayout:
    def __init__(self, schema):
        self.schema = copy.deepcopy(schema); self.schema_sha256 = digest(schema)
        alternatives = schema['$defs']['call']['oneOf']
        operations = {}; subsets = {}
        for alternative in alternatives:
            op = alternative['properties']['op']['const']; params = alternative['properties']['params']
            if type(op) is not str or op in operations or params.get('type') != 'object' or params.get('additionalProperties') is not False:
                raise ValueError('unique closed operation alternatives required')
            properties = params['properties']; required = params.get('required', [])
            operations[op] = {'global': 'target' not in required and op != 'mask',
                'local': 'target' in properties or op == 'mask'}
            if 'anyOf' in params:
                clauses = params['anyOf']
                if any(set(c) != {'required'} or type(c['required']) is not list or len(c['required']) != 1 for c in clauses):
                    raise ValueError('unsupported anyOf grammar; do not approximate field-set support')
                fields = tuple(sorted(c['required'][0] for c in clauses))
                if set(fields) != set(properties)-{'target'} or required:
                    raise ValueError('field-set clauses must exactly cover the optional non-target fields')
                subsets[op] = FieldSetDomain(fields)
        if operations.get('mask') != {'global': False, 'local': True}:
            raise ValueError('explicit sixteen local mask slots required')
        slots = [('mask', i) for i in range(MAX_MASKS)]
        for op in sorted(set(operations)-{'mask'}):
            if operations[op]['global']: slots.append((op, -1))
            if operations[op]['local']: slots.extend((op, i) for i in range(MAX_MASKS))
        self.operations = operations; self.subsets = subsets; self.slots = tuple(slots)
        self._indices = {key: i for i, key in enumerate(slots)}
        self._packet = {'schema': VERSION, 'schema_sha256': self.schema_sha256,
            'slots': [list(s) for s in self.slots],
            'operation_domains': copy.deepcopy(operations),
            'subset_domains': {op: {'fields': list(domain.fields), 'categories': domain.categories}
                for op, domain in sorted(subsets.items())},
            'slot_order': 'mask slots first, then lexical operation/global/local; executor order remains separate',
            'global_identity': 'target absent, -1; never a literal name',
            'subset_index': 'sorted schema fields, nonempty bitset minus one; no probability assigned here'}
        self.sha256 = digest(self._packet)

    @property
    def packet(self): return copy.deepcopy(self._packet)

    def verify(self):
        if (digest(self.schema) != self.schema_sha256 or digest(self._packet) != self.sha256
                or tuple(tuple(s) for s in self._packet['slots']) != self.slots
                or self._indices != {key: i for i, key in enumerate(self.slots)}
                or self.operations != self._packet['operation_domains']
                or {op: list(d.fields) for op, d in self.subsets.items()} !=
                    {op: d['fields'] for op, d in self._packet['subset_domains'].items()}):
            raise ValueError('frozen schema or layout changed')

    def call_slot(self, call):
        params = call['params']; op = call['op']
        target = params['name'] if op == 'mask' else params.get('target')
        if target is None: slot = -1
        elif target in ALIASES: slot = ALIASES.index(target)
        else: raise ValueError('root-slot call must already use the reversible mask aliases')
        try: return self._indices[(op, slot)]
        except KeyError as error: raise ValueError('operation/target lies outside its actual schema domain') from error


def encode_program_slots(calls, layout):
    if type(layout) is not SchemaLayout: raise ValueError('actual frozen schema layout required')
    layout.verify(); before = digest(calls)
    symbols = encode_mask_symbols(calls, layout.schema)
    slots = {}; order = []; subsets = []
    for call in symbols['bound_calls']:
        slot = layout.call_slot(call)
        if slot in slots: raise ValueError('absolute slot collision; do not merge operations')
        slots[slot] = copy.deepcopy(call); order.append(slot)
        domain = layout.subsets.get(call['op'])
        if domain:
            selected = tuple(sorted(set(call['params'])-{'target'}))
            category = domain.encode(selected)
            if domain.decode(category) != selected: raise RuntimeError('field-set projection changed support')
            subsets.append({'slot': slot, 'operation': call['op'], 'category': category,
                'fields': list(selected), 'full_legal_categories': domain.categories})
    body = {'schema': VERSION, 'schema_sha256': layout.schema_sha256, 'layout_sha256': layout.sha256,
        'original_program_sha256': before,
        'mask_symbol_metadata': {k: copy.deepcopy(v) for k, v in symbols.items() if k != 'bound_calls'},
        'slots': [{'slot': slot, 'call': slots[slot]} for slot in sorted(slots)],
        'original_slot_order': order, 'field_sets': sorted(subsets, key=lambda s: s['slot'])}
    if digest(calls) != before: raise RuntimeError('original changed during root-slot projection')
    return {**body, 'projection_sha256': digest(body)}


def restore_program_slots(packet, layout, *, original_program_sha256):
    layout.verify()
    fields = {'schema', 'schema_sha256', 'layout_sha256', 'original_program_sha256', 'mask_symbol_metadata',
        'slots', 'original_slot_order', 'field_sets', 'projection_sha256'}
    if type(packet) is not dict or set(packet) != fields: raise ValueError('complete exact root-slot packet required')
    body = {k: v for k, v in packet.items() if k != 'projection_sha256'}
    if (packet['projection_sha256'] != digest(body) or packet['schema'] != VERSION
            or packet['schema_sha256'] != layout.schema_sha256 or packet['layout_sha256'] != layout.sha256
            or packet['original_program_sha256'] != original_program_sha256):
        raise ValueError('original/schema/layout projection identity differs')
    slots = {}; previous = -1
    for item in packet['slots']:
        if (type(item) is not dict or set(item) != {'slot', 'call'} or type(item['slot']) is not int
                or not previous < item['slot'] < len(layout.slots) or layout.call_slot(item['call']) != item['slot']):
            raise ValueError('complete correctly bound distinct ascending slots required')
        previous = item['slot']; slots[previous] = copy.deepcopy(item['call'])
    order = packet['original_slot_order']
    if (type(order) is not list or any(type(i) is not int for i in order) or len(order) != len(slots)
            or len(set(order)) != len(order) or set(order) != set(slots)):
        raise ValueError('complete exact original slot permutation required')
    symbols = copy.deepcopy(packet['mask_symbol_metadata'])
    symbols['bound_calls'] = [slots[i] for i in order]
    restored = restore_mask_symbols(symbols, layout.schema, original_program_sha256=original_program_sha256)
    if digest(encode_program_slots(restored, layout)) != digest(packet):
        raise ValueError('projection is not the canonical reversible original layout')
    return restored
