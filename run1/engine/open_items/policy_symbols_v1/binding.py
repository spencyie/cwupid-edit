"""Original-name sidecars for adopted Round 13 §2's sixteen mask slots.

Core §§3.1,18.2: keep originals intact. Sorting agrees with the actual v9
renderer, including its inherited global-then-sorted-local execution order.
This does not implement query construction or establish native photo parity.
"""
import copy
from action_units_v2 import canonical, digest
from policy_masks_v3 import definitions, MAX_MASKS
from policy_tools_v4.validation import validate

VERSION = 'reversible-mask-symbols/1'
# Round 13 §2 / actual policy_masks_v3: sixteen slots, one byte each. Names
# never enlarge a valid original's payload, even with one-character originals.
ALIASES = tuple(chr(ord('a')+i) for i in range(16))
if MAX_MASKS != len(ALIASES): raise RuntimeError('mask-slot count differs from adopted/runtime contract')


def _symbols(calls, schema):
    validate({'calls': calls}, schema)
    specs, body = definitions(calls)  # Validate ORIGINAL caps/order before any shorter aliases.
    names = sorted(specs)
    seen = set()
    for call in body:
        target = call['params'].get('target')
        if target is not None and (type(target) is not str or target not in specs):
            raise ValueError('target has no explicit original mask definition')
        key = (call['op'], target)
        if key in seen: raise ValueError('duplicate absolute operation/target slot')
        seen.add(key)
    return names


def _rename(calls, mapping):
    result = copy.deepcopy(calls)
    for call in result:
        params = call['params']
        if call['op'] == 'mask': params['name'] = mapping[params['name']]
        elif 'target' in params: params['target'] = mapping[params['target']]
    return result


def encode_mask_symbols(calls, schema):
    """Bind sorted original names to stable slots without changing call order.

    Absence of target remains global. An explicit mask literally named
    'global', 'a', or any other admitted string remains an explicit local mask.
    Unused definitions and every geometry/value field are preserved.
    """
    before = digest(calls)
    names = _symbols(calls, schema)
    mapping = dict(zip(names, ALIASES))
    bound = _rename(calls, mapping)
    _symbols(bound, schema)
    if len(canonical(bound)) > len(canonical(calls)):
        raise RuntimeError('one-byte alias unexpectedly enlarged original payload')
    if digest(calls) != before: raise RuntimeError('original changed during name binding')
    body = {'schema': VERSION, 'schema_sha256': digest(schema), 'original_program_sha256': before,
        'original_names_by_slot': names, 'bound_calls': bound,
        'binding_contract': {'slot_count': len(ALIASES), 'aliases': list(ALIASES),
            'order': 'Python sorted original mask names; same as v9 renderer',
            'global': 'absence of target; never a reserved mask-name string'}}
    return {**body, 'binding_sha256': digest(body)}


def restore_mask_symbols(packet, schema, *, original_program_sha256):
    fields = {'schema', 'schema_sha256', 'original_program_sha256', 'original_names_by_slot',
        'bound_calls', 'binding_contract', 'binding_sha256'}
    if type(packet) is not dict or set(packet) != fields:
        raise ValueError('complete exact mask-symbol packet required')
    body = {k: v for k, v in packet.items() if k != 'binding_sha256'}
    if (packet['binding_sha256'] != digest(body) or packet['schema'] != VERSION
            or packet['schema_sha256'] != digest(schema)
            or packet['original_program_sha256'] != original_program_sha256):
        raise ValueError('original/schema/binding identity differs')
    names = packet['original_names_by_slot']
    if (type(names) is not list or len(names) > len(ALIASES)
            or any(type(name) is not str or not name or len(name) > 64 for name in names)
            or len(set(names)) != len(names) or names != sorted(names)):
        raise ValueError('complete unique sorted original-name table required')
    actual = _symbols(packet['bound_calls'], schema)
    if actual != list(ALIASES[:len(names)]):
        raise ValueError('bound masks do not match the complete slot table')
    restored = _rename(packet['bound_calls'], dict(zip(ALIASES, names)))
    if digest(restored) != original_program_sha256:
        raise ValueError('restored original hash differs')
    if digest(encode_mask_symbols(restored, schema)) != digest(packet):
        raise ValueError('binding is not the canonical reversible original-name projection')
    return restored
