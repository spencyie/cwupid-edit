"""Reversible parsed-source bridge to mathematical integer events.

Core §18.2 and adopted gate 2: original values, types and masks are preserved.
JSON-schema integers can be integral floats. Their literal representation is
side information, not another learned event or independent probability atom.
This is not a complete S/T/G/V grammar compiler or raw JSON byte serializer.
"""
import copy
import math
from action_units_v2 import digest
from policy_tools_v4.validation import validate
from .audit_support import resolve

VERSION = 'original-integer-event-transport/1'


def encode_integer_observations(calls, schema):
    """Copy all fields, projecting only schema-integer floats; never mutate input."""
    validate({'calls': calls}, schema)
    original_sha = digest(calls)
    semantic = copy.deepcopy(calls)
    representations = []

    def walk(value, definition, path):
        definition = resolve(value, definition, schema)
        if definition.get('type') == 'integer':
            if type(value) is int:
                return value
            if type(value) is not float or not math.isfinite(value) or not value.is_integer():
                raise ValueError('literal integer or exactly integral finite binary64 required')
            representations.append({'path': path, 'binary64_hex': value.hex()})
            return int(value)
        if type(value) is dict:
            properties = definition.get('properties', {})
            if any(key not in properties for key in value):
                raise ValueError('unknown original field cannot be dropped')
            return {key: walk(child, properties[key], path+[key]) for key, child in value.items()}
        if type(value) is list:
            prefix = definition.get('prefixItems', [])
            return [walk(child, prefix[i] if i < len(prefix) else definition['items'], path+[i])
                for i, child in enumerate(value)]
        return value

    semantic = [walk(call, schema['$defs']['call'], [i]) for i, call in enumerate(semantic)]
    validate({'calls': semantic}, schema)
    if digest(calls) != original_sha:
        raise RuntimeError('source changed during read-only projection')
    body = {'schema': VERSION, 'schema_sha256': digest(schema), 'original_program_sha256': original_sha,
        'semantic_calls': semantic, 'integer_float_representations': representations}
    return {**body, 'transport_sha256': digest(body)}


def restore_integer_observations(packet, schema, *, original_program_sha256):
    """Restore a parsed program with exact binary64/type against its source hash.

    The expected source hash comes from the bound original, not this receipt.
    Content hashes detect accidental mismatch; they are not authentication.
    """
    fields = {'schema', 'schema_sha256', 'original_program_sha256', 'semantic_calls',
        'integer_float_representations', 'transport_sha256'}
    if type(packet) is not dict or set(packet) != fields:
        raise ValueError('complete exact transport packet required')
    body = {k: v for k, v in packet.items() if k != 'transport_sha256'}
    if (packet['transport_sha256'] != digest(body) or packet['schema'] != VERSION
            or packet['schema_sha256'] != digest(schema)
            or packet['original_program_sha256'] != original_program_sha256):
        raise ValueError('source/schema/transport identity differs')
    restored = copy.deepcopy(packet['semantic_calls'])
    seen = set()
    for entry in packet['integer_float_representations']:
        if type(entry) is not dict or set(entry) != {'path', 'binary64_hex'}:
            raise ValueError('exact float representation entry required')
        path = entry['path']
        if (type(path) is not list or not path
                or any(type(key) not in (int, str) for key in path)
                or any(type(key) is int and key < 0 for key in path)):
            raise ValueError('literal nonnegative indices/string keys required')
        key = tuple(path)
        if key in seen: raise ValueError('duplicate representation path')
        seen.add(key)
        parent = restored
        try:
            for token in path[:-1]: parent = parent[token]
            current = parent[path[-1]]
            raw = entry['binary64_hex']
            if type(raw) is not str: raise ValueError('binary64 hex string required')
            value = float.fromhex(raw)
            if (not math.isfinite(value) or not value.is_integer() or type(current) is not int
                    or int(value) != current or value.hex() != raw):
                raise ValueError('representation does not encode exactly this integer')
            parent[path[-1]] = value
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError('representation path does not exist') from error
    if digest(restored) != original_program_sha256:
        raise ValueError('restored original hash differs')
    # Re-encoding also rejects sidecars at non-integer schema fields, float
    # semantic aliases, omitted/extra entries and reordered path tapes.
    if digest(encode_integer_observations(restored, schema)) != digest(packet):
        raise ValueError('transport is not the canonical schema-derived projection')
    return restored
