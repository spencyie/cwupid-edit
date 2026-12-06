"""Lossless readable tables after the unchanged state-DAG candidate.

Adopted design Architecture/runtime and remaining gates2–3 require exact
original state and masks. No precision, field presence or order is discarded.
This different visible syntax is an UNACTIVATED candidate, not a qualified
model context, cap extension, prompt, training admission or deployment.
"""
import copy
import hashlib
from pathlib import Path

from action_units_v2 import canonical, digest
from policy_state_codec_candidate_v1 import encode_state as encode_dag
from policy_state_codec_candidate_v1 import decode_state as decode_dag
from policy_state_codec_candidate_v1 import CodecHeld

VERSION = 'lossless-readable-state-tables-candidate/1'
TABLE = '$state_table'
LITERAL = '$state_table_literal'


class TableHeld(ValueError):
    pass


def _code():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('__init__.py', 'codec.py')}


def _bounded_json(value, *, max_bytes, max_nodes, max_depth):
    if any(type(v) is not int or v <= 0 for v in (max_bytes, max_nodes, max_depth)):
        raise TableHeld('literal positive JSON bounds required')
    stack = [(value, 0)]
    count = 0
    while stack:
        item, depth = stack.pop()
        count += 1
        if count > max_nodes or depth > max_depth:
            raise TableHeld('encoded JSON exceeds node/depth bounds')
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise TableHeld('exact string JSON keys required')
            stack.extend((child, depth + 1) for child in item.values())
        elif type(item) is list:
            stack.extend((child, depth + 1) for child in item)
        elif item is not None and type(item) not in (str, bool, int, float):
            raise TableHeld('exact JSON types required')
    try:
        raw = canonical(value)
    except (TypeError, ValueError, OverflowError, UnicodeError) as error:
        raise TableHeld('finite canonical JSON required') from error
    if len(raw) > max_bytes:
        raise TableHeld('complete encoded JSON exceeds byte bound')
    return raw


def _pack(value, min_rows):
    if type(value) is dict:
        fields = {key: _pack(value[key], min_rows) for key in sorted(value)}
        if set(fields) in ({TABLE}, {LITERAL}):
            return {LITERAL: [[key, child] for key, child in fields.items()]}
        return fields
    if type(value) is not list:
        return copy.deepcopy(value)
    ordinary = [_pack(child, min_rows) for child in value]
    # Field absence is part of the record type. Never fill missing columns.
    if len(value) < min_rows or not all(type(row) is dict for row in value):
        return ordinary
    keys = sorted(value[0])
    if not keys or any(sorted(row) != keys for row in value):
        return ordinary
    constants = {}
    columns = {}
    for key in keys:
        encoded = [canonical(row[key]) for row in value]
        if all(raw == encoded[0] for raw in encoded):
            constants[key] = _pack(value[0][key], min_rows)
        else:
            columns[key] = [_pack(row[key], min_rows) for row in value]
    table = {TABLE: {'count': len(value), 'constant': constants, 'columns': columns}}
    # A deterministic byte comparison only; no labels, model outcome or fitting.
    return table if len(canonical(table)) < len(canonical(ordinary)) else ordinary


def _unpack(value, *, max_bytes, max_nodes, max_depth):
    def checked(result, nodes, size, height, depth):
        if nodes > max_nodes or size > max_bytes or depth + height > max_depth:
            raise TableHeld('complete table expansion exceeds DAG bounds')
        return result, nodes, size, height

    def visit(item, depth=0):
        if depth > max_depth:
            raise TableHeld('expanded DAG depth exceeds bound')
        if type(item) is dict and set(item) == {TABLE}:
            spec = item[TABLE]
            if type(spec) is not dict or set(spec) != {'count', 'constant', 'columns'}:
                raise TableHeld('complete exact table required')
            count, const, cols = spec['count'], spec['constant'], spec['columns']
            if (type(count) is not int or not 0 < count <= max_nodes
                    or type(const) is not dict or type(cols) is not dict
                    or set(const) & set(cols) or not (set(const) | set(cols))
                    or any(type(key) is not str for key in [*const, *cols])
                    or any(type(col) is not list or len(col) != count for col in cols.values())):
                raise TableHeld('literal count, disjoint keys and complete columns required')
            # Check a necessary count before visiting or allocating output rows.
            if 1 + count * (1 + len(const) + len(cols)) > max_nodes:
                raise TableHeld('table dimensions exceed expanded node bound')
            keys = sorted([*const, *cols])
            nodes = 1 + count
            per_row_keys = sum(len(canonical(key)) + 1 for key in keys) + len(keys) - 1
            size = 2 + count - 1 + count * (2 + per_row_keys)
            height = 2
            checked(None, nodes, size, height, depth)
            fixed, varying = {}, {}
            # Charge every child's replicated contribution before retaining the
            # next child. A comprehension could accumulate many individually
            # bounded expansions before discovering an oversized parent table.
            for key, child in const.items():
                info = visit(child, depth + 2)
                nodes += count * info[1]
                size += count * info[2]
                height = max(height, 2 + info[3])
                checked(None, nodes, size, height, depth)
                fixed[key] = info
            for key, column in cols.items():
                varying[key] = []
                for child in column:
                    info = visit(child, depth + 2)
                    nodes += info[1]
                    size += info[2]
                    height = max(height, 2 + info[3])
                    checked(None, nodes, size, height, depth)
                    varying[key].append(info)
            checked(None, nodes, size, height, depth)
            # All expansion sizes are checked before replicating constant cells.
            rows = [{key: copy.deepcopy(fixed[key][0] if key in fixed else varying[key][i][0])
                     for key in keys} for i in range(count)]
            return rows, nodes, size, height
        if type(item) is dict:
            if set(item) == {LITERAL}:
                fields = item[LITERAL]
                if (type(fields) is not list
                        or any(type(row) is not list or len(row) != 2 or type(row[0]) is not str for row in fields)
                        or len({row[0] for row in fields}) != len(fields)):
                    raise TableHeld('unique literal key/value pairs required')
            else:
                fields = list(item.items())
            result, nodes, size, height = {}, 1, 2, 0
            for i, (key, child) in enumerate(fields):
                restored, n, b, h = visit(child, depth + 1)
                nodes += n
                size += len(canonical(key)) + 1 + b + int(i > 0)
                height = max(height, h + 1)
                checked(None, nodes, size, height, depth)
                result[key] = restored
            return result, nodes, size, height
        if type(item) is list:
            result, nodes, size, height = [], 1, 2, 0
            for i, child in enumerate(item):
                restored, n, b, h = visit(child, depth + 1)
                nodes += n
                size += b + int(i > 0)
                height = max(height, h + 1)
                checked(None, nodes, size, height, depth)
                result.append(restored)
            return result, nodes, size, height
        return checked(copy.deepcopy(item), 1, len(canonical(item)), 0, depth)

    result, nodes, size, _ = visit(value)
    raw = _bounded_json(result, max_bytes=max_bytes, max_nodes=max_nodes, max_depth=max_depth)
    if len(raw) != size:
        raise TableHeld('expanded size accounting differs')
    return result


def encode_state(state, *, max_input_bytes, max_nodes, max_depth, min_rows=4):
    # PLACEHOLDER: configurable crossover; the design requires losslessness
    # but does not prescribe a minimum number of rows for candidate tables.
    if type(min_rows) is not int or min_rows < 2:
        raise TableHeld('literal minimum table size at least2 required')
    code = _code()
    try:
        dag = encode_dag(state, max_input_bytes=max_input_bytes, max_nodes=max_nodes, max_depth=max_depth)
    except CodecHeld as error:
        raise TableHeld(str(error)) from error
    body = {'schema': VERSION, 'dag': _pack(dag, min_rows), 'min_rows': min_rows,
            'encoder_code_sha256': code, 'production_context_activated': False}
    if code != _code():
        raise TableHeld('table source changed during encoding')
    return {**body, 'packet_sha256': digest(body)}


def decode_state(packet, *, max_input_bytes, max_nodes, max_depth, max_encoded_bytes, max_dag_bytes):
    for value in (max_input_bytes, max_nodes, max_depth, max_encoded_bytes, max_dag_bytes):
        if type(value) is not int or value <= 0:
            raise TableHeld('literal positive complete bounds required')
    if max_depth > 64:
        raise TableHeld('original depth exceeds unchanged DAG codec contract')
    _bounded_json(packet, max_bytes=max_encoded_bytes, max_nodes=max_nodes * 16,
                  max_depth=min(256, 3 * max_depth + 24))
    fields = {'schema', 'dag', 'min_rows', 'encoder_code_sha256', 'production_context_activated', 'packet_sha256'}
    if type(packet) is not dict or set(packet) != fields:
        raise TableHeld('complete exact table envelope required')
    body = {key: val for key, val in packet.items() if key != 'packet_sha256'}
    if (packet['schema'] != VERSION or packet['packet_sha256'] != digest(body)
            or packet['encoder_code_sha256'] != _code() or packet['production_context_activated'] is not False
            or type(packet['min_rows']) is not int or packet['min_rows'] < 2):
        raise TableHeld('candidate source, integrity or table identity differs')
    dag = _unpack(packet['dag'], max_bytes=max_dag_bytes, max_nodes=max_nodes * 8,
                  max_depth=min(256, 3 * max_depth + 8))
    try:
        restored = decode_dag(dag, max_input_bytes=max_input_bytes, max_nodes=max_nodes,
                              max_depth=max_depth, max_encoded_bytes=max_dag_bytes)
    except CodecHeld as error:
        raise TableHeld(str(error)) from error
    if digest(encode_state(restored, max_input_bytes=max_input_bytes, max_nodes=max_nodes,
                           max_depth=max_depth, min_rows=packet['min_rows'])) != digest(packet):
        raise TableHeld('noncanonical table encoding')
    return restored
