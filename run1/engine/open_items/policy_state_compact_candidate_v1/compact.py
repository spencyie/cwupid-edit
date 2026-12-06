"""Core §§5/18: exact state, separately bound integrity and readable decimals.

This UNACTIVATED candidate moves transport metadata outside model language and
optionally factors a float column into exact integer coefficients and one
decimal exponent. It never rounds, quantizes or drops complete native state.
The trusted caller measures complete formatted inputs using a pinned tokenizer;
selection minimizes that actual measured count, not a byte-count proxy.
"""
import copy
import hashlib
import math
from decimal import Decimal
from pathlib import Path

from action_units_v2 import canonical, digest
import policy_state_tables_candidate_v1.codec as tables
import policy_state_codec_candidate_v1.codec as dag

VERSION = 'lossless-readable-compact-state-candidate/1'
FLOATS = '$float_column'
LITERAL = '$float_column_literal'
ROOT = '$lossless_state'
MODES = ('native_json', 'state_dag', 'state_tables', 'compact_tables', 'decimal_columns')


class CompactHeld(ValueError):
    pass


def _code():
    modules = [Path(__file__), Path(__file__).with_name('__init__.py')]
    for module in (tables, dag):
        modules.extend((Path(module.__file__), Path(module.__file__).with_name('__init__.py')))
    return {p.parent.name + '/' + p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules}


def _bounds(max_input_bytes, max_nodes, max_depth, max_visible_bytes, max_dag_bytes):
    if (any(type(v) is not int or v <= 0 for v in
            (max_input_bytes, max_nodes, max_depth, max_visible_bytes, max_dag_bytes))
            or max_depth > 64):
        raise CompactHeld('positive explicit transport/original bounds; original depth at most64 required')
    return dict(max_input_bytes=max_input_bytes, max_nodes=max_nodes, max_depth=max_depth,
                max_visible_bytes=max_visible_bytes, max_dag_bytes=max_dag_bytes)


def _checked(value, *, size, nodes, depth):
    try:
        return tables._bounded_json(value, max_bytes=size, max_nodes=nodes, max_depth=depth)
    except tables.TableHeld as error:
        raise CompactHeld(str(error)) from error


def _pack(value):
    if type(value) is dict:
        fields = {key: _pack(child) for key, child in sorted(value.items())}
        if set(fields) in ({FLOATS}, {LITERAL}):
            return {LITERAL: [[key, child] for key, child in fields.items()]}
        return fields
    if type(value) is not list:
        return copy.deepcopy(value)
    # PLACEHOLDER:4 cells and32 coefficient digits are conservative engineering
    # crossover/work bounds, not adopted architectural values. Other data stays
    # verbatim; notably negative zero is never converted to an integer zero.
    if (len(value) >= 4 and all(type(v) is float and math.isfinite(v) for v in value)
            and not any(v == 0 and math.copysign(1, v) < 0 for v in value)):
        decimal = [Decimal(repr(v)).as_tuple() for v in value]
        exponent = min(d.exponent for d in decimal)
        coefficient = []
        for d in decimal:
            significant = ''.join(map(str, d.digits))
            if len(significant) + d.exponent - exponent > 32:
                break
            coefficient.append((-1 if d.sign else 1) * int(significant) * 10 ** (d.exponent - exponent))
        if len(coefficient) == len(value):
            candidate = {FLOATS: {'decimal_exponent': exponent, 'coefficients': coefficient}}
            if len(canonical(candidate)) < len(canonical(value)):
                return candidate
    return [_pack(child) for child in value]


def _unpack(value, *, max_bytes, max_nodes, max_depth):
    # No references/repetition are introduced here. Bound the growing parent
    # cumulatively before retaining its next child; DAG/table expansion remains
    # independently checked by their unchanged decoders after this transform.
    def visit(item, depth=0):
        if depth > max_depth:
            raise CompactHeld('decimal expansion exceeds depth bound')
        if type(item) is dict and set(item) == {FLOATS}:
            spec = item[FLOATS]
            if (type(spec) is not dict or set(spec) != {'decimal_exponent', 'coefficients'}
                    or type(spec['decimal_exponent']) is not int
                    or not -324 <= spec['decimal_exponent'] <= 308
                    or type(spec['coefficients']) is not list
                    or not 4 <= len(spec['coefficients']) < max_nodes
                    or any(type(c) is not int or len(str(abs(c))) > 32 for c in spec['coefficients'])):
                raise CompactHeld('complete bounded exact decimal column required')
            restored = [float(str(c) + 'e' + str(spec['decimal_exponent'])) for c in spec['coefficients']]
            raw = _checked(restored, size=max_bytes, nodes=max_nodes, depth=max_depth - depth + 1)
            return restored, 1 + len(restored), len(raw)
        if type(item) is dict:
            if set(item) == {LITERAL}:
                fields = item[LITERAL]
                if (type(fields) is not list or any(type(row) is not list or len(row) != 2
                        or type(row[0]) is not str for row in fields)
                        or len({row[0] for row in fields}) != len(fields)):
                    raise CompactHeld('literal marker escape needs unique exact key/value pairs')
            else:
                fields = list(item.items())
            result, nodes, size = {}, 1, 2
            for i, (key, child) in enumerate(fields):
                restored, n, b = visit(child, depth + 1)
                nodes += n
                size += len(canonical(key)) + b + 1 + int(i > 0)
                if nodes > max_nodes or size > max_bytes:
                    raise CompactHeld('combined decimal parent exceeds expansion bounds')
                result[key] = restored
            return result, nodes, size
        if type(item) is list:
            result, nodes, size = [], 1, 2
            for i, child in enumerate(item):
                restored, n, b = visit(child, depth + 1)
                nodes += n
                size += b + int(i > 0)
                if nodes > max_nodes or size > max_bytes:
                    raise CompactHeld('combined decimal parent exceeds expansion bounds')
                result.append(restored)
            return result, nodes, size
        return copy.deepcopy(item), 1, len(canonical(item))
    restored, _, size = visit(value)
    raw = _checked(restored, size=max_bytes, nodes=max_nodes, depth=max_depth)
    if len(raw) != size:
        raise CompactHeld('expanded decimal size accounting differs')
    return restored


def _identity(identity):
    if (type(identity) is not str or len(identity) != 64
            or any(c not in '0123456789abcdef' for c in identity)):
        raise CompactHeld('explicit pinned complete-input measurement identity SHA256 required')


def select_view(state, *, measure, measurement_identity, max_input_bytes, max_nodes,
                max_depth, max_visible_bytes, max_dag_bytes):
    """measure(body) returns complete nontruncated input tokens under its pin.

    The callback is an explicit trusted tokenizer/template boundary. Its external
    identity must bind tokenizer, image grid, role and formatted-message policy.
    This function does not assert that caller-supplied identity is honest.
    """
    bounds = _bounds(max_input_bytes, max_nodes, max_depth, max_visible_bytes, max_dag_bytes)
    _identity(measurement_identity)
    code = _code()
    original = _checked(state, size=max_input_bytes, nodes=max_nodes, depth=max_depth)
    try:
        dag_packet = dag.encode_state(state, max_input_bytes=max_input_bytes, max_nodes=max_nodes,
                                     max_depth=max_depth)
        packet = tables.encode_state(state, max_input_bytes=max_input_bytes, max_nodes=max_nodes,
                                     max_depth=max_depth)
    except (tables.TableHeld, dag.CodecHeld) as error:
        raise CompactHeld(str(error)) from error
    compact = {ROOT: {k: copy.deepcopy(packet['dag'][k]) for k in ('root', 'definitions')}}
    metadata = copy.deepcopy(packet)
    metadata['dag'].pop('root')
    metadata['dag'].pop('definitions')
    bodies = {'native_json': copy.deepcopy(state), 'state_dag': {'lossless_state_candidate': dag_packet},
              'state_tables': {'lossless_state_candidate': packet},
              'compact_tables': compact, 'decimal_columns': _pack(compact)}
    hashes = {mode: digest(body) for mode, body in bodies.items()}
    sizes = {mode: len(canonical(body)) for mode, body in bodies.items()}
    eligible = {mode: sizes[mode] <= max_visible_bytes and
                (mode == 'native_json' or (mode == 'state_dag' or len(canonical(packet)) <= max_visible_bytes) and
                 len(canonical(dag_packet)) <= max_dag_bytes)
                for mode in MODES}
    counts = {}
    for mode in MODES:
        if not eligible[mode]:
            counts[mode] = None
            continue
        supplied = copy.deepcopy(bodies[mode])
        count = measure(supplied)
        if type(count) is not int or count <= 0 or digest(supplied) != hashes[mode]:
            raise CompactHeld('measurement must return literal positive count without input mutation')
        counts[mode] = count
    choices = [mode for mode in MODES if eligible[mode]]
    if not choices:
        raise CompactHeld('no complete state fits explicit transport bounds')
    chosen = min(choices, key=lambda mode: (counts[mode], MODES.index(mode)))
    receipt = {'schema': VERSION, 'mode': chosen, 'bounds': bounds,
               'source_sha256': code, 'measurement_identity': measurement_identity,
               'selection_rule': 'minimum_measured_complete_input_tokens_then_fixed_mode_order',
               'candidate_input_tokens': counts, 'candidate_bytes': sizes, 'candidate_eligible': eligible,
               'original_body_sha256': hashlib.sha256(original).hexdigest(),
               'visible_body_sha256': hashes[chosen], 'external_table_metadata': metadata,
               'production_context_activated': False, 'model_comprehension_qualified': False}
    receipt['receipt_sha256'] = digest(receipt)
    if canonical(state) != original or code != _code():
        raise CompactHeld('original state or source changed during construction')
    return {'visible_body': bodies[chosen], 'receipt': receipt}


def restore_view(view, *, measure, measurement_identity, max_input_bytes, max_nodes,
                 max_depth, max_visible_bytes, max_dag_bytes):
    bounds = _bounds(max_input_bytes, max_nodes, max_depth, max_visible_bytes, max_dag_bytes)
    _identity(measurement_identity)
    _checked(view, size=3 * max_visible_bytes + 65536, nodes=32 * max_nodes + 4096, depth=256)
    if type(view) is not dict or set(view) != {'visible_body', 'receipt'}:
        raise CompactHeld('complete exact view/receipt required')
    r = view['receipt']
    expected = {'schema', 'mode', 'bounds', 'source_sha256', 'measurement_identity', 'selection_rule',
                'candidate_input_tokens', 'candidate_bytes', 'candidate_eligible', 'original_body_sha256',
                'visible_body_sha256', 'external_table_metadata', 'production_context_activated',
                'model_comprehension_qualified', 'receipt_sha256'}
    if (type(r) is not dict or set(r) != expected or r['schema'] != VERSION or r['mode'] not in MODES
            or r['bounds'] != bounds or r['source_sha256'] != _code()
            or r['measurement_identity'] != measurement_identity
            or r['visible_body_sha256'] != digest(view['visible_body'])
            or len(canonical(view['visible_body'])) > max_visible_bytes
            or r['receipt_sha256'] != digest({k: v for k, v in r.items() if k != 'receipt_sha256'})
            or r['production_context_activated'] is not False or r['model_comprehension_qualified'] is not False):
        raise CompactHeld('source, bounds, measurement, complete-body or receipt identity differs')
    if r['mode'] == 'native_json':
        state = copy.deepcopy(view['visible_body'])
    elif r['mode'] == 'state_dag':
        body = view['visible_body']
        if type(body) is not dict or set(body) != {'lossless_state_candidate'}:
            raise CompactHeld('one complete DAG body required')
        try:
            state = dag.decode_state(body['lossless_state_candidate'], max_input_bytes=max_input_bytes,
                        max_nodes=max_nodes, max_depth=max_depth, max_encoded_bytes=max_dag_bytes)
        except dag.CodecHeld as error:
            raise CompactHeld(str(error)) from error
    else:
        if r['mode'] == 'state_tables':
            body = view['visible_body']
            if type(body) is not dict or set(body) != {'lossless_state_candidate'}:
                raise CompactHeld('one complete table body required')
            packet = body['lossless_state_candidate']
        else:
            body = view['visible_body']
            if r['mode'] == 'decimal_columns':
                body = _unpack(body, max_bytes=max_visible_bytes, max_nodes=max_nodes * 16,
                               max_depth=min(256, 3 * max_depth + 24))
            if (type(body) is not dict or set(body) != {ROOT} or type(body[ROOT]) is not dict
                    or set(body[ROOT]) != {'root', 'definitions'}):
                raise CompactHeld('complete root and shared definitions required')
            packet = copy.deepcopy(r['external_table_metadata'])
            if (type(packet) is not dict or type(packet.get('dag')) is not dict
                    or set(packet['dag']) & {'root', 'definitions'}):
                raise CompactHeld('external metadata must exclude exactly the visible payload fields')
            packet['dag'].update(body[ROOT])
        try:
            state = tables.decode_state(packet, max_input_bytes=max_input_bytes, max_nodes=max_nodes,
                        max_depth=max_depth, max_encoded_bytes=max_visible_bytes, max_dag_bytes=max_dag_bytes)
        except (tables.TableHeld, dag.CodecHeld, KeyError, TypeError) as error:
            raise CompactHeld(str(error)) from error
    if digest(state) != r['original_body_sha256'] or digest(select_view(state, measure=measure,
            measurement_identity=measurement_identity, **bounds)) != digest(view):
        raise CompactHeld('complete original or unique measured canonical choice differs')
    return state
