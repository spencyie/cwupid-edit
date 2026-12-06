"""Lean S/T/G/V control flow of the joint editor, batched across rollouts.

A line-for-line re-implementation of
``policy_joint_editor_v1.controller._joint_editor_steps`` (ObservedJointProfile)
without its per-call hashing, deep copies, identity guards or TraceSession.
The pure registry data it needs (structure heads, geometry layouts, curve
plans/laws, slots, value heads) is read once into ``Tables``.

Each rollout is a generator that yields one ``StageRequest`` per decoder pass
(exactly the engine's own forwards) and receives a ``StageResult`` that hands
out the value of every decision. ``Driver`` code batches the requests of all
rollouts into one decoder forward and one vectorized sampling pass per stage.

Modes
  teacher  values come from the original program's projection (SFT capture);
           no decoder output is needed at all
  sample   values come from StageResult (vectorized draws, see sampler.py)

Every rollout keeps a compact decision log that compiles straight to a
``records`` record (same arrays as ``records.compile_result``) and, for
validation only, to the engine's exact trace receipt (``export_trace``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .records import (FEATURE_BITS, FEATURE_INDEX, FEATURE_SCALAR, GROUPS, KINDS, MAX_DEPTH, PREFIX_FIELDS,
                      QUERY_FIELDS, RECORD_VERSION, STAGES)

STRUCTURE_STAGES = STAGES[:5]
LIMITS = {'calls': 128, 'points': 1024, 'masks': 16}
MAX_MASKS = 16
K_BERN, K_CAT, K_CARD, K_UNIF, K_CNORM, K_CCNORM, K_LUM = range(len(KINDS))
# Special per-head laws resolved on the host from StageResult extras.
LAW_DEFAULT, LAW_LUMINANCE, LAW_CURVE_Y, LAW_SPLIT, LAW_TONE, LAW_DAB = range(6)


class EngineHeld(ValueError):
    """Same conditions under which the original engine raises (holds the batch)."""


def _group(stage):
    return 'T' if stage.startswith('T') else stage


# ---------------------------------------------------------------- static tables

class Tables:
    """Everything the control flow reads from the original registries, once."""

    def __init__(self, profile, schema, decoder_config):
        from policy_mask_structure_events_v1 import StructureRegistry
        from policy_mask_geometry_events_v1 import GeometryRegistry
        from policy_curve_events_v1.events import MAXIMUM, MINIMUM, POSITIONS
        from policy_curve_program_events_v1 import events as curve_events
        from policy_symbols_v1.binding import ALIASES
        self.profile, self.schema, self.config = profile, schema, decoder_config
        self.aliases = ALIASES
        self.heads = decoder_config.heads
        self.head_index = {h.name: i for i, h in enumerate(self.heads)}
        self.op_index = {op.name: i for i, op in enumerate(decoder_config.operations)}
        self.structure = StructureRegistry(schema)
        self.geometry = GeometryRegistry(schema)
        self.curves = profile.curve.curves
        self.curve_events = curve_events
        self.curve_positions, self.curve_minimum, self.curve_maximum = POSITIONS, MINIMUM, MAXIMUM
        self.split_fields = curve_events.SPLIT_FIELDS
        self.tone_fields = curve_events.TONE_FIELDS
        self.channels = curve_events.CHANNELS
        self.slots = tuple(profile.slots(schema, m) for m in range(MAX_MASKS + 1))
        self.curve_slots = tuple(self.curves.slots)
        numeric = profile.curve.numeric
        self.hsl_fields = tuple(numeric.hsl_fields)
        self.look = profile.look
        # value heads for every operation field that can reach V
        self.value_head, self.value_field = {}, {}
        for op in profile.operations:
            if op == 'curves':
                continue
            if op == 'look':
                from policy_look_program_events_v1.events import VALUE_HEADS
                names = tuple(VALUE_HEADS)
            else:
                names = tuple(numeric.definitions[op])
            for field in names:
                head = profile.value_head(op, field)
                self.value_head[(op, field)] = head
                self.value_field[(op, head)] = field
        # potential S/T queries: (head, op, target, tree_path, record, component)
        self.node_heads = {stage: tuple(name for name, head in sorted(self.structure.heads.items())
                                        if name != 'mask_count' and stage in head.stages)
                           for stage in STRUCTURE_STAGES}
        s_queries = [('mask_count', 'mask', -1, (), 0, 0)]
        for slot in range(MAX_MASKS):
            s_queries.extend((name, 'mask', slot, (), 0, 0) for name in self.node_heads['S'])
        s_queries.extend((op + suffix, op, target, (), 0, 0) for op, target in self.slots[MAX_MASKS]
                         for suffix in ('_presence', '_fields'))
        s_queries.extend(('curves_channels', 'curves', slot, (), 0, 0) for op, slot in self.slots[MAX_MASKS]
                         if op == 'curves')
        self.s_queries = tuple(s_queries)
        self.s_bank = {(q[1], q[2], q[3], q[0]): i for i, q in enumerate(self.s_queries)}
        # law dispatch per head
        self.special = np.full(len(self.heads), LAW_DEFAULT, np.int8)
        for name in self.geometry.ordered:
            self.special[self.head_index[name]] = LAW_LUMINANCE
        self.special[self.head_index['coverage_curve_y']] = LAW_CURVE_Y
        for field in self.split_fields:
            self.special[self.head_index['coverage_curves_' + field]] = LAW_SPLIT
        for field in self.tone_fields:
            self.special[self.head_index['coverage_curves_' + field]] = LAW_TONE
        self.special[self.head_index['dab_fields']] = LAW_DAB
        # split template bounds (registry defaults / low / high)
        splits = self.curves.splits
        self.split_defaults = dict(splits.defaults)
        self.split_low, self.split_high = splits.low, splits.high
        self._value_index = {}

    # categorical value -> index (canonical equality, as records._value_index)
    def value_index(self, head_idx, value):
        table = self._value_index.get(head_idx)
        if table is None:
            from action_units_v2 import canonical
            table = {canonical(v): i for i, v in enumerate(self.heads[head_idx].values)}
            self._value_index[head_idx] = table
        from action_units_v2 import canonical
        return table[canonical(value)]


# ---------------------------------------------------------------- stage I/O

class StageRequest:
    """One decoder pass of one rollout: exactly the engine's forward()."""
    __slots__ = ('stage', 'queries', 'prefix_len', 'structural', 'raster', 'rollout')

    def __init__(self, stage, queries, prefix_len, structural=None):
        self.stage, self.queries, self.prefix_len = stage, queries, prefix_len
        self.structural = structural   # V only: sampled structural program (for rasters)
        self.raster = None             # filled by the driver for V: list of (slot, features)
        self.rollout = None


class TeacherResult:
    """Teacher mode needs no decoder output."""


# ---------------------------------------------------------------- decision log

class Log:
    """Per-rollout plans and decisions, in the engine's trace order."""

    def __init__(self, pair_id=None):
        self.pair_id = pair_id
        self.plans = []          # (stage, queries, prefix_len, raster)
        self.decisions = []      # Decision
        self.prefix = []         # decision indices committed as prefixes (engine order)
        self.checkpoints = []    # (after_decision_count, stage, counts dict)
        self.terminal = None
        self.invalid_reason = None
        self.program = None
        self.structural = None
        self.raster_body = None

    def stage_counts(self):
        counts = dict.fromkeys(GROUPS, 0)
        for d in self.decisions:
            if d.kind >= 0:
                counts[_group(d.stage)] += 1
        return counts


class Decision:
    __slots__ = ('stage', 'query', 'row', 'qpos', 'kind', 'ints', 'floats', 'bits', 'value', 'feature',
                 'contract')

    def __init__(self, stage, query, row, qpos, kind, ints, floats, bits, value, feature, contract):
        self.stage, self.query, self.row, self.qpos = stage, query, row, qpos
        self.kind, self.ints, self.floats, self.bits = kind, ints, floats, bits
        self.value, self.feature, self.contract = value, feature, contract


# ---------------------------------------------------------------- laws

def _censored_normal_law(head, value):
    """(kind, ints, floats) for CensoredNormal(head.low, head.high, defaults)."""
    defaults = tuple(dict.fromkeys(float(v) for v in head.defaults))
    floats = [float(head.low), float(head.high), float(value), 0., 0., 0., 0., 0.]
    floats[3:3 + len(defaults)] = defaults
    forced = head.low == head.high
    return (-1 if forced else K_CNORM), [len(defaults), 0, 0, 0], floats


def _feature(head, value, index=None):
    """SharedDecoder head.value_features as (kind, index, scalar, bits)."""
    if head.kind == 'categorical':
        return FEATURE_INDEX, index, 0., None
    if head.kind == 'knot_vector':
        return FEATURE_BITS, 0, 0., tuple(bool(v) for v in value)
    if head.kind == 'presence':
        return FEATURE_SCALAR, 0, float(int(value)), None
    span = head.high - head.low
    return FEATURE_SCALAR, 0, (0. if span == 0 else (value - head.low) / span), None


# ---------------------------------------------------------------- rollout

def rollout(t, log, *, projection=None, values=None, observe_raster=None, validate_final=None):
    """Generator mirroring _joint_editor_steps for one attempt.

    ``projection`` (teacher mode) is the profile's project_teacher output.
    ``values`` (sample mode) is called as values(request) -> StageResult after
    each yield; the driver sends the StageResult back through ``send``.
    ``observe_raster(structural)`` -> raster body (teacher mode only; in sample
    mode the driver fills request.raster). ``validate_final(program)`` ->
    (invalid_reason or None, normalized) runs the native final checks.
    """
    from policy_masks_v3 import definitions
    teacher = projection is not None
    heads, head_index, op_index = t.heads, t.head_index, t.op_index
    registry = t.structure
    observed = {(r['mask_slot'], tuple(r['tree_path'])): r for r in projection['structure']['nodes']} if teacher else {}
    prefix = log.prefix
    decisions = log.decisions
    selected = {}
    fixed_points = 0
    mask_count = None
    frontier = [(slot, ()) for slot in range(MAX_MASKS)]
    complete = True
    curve_selections = []
    curve_G = {}            # (slot, channel) -> bits tuple, in plan order
    nodes = []

    def add(stage, query, row, qpos, kind, ints, floats, bits, value, feature, contract):
        decisions.append(Decision(stage, query, row, qpos, kind, ints, floats, bits, value, feature, contract))
        return len(decisions) - 1

    def head_decision(stage, query, row, qpos, result, value=None, *, draw=0):
        """Decision on head.distribution(raw): sample or teacher value."""
        h = head_index[query[0]]
        head = heads[h]
        if head.kind == 'presence':
            if not teacher:
                value = result.presence(qpos)
            if type(value) is not bool:
                raise EngineHeld('presence decisions are literal booleans')
            return add(stage, query, row, qpos, K_BERN, [1 if value else -1, 0, 0, 0], None, None, value,
                       _feature(head, value), None)
        if head.kind == 'categorical':
            if teacher:
                index = t.value_index(h, value)
            else:
                index = result.categorical(qpos, draw)
                value = head.values[index]
            kind = -1 if len(head.values) == 1 else K_CAT
            return add(stage, query, row, qpos, kind, [0, index, 0, 0], None, None, value,
                       _feature(head, value, index), None)
        if head.kind == 'knot_vector':
            if not teacher:
                value = result.bits(qpos)
            bits = tuple(bool(v) for v in value)
            if len(bits) != head.size or not head.minimum <= sum(bits) <= head.maximum:
                raise EngineHeld('knot vector outside its cardinality support')
            forced = head.minimum == head.maximum and head.minimum in (0, head.size)
            return add(stage, query, row, qpos, -1 if forced else K_CARD, [head.minimum, head.maximum, 0, 0],
                       None, bits, bits, _feature(head, bits), None)
        if head.kind == 'uniform_integer':
            if not teacher:
                value = result.uniform(qpos, int(head.low), int(head.high))
            if type(value) is not int:
                raise EngineHeld('seed/count must retain its exact integer type')
            low, high = int(head.low), int(head.high)
            kind = -1 if low == high else K_UNIF
            return add(stage, query, row, qpos, kind, [0, 0, 0, 0], [-math.log(high - low + 1)] + [0.] * 7, None,
                       value, _feature(head, value), None)
        # normal
        if not teacher:
            value = result.normal(qpos)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise EngineHeld('finite detached original-unit observation required')
        kind, ints, floats = _censored_normal_law(head, float(value))
        return add(stage, query, row, qpos, kind, ints, floats, None, value, _feature(head, float(value)), None)

    # ------------------------------------------------------------ S, T1..T4
    for depth, stage in enumerate(STRUCTURE_STAGES):
        if depth and not frontier:
            break
        if depth == 0:
            queries = t.s_queries
            bank = t.s_bank
        else:
            queries = tuple((name, 'mask', slot, path, 0, 0) for slot, path in frontier
                            for name in t.node_heads[stage])
            bank = {(q[1], q[2], q[3], q[0]): i for i, q in enumerate(queries)}
        request = StageRequest(stage, queries, len(prefix))
        result = yield request
        row = len(log.plans)
        log.plans.append((stage, queries, len(prefix), None))
        committed = []

        def choose(name, slot=0, path=(), record=0, value=None, operation='mask', draw=0):
            qpos = bank[(operation, slot, path, name)]
            query = (name, operation, slot, path, record, 0)
            index = head_decision(stage, query, row, qpos, result, value, draw=draw)
            committed.append(index)
            return decisions[index].value

        if depth == 0:
            mask_count = choose('mask_count', -1, value=projection['structure']['mask_count'] if teacher else None)
            for op, slot in t.slots[mask_count]:
                target = projection['selected'].get((op, slot)) if teacher else None
                present = choose(op + '_presence', slot, value=target is not None, operation=op)
                if present:
                    fieldset = choose(op + '_fields', slot,
                                      value=_fieldset_observed(t, op, target['fields']) if target else None,
                                      operation=op)
                    selected[(op, slot)] = _fieldset_selected(t, op, fieldset)
            curve_selections = []
            for (op, slot), fields in sorted(selected.items()):
                if op != 'curves':
                    continue
                channels = None
                if 'curves' in fields:
                    observed_channels = (projection['curve_original']['S'][_curve_s_path(slot)]
                                         if teacher else None)
                    channels = tuple(choose('curves_channels', slot, value=observed_channels, operation='curves'))
                curve_selections.append(t.curves._selection(fields, channels, target_slot=slot))
            active = frontier[:mask_count]
        else:
            active = frontier
        current, following = [], []
        for slot, path in active:
            target = observed.get((slot, path), {})
            mode = choose('edge_mode', slot, path, value=target.get('incoming_mode')) if depth else None
            kind = choose('leaf_kind' if depth == MAX_DEPTH else 'node_kind', slot, path, value=target.get('kind'))
            color = choose('color_source', slot, path, value=target.get('color_source')) if kind == 'color' else None
            key = kind + '_' + color if color else kind
            optional = choose('fields_' + key, slot, path,
                              value=tuple(k for k in target.get('present_fields', [])
                                          if k not in registry.required[key]))
            fields = sorted((*registry.required[key], *optional))
            invert = (choose('invert_value', slot, path, value=target.get('inversion', {}).get('value'))
                      if 'invert' in fields else None)
            count = choose('count_' + key, slot, path, value=target.get('record_count')) if key in registry.counts else None
            row_ = {'mask_slot': slot, 'tree_path': list(path), 'stage': stage, 'kind': kind,
                    'present_fields': fields, 'incoming_mode': mode, 'record_count': count,
                    'inversion': {'present': 'invert' in fields, 'value': invert},
                    'color_source': color, 'dab_fields': [] if kind == 'brush' else None}
            current.append(row_)
            if kind == 'combine':
                following.extend((slot, path + (i,)) for i in range(count))
            else:
                fixed_points += count if kind in ('brush', 'polygon') else 2 if kind in ('linear', 'radial') else 1
        nodes.extend(current)
        counts = _bound_counts(t, selected, curve_selections, curve_G, mask_count, fixed_points,
                               ('leaf',) * len(following))
        fits = _fits(counts)
        log.checkpoints.append((len(decisions), stage, counts))
        if not fits:
            prefix.extend(committed)
            complete = False
            break
        has_brush = False
        for row_ in current:
            if row_['kind'] != 'brush':
                continue
            has_brush = True
            slot, path = row_['mask_slot'], tuple(row_['tree_path'])
            target = observed.get((slot, path), {})
            for index in range(row_['record_count']):
                optional = choose('dab_fields', slot, path, index, draw=index,
                                  value=tuple(k for k in target.get('dab_fields', [[]] * row_['record_count'])[index]
                                              if k not in registry.dab_required))
                row_['dab_fields'].append(sorted((*registry.dab_required, *optional)))
        if has_brush:
            log.checkpoints.append((len(decisions), stage, counts))
        prefix.extend(committed)
        frontier = following

    structure = {'mask_count': mask_count, 'nodes': nodes}
    log.structure = structure
    if not complete:
        return _finish(log, 'stopped')
    if frontier:
        raise EngineHeld('complete depth-four frontier must terminate')
    if teacher and structure != projection['structure']:
        raise EngineHeld('teacher structure/types/omissions changed')

    # ------------------------------------------------------------ G
    scaffolds = _scaffolds(t, structure)
    layouts = [lean_layout(spec, t.schema, mask_slot=i) for i, spec in enumerate(scaffolds)]
    teacher_layouts = ([lean_layout(spec, t.schema, mask_slot=i) for i, spec in enumerate(projection['specs'])]
                       if teacher else [])
    entries = [(slot, index, entry) for slot, layout in enumerate(layouts)
               for index, entry in enumerate(layout['queries'])]
    gqueries = [(e['query']['head'], 'mask', e['query']['target_slot'], tuple(e['query']['tree_path']),
                 e['query']['record_index'], e['query']['component_index']) for _, _, e in entries]
    curve_g_plan = [(sel['target_slot'], channel) for sel in t.curves._selections(curve_selections)
                    for channel in sel['channels'] or ()]
    mask_G_queries = len(gqueries)
    gqueries.extend(('coverage_curve_x', 'curves', slot, (), 0, t.channels.index(channel))
                    for slot, channel in curve_g_plan)
    gqueries = tuple(gqueries)
    result = None
    g_row = None
    if gqueries:
        result = yield StageRequest('G', gqueries, len(prefix))
        g_row = len(log.plans)
        log.plans.append(('G', gqueries, len(prefix), None))
    curve_prefix = []
    for position, (slot, channel) in enumerate(curve_g_plan):
        qpos = mask_G_queries + position
        value = (projection['curve_original']['G'][_curve_g_path(slot, channel)] if teacher else None)
        index = head_decision('G', gqueries[qpos], g_row, qpos, result, value)
        curve_G[(slot, channel)] = decisions[index].value
        curve_prefix.append(index)
        counts = _bound_counts(t, selected, curve_selections, curve_G, mask_count, fixed_points, ())
        log.checkpoints.append((len(decisions), 'G', counts))
        if not _fits(counts):
            prefix.extend(curve_prefix)
            return _finish(log, 'stopped')
    prefix.extend(curve_prefix)
    geometry_prefix = []
    values = [[] for _ in layouts]
    for qpos, (slot, index, entry) in enumerate(entries):
        expected = teacher_layouts[slot]['queries'][index] if teacher else None
        if expected is not None and expected['query'] != entry['query']:
            raise EngineHeld('original geometry address differs from sampled structure')
        head_name = entry['query']['head']
        h = head_index[head_name]
        if t.special[h] == LAW_LUMINANCE:
            predecessor = entry['constraint']['previous_query_index']
            previous = 0. if predecessor is None else values[slot][predecessor]
            value = expected['value'] if teacher else result.luminance(qpos, previous)
            d = _luminance_decision(heads[h], gqueries[qpos], g_row, qpos, previous, value)
            decisions.append(d)
            d_index = len(decisions) - 1
        else:
            d_index = head_decision('G', gqueries[qpos], g_row, qpos, result,
                                    expected['value'] if teacher else None)
        values[slot].append(decisions[d_index].value)
        geometry_prefix.append(d_index)
    if entries:
        counts = _bound_counts(t, selected, curve_selections, curve_G, mask_count, fixed_points, ())
        log.checkpoints.append((len(decisions), 'G', counts))
        if not _fits(counts):
            raise EngineHeld('committed structure cannot gain physical points during G')
    actual_specs = [_materialize_mask(t, layout, v) for layout, v in zip(layouts, values)]
    structural = [{'op': 'mask', 'params': {'name': t.aliases[i], 'spec': spec}} for i, spec in enumerate(actual_specs)]
    log.structural = structural
    prefix.extend(geometry_prefix)
    try:
        definitions(structural)
    except ValueError as error:
        log.invalid_reason = 'structural_native_validation: ' + str(error)
        return _finish(log, 'invalid')

    # ------------------------------------------------------------ V
    numeric_selected = {key: fields for key, fields in selected.items() if key[0] != 'curves'}
    vqueries = [(t.value_head[(op, field)], op, target, (), 0, 0)
                for (op, target), fields in sorted(numeric_selected.items()) for field in fields]
    numeric_V_queries = len(vqueries)
    curve_v_plan = _curve_v_plan(t, curve_selections, curve_G)
    curve_collection = sorted(range(len(curve_v_plan)), key=lambda i: (
        curve_v_plan[i]['target_slot'], curve_v_plan[i]['head'], curve_v_plan[i]['component'],
        curve_v_plan[i]['record']))
    collection_position = {plan_index: numeric_V_queries + k for k, plan_index in enumerate(curve_collection)}
    vqueries.extend(('coverage_curves_' + e['field'] if e['kind'] != 'point_y' else 'coverage_curve_y',
                     'curves', e['target_slot'], (), e['record'], e['component'])
                    for e in (curve_v_plan[i] for i in curve_collection))
    vqueries = tuple(vqueries)
    result = None
    v_row = None
    if vqueries:
        request = StageRequest('V', vqueries, len(prefix), structural)
        if teacher:
            request.raster = _raster_rows(observe_raster(structural)) if observe_raster else None
        result = yield request
        if teacher and observe_raster is not None:
            log.raster_body = request.raster
        raster = request.raster
        v_row = len(log.plans)
        log.plans.append(('V', vqueries, len(prefix), raster))
        slots_rastered = {slot for slot, _ in raster or ()}
        if any(q[2] >= 0 and q[2] not in slots_rastered for q in vqueries):
            raise EngineHeld('V target has no actual sampled mask raster')
    params = {(op, target): ({} if target == -1 else {'target': t.aliases[target]}) for op, target in numeric_selected}
    for qpos in range(numeric_V_queries):
        query = vqueries[qpos]
        op, target = query[1], query[2]
        field = t.value_field[(op, query[0])]
        expected = projection['selected'][(op, target)]['params'][field] if teacher else None
        d_index = head_decision('V', query, v_row, qpos, result, expected)
        params[(op, target)][field] = decisions[d_index].value
    curve_V = {}
    for plan_index, entry in enumerate(curve_v_plan):
        qpos = collection_position[plan_index]
        query = vqueries[qpos]
        h = head_index[query[0]]
        if teacher:
            value = projection['curve_original']['V'][_curve_v_path(entry)]
        if entry['kind'] == 'point_y':
            previous = curve_V[entry['previous']] if entry['previous'] is not None else None
            if not teacher:
                value = result.curve_y(qpos, previous)
            d = _curve_y_decision(t, heads[h], query, v_row, qpos, previous, value)
        elif entry['kind'] == 'split':
            previous, following = _split_bounds(t, entry, curve_V)
            if not teacher:
                value = result.split(qpos, heads[h], previous, following, t.split_defaults[entry['field']])
            d = _split_decision(t, heads[h], query, v_row, qpos, previous, following, value, entry['field'])
        else:
            if not teacher:
                value = result.tone(qpos)
            kind, ints, floats = _censored_normal_law(heads[h], float(value))
            d = Decision('V', query, v_row, qpos, kind, ints, floats, None, value, None, None)
        decisions.append(d)
        curve_V[plan_index] = value
    try:
        calls = {key: {'op': key[0], 'params': params[key]} for key in params}
        for call in _curve_materialize(t, curve_selections, curve_G, curve_V, curve_v_plan):
            target = -1 if 'target' not in call['params'] else t.aliases.index(call['params']['target'])
            key = (call['op'], target)
            if key in calls:
                raise EngineHeld('curve/native materialization slot collision')
            calls[key] = call
        program = structural + [calls[key] for key in sorted(calls)]
    except EngineHeld:
        raise
    except ValueError as error:
        log.invalid_reason = 'complete_native_validation: ' + str(error)
        return _finish(log, 'invalid')
    log.program = program
    if validate_final is not None:
        reason = validate_final(program)
        if reason is not None:
            log.invalid_reason = reason
            return _finish(log, 'invalid')
        return _finish(log, 'complete')
    return _finish(log, 'pending_validation')


def _finish(log, terminal):
    log.terminal = terminal
    return log


def validate_program(schema, renderer):
    """Final native checks of the engine: schema, definitions, normalize."""
    from policy_masks_v3 import definitions
    from policy_tools_v4.validation import validate

    def check(program):
        try:
            validate({'calls': program}, schema)
            definitions(program)
            renderer.normalize(copy.deepcopy(program))
        except ValueError as error:
            return 'complete_native_validation: ' + str(error)
        return None
    return check


# ---------------------------------------------------------------- profile pieces

def _fieldset_observed(t, op, fields):
    if op == 'hsl':
        return tuple(field in fields for field in t.hsl_fields)
    return tuple(fields)


def _fieldset_selected(t, op, value):
    value = tuple(value)
    if op == 'hsl':
        if len(value) != len(t.hsl_fields) or not any(value):
            raise EngineHeld('complete nonempty actual HSL boolean vector required')
        return tuple(field for field, on in zip(t.hsl_fields, value) if on)
    return value


def _bound_counts(t, selected, curve_selections, curve_G, masks, noncurve_points, unresolved):
    """Arguments of the curve-aware completion bound (phase_bound)."""
    points = 0
    for sel in curve_selections:
        for channel in sel['channels'] or ():
            vector = curve_G.get((sel['target_slot'], channel))
            points += sum(vector) if vector is not None else t.curve_minimum
    calls = sum(op != 'curves' for op, _ in selected) + sum(sel['present'] for sel in curve_selections)
    return {'operation_calls': calls, 'masks': masks, 'fixed_points': noncurve_points + points,
            'unresolved': tuple(unresolved)}


def _fits(counts):
    minimal = sum(3 if kind == 'polygon' else 1 for kind in counts['unresolved'])
    return (counts['operation_calls'] + counts['masks'] <= LIMITS['calls']
            and counts['fixed_points'] + minimal <= LIMITS['points'] and counts['masks'] <= LIMITS['masks'])


def lean_layout(spec, schema, *, mask_slot):
    """policy_mask_layout_v1.encode_mask_layout without its hashing.

    Same traversal, query order, constraint remap and template; the schema and
    runtime validation checks are kept (they raise exactly where the original
    does). The digest-only fields (schema/spec/projection sha256) are omitted.
    """
    from policy_masks_v3 import MAX_DEPTH as DEPTH, MAX_POINTS, point_count, validate as validate_runtime
    from policy_probability_v1.audit_support import resolve
    from policy_tools_v4.validation import validate
    from policy_mask_layout_v1.layout import MARKER
    validate(spec, schema['$defs']['mask0'], schema)
    validate_runtime(spec)
    if point_count(spec) > MAX_POINTS:
        raise ValueError('mask exceeds actual physical point cap')
    queries = []
    current_kind = [None]

    def visit(value, definition, path, tree_path, field, record, component, ordered_parent=None):
        definition = resolve(value, definition, schema)
        if definition.get('type') == 'number' or definition.get('type') == 'boolean' and field == 'erase':
            if not field:
                raise ValueError('geometry scalar has no field identity')
            field_identity = ('dab_' if 'dabs' in path else '') + field
            head = 'mask_' + current_kind[0] + '_' + field_identity
            key = {'head': head, 'operation': 'mask', 'target_slot': mask_slot, 'tree_path': list(tree_path),
                   'record_index': record, 'component_index': component}
            support = ({'kind': 'boolean'} if definition['type'] == 'boolean' else
                       {'kind': 'bounded_number', 'low': definition['minimum'], 'high': definition['maximum']})
            entry = {'stage': 'G', 'query': key, 'json_path': list(path), 'value': value, 'support': support}
            if current_kind[0] == 'luminance' and field == 'range':
                entry['constraint'] = {'kind': 'nondecreasing_conditional_censoring', 'previous_query_index': ordered_parent,
                                       'first_lower': 0, 'upper': 1, 'tie_atom': True,
                                       'collapsed_interval': 'forced_unscored'}
            index = len(queries)
            queries.append(entry)
            return {MARKER: index}
        if type(value) is list:
            result, previous = [], None
            fixed = definition.get('minItems') == definition.get('maxItems') and definition.get('maxItems', 5) <= 4
            prefix_items = definition.get('prefixItems', [])
            for i, item in enumerate(value):
                item_def = prefix_items[i] if i < len(prefix_items) else definition['items']
                result.append(visit(item, item_def, path + (i,), tree_path, field, record if fixed else i,
                                    i if fixed else component, previous))
                if current_kind[0] == 'luminance' and field == 'range':
                    previous = len(queries) - 1
            return result
        if type(value) is dict:
            properties = definition['properties']
            return {k: visit(v, properties[k], path + (k,), tree_path, k if k != 'spec' else field, record, component)
                    for k, v in value.items()}
        if definition.get('type') == 'boolean' or 'const' in definition or 'enum' in definition:
            return copy.deepcopy(value)
        raise ValueError('unmapped present mask field; no silent dropping')

    def node(value, depth, tree_path, path):
        if depth > DEPTH:
            raise ValueError('actual combine depth exceeded')
        definition = resolve(value, schema['$defs']['mask' + str(depth)], schema)
        kind = value['kind']
        result = {}
        for field, item in value.items():
            if field == 'components':
                result[field] = [{'mode': child['mode'], 'spec': node(child['spec'], depth + 1, tree_path + (i,),
                                                                       path + ('components', i, 'spec'))}
                                 for i, child in enumerate(item)]
            else:
                current_kind[0] = kind
                result[field] = visit(item, definition['properties'][field], path + (field,), tree_path, field, 0, 0)
        return result

    template = node(spec, 0, (), ())
    order = sorted(range(len(queries)), key=lambda i: (queries[i]['query']['tree_path'], queries[i]['query']['head'],
                                                        queries[i]['query']['record_index'],
                                                        queries[i]['query']['component_index']))
    remap = {old: new for new, old in enumerate(order)}
    canonical = [queries[old] for old in order]
    for entry in canonical:
        if 'constraint' in entry and entry['constraint']['previous_query_index'] is not None:
            entry['constraint']['previous_query_index'] = remap[entry['constraint']['previous_query_index']]
    keys = {(q['query']['head'], tuple(q['query']['tree_path']), q['query']['record_index'],
             q['query']['component_index']) for q in canonical}
    if len(keys) != len(canonical):
        raise ValueError('distinct original fields collided at one G query address')

    def renumber(value):
        if type(value) is dict:
            if len(value) == 1 and MARKER in value:
                return {MARKER: remap[value[MARKER]]}
            return {k: renumber(v) for k, v in value.items()}
        if type(value) is list:
            return [renumber(v) for v in value]
        return value
    return {'mask_slot': mask_slot, 'template': renumber(template), 'queries': canonical,
            'physical_points': point_count(spec)}


def _scaffolds(t, structure):
    """structure_scaffolds without the re-projection check."""
    registry = t.structure
    by_address = {(r['mask_slot'], tuple(r['tree_path'])): r for r in structure['nodes']}

    def numeric_shape(definition):
        if definition.get('type') == 'number':
            return (definition['minimum'] + definition['maximum']) / 2
        if definition.get('type') == 'boolean':
            return False
        if definition.get('type') == 'array' and definition['minItems'] == definition['maxItems']:
            return [numeric_shape(definition['items']) for _ in range(definition['minItems'])]
        raise EngineHeld('unmapped private geometry shape; no invented executed controls')

    def build(slot, path):
        row = by_address[(slot, path)]
        kind = row['kind']
        key = kind + '_' + row['color_source'] if kind == 'color' else kind
        props = registry.variants[key]['properties']
        result = {}
        for field in row['present_fields']:
            if field == 'kind':
                result[field] = kind
            elif field == 'invert':
                result[field] = row['inversion']['value']
            elif field == 'components':
                result[field] = [{'mode': by_address[(slot, path + (i,))]['incoming_mode'],
                                  'spec': build(slot, path + (i,))} for i in range(row['record_count'])]
            elif field == 'points':
                result[field] = [numeric_shape(props[field]['items']) for _ in range(row['record_count'])]
            elif field == 'dabs':
                dab_props = props[field]['items']['properties']
                result[field] = [{f: numeric_shape(dab_props[f]) for f in fields} for fields in row['dab_fields']]
            else:
                result[field] = numeric_shape(props[field])
        return result
    return [build(slot, ()) for slot in range(structure['mask_count'])]


def _materialize_mask(t, layout, values):
    """GeometryEvents.materialize without its identity checks."""
    from policy_mask_layout_v1.layout import MARKER
    from policy_masks_v3 import MAX_POINTS, point_count, validate as native_validate
    from policy_tools_v4.validation import validate

    def fill(value):
        if type(value) is dict:
            if len(value) == 1 and MARKER in value:
                return copy.deepcopy(values[value[MARKER]])
            return {k: fill(v) for k, v in value.items()}
        if type(value) is list:
            return [fill(v) for v in value]
        return copy.deepcopy(value)
    if len(values) != len(layout['queries']):
        raise EngineHeld('complete G value vector required')
    spec = fill(layout['template'])
    validate(spec, t.schema['$defs']['mask0'], t.schema)
    native_validate(spec)
    if point_count(spec) != layout['physical_points'] or point_count(spec) > MAX_POINTS:
        raise ValueError('G values changed fixed physical record structure')
    return spec


def _luminance_decision(head, query, row, qpos, previous, value):
    """LuminanceCensoring(previous, mean, log_scale)."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise EngineHeld('finite luminance threshold required')
    forced = previous == 1.
    floats = [float(previous), float(value), 0., 0., 0., 0., 0., 0.]
    return Decision('G', query, row, qpos, -1 if forced else K_LUM, [0, 0, 0, 0], floats, None, value,
                    _feature(head, float(value)), None)


def _curve_y_decision(t, head, query, row, qpos, previous, value):
    """ordered_integer_category(raw, low=0, high=255, previous)."""
    lower = 0 if previous is None else previous
    if type(value) is not int or not lower <= value <= t.curve_positions - 1:
        raise EngineHeld('curve y outside its ordered support')
    n = t.curve_positions - lower
    return Decision('V', query, row, qpos, -1 if n == 1 else K_CAT, [lower, value, 0, 0], None, None, value, None,
                    None)


def _split_bounds(t, entry, curve_V):
    """PreparedSplits._bounds for the actual target's selected split fields."""
    fields = t.split_fields
    field_index = fields.index(entry['field'])
    selected = entry['split_fields']
    if field_index == 0:
        previous = t.split_low - 1.
    else:
        field = fields[field_index - 1]
        previous = curve_V[entry['previous_splits'][field]] if field in selected else t.split_defaults[field]
    following = next((t.split_defaults[f] for f in fields[field_index + 1:] if f not in selected), None)
    if following is None:
        following = t.split_high if any(f in selected for f in fields[field_index + 1:]) else t.split_high + 1.
    if (type(previous) not in (int, float) or not math.isfinite(previous)
            or field_index and not t.split_low <= previous < min(following, t.split_high)):
        raise EngineHeld('actual previous split cannot extend to a legal native suffix')
    return float(previous), float(following)


def _split_decision(t, head, query, row, qpos, previous, following, value, field):
    """ConditionalCensoredNormal(CensoredNormal(1, 99, default), previous, following)."""
    if type(value) not in (int, float) or not math.isfinite(value) or not previous < value < following:
        raise EngineHeld('split value outside its strict neighbours')
    low, high = float(t.split_low), float(t.split_high)
    default = float(t.split_defaults[field])
    floats = [low, high, float(value), default, 0., previous, following, 0.]
    atoms = [a for a in dict.fromkeys((low, high, default)) if previous < a < following]
    normal = max(low, previous) < min(high, following)
    forced = len(atoms) + int(normal) == 1 and not normal
    return Decision('V', query, row, qpos, -1 if forced else K_CCNORM, [1, 0, 0, 0], floats, None, value, None, None)


def _curve_v_plan(t, curve_selections, curve_G):
    """CurveProgramRegistry._V_plan with structural keys instead of event paths."""
    plan = []
    split_fields_all = t.split_fields
    for sel in t.curves._selections(curve_selections):
        slot, fields = sel['target_slot'], sel['fields']
        for field in t.tone_fields:
            if field in fields:
                plan.append({'kind': 'tone', 'field': field, 'target_slot': slot, 'record': 0, 'component': 0,
                             'head': 'coverage_curves_' + field})
        previous_splits = {}
        split_selected = tuple(f for f in split_fields_all if f in fields)
        for field in split_fields_all:
            if field in fields:
                plan.append({'kind': 'split', 'field': field, 'target_slot': slot, 'record': 0, 'component': 0,
                             'head': 'coverage_curves_' + field, 'split_fields': split_selected,
                             'previous_splits': dict(previous_splits)})
                previous_splits[field] = len(plan) - 1
        for channel in sel['channels'] or ():
            previous = None
            component = t.channels.index(channel)
            for x, chosen in enumerate(curve_G[(slot, channel)]):
                if chosen:
                    plan.append({'kind': 'point_y', 'channel': channel, 'x': x, 'target_slot': slot, 'record': x,
                                 'component': component, 'head': 'coverage_curve_y', 'previous': previous,
                                 'g_key': (slot, channel)})
                    previous = len(plan) - 1
    return plan


def _curve_materialize(t, curve_selections, curve_G, curve_V, plan):
    """CurveProgramRegistry._materialize from structural plan indices."""
    from policy_curve_events_v1.events import _points as check_curve_points
    from policy_tools_v4.validation import validate
    native = t.curve_events._native
    calls = []
    for sel in t.curves._selections(curve_selections):
        if not sel['present']:
            continue
        params = {field: {} for field in sel['fields'] if field == 'curves'}
        if 'curves' in params:
            params['curves'] = {channel: [] for channel in sel['channels']}
        if sel['target_slot'] >= 0:
            params['target'] = t.aliases[sel['target_slot']]
        for index, entry in enumerate(plan):
            if entry['target_slot'] != sel['target_slot']:
                continue
            value = copy.deepcopy(curve_V[index])
            if entry['kind'] == 'point_y':
                params['curves'][entry['channel']].append([entry['x'], value])
            else:
                params[entry['field']] = value
        call = {'op': 'curves', 'params': params}
        validate({'calls': [call]}, t.schema)
        native(params)
        for points in params.get('curves', {}).values():
            check_curve_points(points)      # project_curve's checks, without its digests
        calls.append(call)
    return calls


def _raster_rows(body):
    if body is None:
        return None
    return [(row['slot'], tuple(float(v) for v in row['features'])) for row in body['masks']]


# ---------------------------------------------------------------- event paths (teacher/export only)

def _event_path(stage, head, operation, target, tree_path=(), record=0, component=0):
    from policy_decoder_v1 import QueryKey
    return QueryKey(head, operation, target, tree_path=tuple(tree_path), record_index=record,
                    component_index=component).event_path(stage)


def _curve_s_path(slot):
    return _event_path('S', 'curves_channels', 'curves', slot)


def _curve_g_path(slot, channel):
    from policy_edit_coverage_v1.compiler import CHANNELS
    return _event_path('G', 'coverage_curve_x', 'curves', slot, component=CHANNELS.index(channel))


def _curve_v_path(entry):
    return _event_path('V', entry['head'], 'curves', entry['target_slot'], record=entry['record'],
                       component=entry['component'])


# ---------------------------------------------------------------- record compile

def compile_log(t, log, *, pair_id=None):
    """Decision log -> the same record arrays as records.compile_result."""
    heads, op_index, head_index = t.heads, t.op_index, t.head_index
    q_rows, p_rows, p_scalar, p_bits, p_bits_off = [], [], [], [], [0]
    row_stage, row_q, row_p, row_k, k_slot, k_feat = [], [], [], [], [], []

    def query_row(query):
        head, op, target, tree, record, component = query
        return [head_index[head], op_index[op], target + 1, record, component, len(tree),
                *tree, *([-1] * (MAX_DEPTH - len(tree)))]
    for stage, queries, prefix_len, raster in log.plans:
        row_stage.append(STAGES.index(stage))
        row_q.append(len(queries))
        q_rows.extend(query_row(q) for q in queries)
        row_p.append(prefix_len)
        for index in log.prefix[:prefix_len]:
            d = log.decisions[index]
            fkind, findex, scalar, bits = d.feature
            p_rows.append(query_row(d.query) + [STAGES.index(d.stage), fkind, findex])
            p_scalar.append(scalar)
            if bits is not None:
                p_bits.extend(bits)
            p_bits_off.append(len(p_bits))
        masks = raster if stage == 'V' and raster is not None else []
        row_k.append(len(masks))
        for slot, features in masks:
            k_slot.append(slot)
            k_feat.append(list(features))
    ev = {'row': [], 'qpos': [], 'group': [], 'kind': [], 'int': [], 'float': [], 'bits': [], 'bits_off': [0]}
    counts = dict.fromkeys(GROUPS, 0)
    for d in log.decisions:
        if d.kind < 0:
            continue
        ev['row'].append(d.row)
        ev['qpos'].append(d.qpos)
        group = _group(d.stage)
        ev['group'].append(GROUPS.index(group))
        ev['kind'].append(d.kind)
        ints = list(d.ints)
        floats = list(d.floats) if d.floats is not None else [0.] * 8
        if d.kind == K_CAT:
            # [start, target] with target indexing the full head row; ordered
            # curve y laws are the trailing slice previous..255.
            ints = [d.ints[0], d.ints[1], 0, 0]
        elif d.kind == K_CARD:
            ints = [d.ints[0], d.ints[1], 0, 0]
            ev['bits'].extend(d.bits)
        elif d.kind == K_CCNORM:
            ints = [1, 0, 0, 0]
        ev['int'].append(ints)
        ev['float'].append(floats)
        ev['bits_off'].append(len(ev['bits']))
        counts[group] += 1
    record = {
        'version': RECORD_VERSION, 'pair_id': pair_id if pair_id is not None else log.pair_id,
        'head_names': [h.name for h in heads],
        'operation_names': [op.name for op in t.config.operations],
        'row_stage': np.asarray(row_stage, np.int8),
        'row_q': np.asarray(row_q, np.int32),
        'row_p': np.asarray(row_p, np.int32),
        'row_k': np.asarray(row_k, np.int32),
        'q': np.asarray(q_rows, np.int32).reshape(-1, QUERY_FIELDS),
        'p': np.asarray(p_rows, np.int32).reshape(-1, PREFIX_FIELDS),
        'p_scalar': np.asarray(p_scalar, np.float64),
        'p_bits': np.asarray(p_bits, np.bool_),
        'p_bits_off': np.asarray(p_bits_off, np.int64),
        'k_slot': np.asarray(k_slot, np.int32),
        'k_feat': np.asarray(k_feat, np.float64).reshape(-1, 12),
        'e_row': np.asarray(ev['row'], np.int32),
        'e_qpos': np.asarray(ev['qpos'], np.int32),
        'e_group': np.asarray(ev['group'], np.int8),
        'e_kind': np.asarray(ev['kind'], np.int8),
        'e_int': np.asarray(ev['int'], np.int64).reshape(-1, 4),
        'e_float': np.asarray(ev['float'], np.float64).reshape(-1, 8),
        'e_bits': np.asarray(ev['bits'], np.bool_),
        'e_bits_off': np.asarray(ev['bits_off'], np.int64),
        'group_counts': np.asarray([counts[g] for g in GROUPS], np.int32),
    }
    return record


# ---------------------------------------------------------------- trace export (validation)

def export_trace(t, log, *, grammar_sha256):
    """The engine's exact TraceSession receipt for this rollout (for replay)."""
    from action_units_v2 import digest
    from action_units_v2.contract import clone
    from policy_probability_v1.trace import VERSION, code_identity, completion_bound
    steps = []
    checkpoints = list(log.checkpoints)
    cursor = 0
    for i, d in enumerate(log.decisions):
        while cursor < len(checkpoints) and checkpoints[cursor][0] == i:
            steps.append(_checkpoint_step(checkpoints[cursor], completion_bound))
            cursor += 1
        head, op, target, tree, record, component = d.query
        steps.append({'kind': 'event', 'path': _event_path(d.stage, head, op, target, tree, record, component),
                      'stage': d.stage, 'value': _json_value(d.value), 'scored': d.kind >= 0,
                      'distribution_contract': _contract(t, d)})
    while cursor < len(checkpoints):
        steps.append(_checkpoint_step(checkpoints[cursor], completion_bound))
        cursor += 1
    status = 'stopped' if log.terminal == 'stopped' else 'complete'
    body = {'schema': VERSION, 'grammar_sha256': grammar_sha256, 'code_sha256': code_identity(),
            'steps': clone(steps), 'status': status}
    return {**body, 'trace_sha256': digest(body)}


def _checkpoint_step(checkpoint, completion_bound):
    _, stage, counts = checkpoint
    packet = completion_bound(dict(LIMITS), operation_calls=counts['operation_calls'], masks=counts['masks'],
                              fixed_points=counts['fixed_points'], unresolved=counts['unresolved'])
    return {'kind': 'checkpoint', 'stage': stage, 'packet': packet}


def _json_value(value):
    return copy.deepcopy(value)


def _contract(t, d):
    """policy_probability_v1.trace.distribution_contract of the decision's law."""
    head = t.heads[t.head_index[d.query[0]]]
    special = t.special[t.head_index[d.query[0]]]
    if d.stage == 'V' and special == LAW_CURVE_Y:
        return {'kind': 'categorical', 'values': list(range(d.ints[0], t.curve_positions))}
    if d.stage == 'V' and special == LAW_SPLIT:
        f = d.floats
        base = _normal_contract(f[0], f[1], (f[3],))
        return {'kind': 'strict_neighbour_conditioned_measure', 'base': base, 'previous': f[5], 'following': f[6]}
    if d.stage == 'G' and special == LAW_LUMINANCE:
        return {'kind': 'ordered_luminance_censoring', 'previous': d.floats[0],
                'original_domain': [0, 1], 'scale_floor_fraction_of_original_range': .001,
                'measure': 'original-unit Lebesgue density plus actual lower-tie/upper atoms; collapsed support forced',
                'normalized_coordinates': 'original field range, not conditional interval'}
    if head.kind == 'presence':
        return {'kind': 'presence_bernoulli', 'values': [False, True]}
    if head.kind == 'categorical':
        return {'kind': 'categorical', 'values': copy.deepcopy(head.values)}
    if head.kind == 'knot_vector':
        return {'kind': 'conditional_knot_vector', 'slots': head.size, 'minimum': head.minimum,
                'maximum': head.maximum}
    if head.kind == 'uniform_integer':
        return {'kind': 'fixed_uniform_integer', 'low': head.low, 'high': head.high}
    return _normal_contract(float(head.low), float(head.high), head.defaults)


def _normal_contract(low, high, defaults):
    return {'kind': 'censored_normal_with_default_atoms', 'low': float(low), 'high': float(high),
            'defaults': tuple(dict.fromkeys(float(v) for v in defaults)), 'scale_floor_fraction': .001,
            'measure': 'original-unit Lebesgue density plus distinct boundary/default atoms'}
