"""Compile one teacher-forced trace into flat arrays, once per original.

Teacher forcing makes every stage's queries, committed prefixes, laws and
targets functions of the original program alone, so the old engine is run once
per original (preprocessing) and its own published result is compiled here:

  result['plans']               per decoder forward: stage, queries, prefixes
  result['trace']['steps']      per decision: path, stage, value, scored, law
  result['raster_observation']  V-stage mask features from the real renderer

Nothing here depends on decoder outputs. ``verify_scores`` re-scores the
compiled events against the old engine's own raw outputs and losses, so every
compiled original carries a check against the reference implementation.
"""
from __future__ import annotations

import math

import numpy as np

STAGES = ('S', 'T1', 'T2', 'T3', 'T4', 'G', 'V')
GROUPS = ('S', 'T', 'G', 'V')
KINDS = ('bernoulli', 'categorical', 'cardinality', 'uniform', 'censored_normal',
         'conditional_censored_normal', 'luminance')
MAX_DEPTH = 4          # policy_masks_v3.MAX_DEPTH
MAX_DEFAULTS = 2       # widest default-atom set the compiler accepts
QUERY_FIELDS = 6 + MAX_DEPTH   # head, op, target+1, record, component, tree_len, tree[0..3]
PREFIX_FIELDS = QUERY_FIELDS + 3  # + prefix stage, feature kind, feature index
FEATURE_INDEX, FEATURE_SCALAR, FEATURE_BITS = 0, 1, 2
RECORD_VERSION = 'fast-teacher-record/1'

_INDEX_CACHE = {}


def _group(stage):
    return 'T' if stage.startswith('T') else stage


def _canonical():
    from action_units_v2 import canonical
    return canonical


def _value_index(head, value):
    """Index of value in head.values by canonical equality (cached per head)."""
    key = (head.name, len(head.values))
    table = _INDEX_CACHE.get(key)
    if table is None:
        canonical = _canonical()
        table = {canonical(v): i for i, v in enumerate(head.values)}
        _INDEX_CACHE[key] = table
    return table[_canonical()(value)]


def _query_row(query, heads, operations):
    tree = tuple(query['tree_path'])
    if len(tree) > MAX_DEPTH:
        raise ValueError('tree path deeper than MAX_DEPTH')
    return [heads[query['head']], operations[query['operation']], query['target_slot'] + 1,
            query['record_index'], query['component_index'], len(tree),
            *tree, *([-1] * (MAX_DEPTH - len(tree)))]


def _prefix_feature(head, value):
    """SharedDecoder head.value_features as (kind, index, scalar, bits)."""
    if head.kind == 'categorical':
        return FEATURE_INDEX, _value_index(head, value), 0., None
    if head.kind == 'knot_vector':
        bits = tuple(bool(v) for v in value)
        if len(bits) != head.size:
            raise ValueError('knot prefix width differs from head size')
        return FEATURE_BITS, 0, 0., bits
    if head.kind == 'presence':
        return FEATURE_SCALAR, 0, float(int(value)), None
    span = head.high - head.low
    return FEATURE_SCALAR, 0, (0. if span == 0 else (value - head.low) / span), None


def _event_constants(contract, value, head):
    """Map one trace distribution contract to (kind, ints[4], floats[8], bits)."""
    kind = contract['kind']
    ints, floats, bits = [0] * 4, [0.] * 8, None
    width = head.output_width
    if kind == 'presence_bernoulli':
        if type(value) is not bool:
            raise ValueError('presence value must be literal bool')
        ints[0] = 1 if value else -1
        return 'bernoulli', ints, floats, bits
    if kind == 'categorical':
        values = list(contract['values'])
        start = width - len(values)
        if start < 0:
            raise ValueError('categorical support wider than head')
        if start == 0:
            index = _value_index(head, value)
        else:
            lower = values[0]
            if (type(value) is not int or values != list(range(lower, lower + len(values)))
                    or not lower <= value < lower + len(values)):
                raise ValueError('sliced categorical must be an ordered integer range')
            index = value - lower
        ints[0], ints[1] = start, start + index
        return 'categorical', ints, floats, bits
    if kind == 'conditional_knot_vector':
        bits = tuple(bool(v) for v in value)
        if len(bits) != contract['slots'] or contract['slots'] != width:
            raise ValueError('knot vector width differs from contract/head')
        ints[0], ints[1] = contract['minimum'], contract['maximum']
        return 'cardinality', ints, floats, bits
    if kind == 'fixed_uniform_integer':
        low, high = contract['low'], contract['high']
        floats[0] = -math.log(high - low + 1)
        return 'uniform', ints, floats, bits
    if kind == 'censored_normal_with_default_atoms':
        defaults = tuple(float(v) for v in contract['defaults'])
        expected = 2 + (1 + len(defaults) if defaults else 0)
        if expected != width or len(defaults) > MAX_DEFAULTS:
            raise ValueError('censored normal head width/defaults differ')
        floats[:3] = [float(contract['low']), float(contract['high']), float(value)]
        floats[3:3 + len(defaults)] = defaults
        ints[0] = len(defaults)
        return 'censored_normal', ints, floats, bits
    if kind == 'strict_neighbour_conditioned_measure':
        base = contract['base']
        if base['kind'] != 'censored_normal_with_default_atoms':
            raise ValueError('conditional base must be a censored normal')
        defaults = tuple(float(v) for v in base['defaults'])
        if not defaults or 3 + len(defaults) != width or len(defaults) > MAX_DEFAULTS:
            raise ValueError('split head width/defaults differ')
        floats[:3] = [float(base['low']), float(base['high']), float(value)]
        floats[3:3 + len(defaults)] = defaults
        floats[5], floats[6] = float(contract['previous']), float(contract['following'])
        ints[0] = len(defaults)
        return 'conditional_censored_normal', ints, floats, bits
    if kind == 'ordered_luminance_censoring':
        if width != 2:
            raise ValueError('luminance head must have mean/log-scale outputs')
        floats[0], floats[1] = float(contract['previous']), float(value)
        return 'luminance', ints, floats, bits
    raise ValueError('unknown distribution contract: ' + str(kind))


def compile_result(result, decoder_config, *, pair_id, tokens=None):
    """Old-engine teacher-forced result -> compact record (numpy arrays).

    ``tokens`` optionally carries the exact processor outputs (input_ids,
    image_grid_thw) for the editor context of this original.
    """
    from policy_decoder_v1 import QueryKey
    if result.get('terminal') != 'complete' or not result.get('executable'):
        raise ValueError('only complete executable originals are compiled')
    head_specs = {h.name: h for h in decoder_config.heads}
    heads = {h.name: i for i, h in enumerate(decoder_config.heads)}
    operations = {op.name: i for i, op in enumerate(decoder_config.operations)}
    rows = {'stage': [], 'q': [], 'p': [], 'k': []}
    q_rows, p_rows, p_scalar, p_bits, p_bits_off = [], [], [], [], [0]
    k_slot, k_feat = [], []
    paths = {}
    raster = result.get('raster_observation')
    for row, plan in enumerate(result['plans']):
        stage = plan['stage']
        queries = plan['queries']
        if not queries:
            raise ValueError('plans only record forwards with queries')
        rows['stage'].append(STAGES.index(stage))
        rows['q'].append(len(queries))
        for position, query in enumerate(queries):
            q_rows.append(_query_row(query, heads, operations))
            key = dict(query)
            key['tree_path'] = tuple(key['tree_path'])
            path = QueryKey(**key).event_path(stage)
            if path in paths:
                raise ValueError('duplicate event path across plans')
            paths[path] = (row, position, query['head'])
        prefixes = plan['prior_events']
        rows['p'].append(len(prefixes))
        for prefix in prefixes:
            query = prefix['query']
            head = head_specs[query['head']]
            fkind, findex, scalar, bits = _prefix_feature(head, prefix['value'])
            p_rows.append(_query_row(query, heads, operations)
                          + [STAGES.index(prefix['stage']), fkind, findex])
            p_scalar.append(scalar)
            if bits is not None:
                p_bits.extend(bits)
            p_bits_off.append(len(p_bits))
        masks = raster['masks'] if stage == 'V' and raster is not None else []
        rows['k'].append(len(masks))
        for mask in masks:
            k_slot.append(mask['slot'])
            k_feat.append([float(v) for v in mask['features']])
    # Map every decision to the forward output it was scored on, exactly as the
    # engine does. S/T decisions read raw = bank[(operation, slot, tree, head)]
    # from that stage's forward (the last query with that key), and several
    # node-shared decisions (e.g. dab fields) can share one output while their
    # event paths carry their own record index; G/V decisions use their own
    # query's output, which the event path identifies.
    row_of_stage, banks = {}, {}
    for row, plan in enumerate(result['plans']):
        row_of_stage[plan['stage']] = row
        if plan['stage'] == 'S' or plan['stage'].startswith('T'):
            banks[row] = {(q['operation'], q['target_slot'], tuple(q['tree_path']), q['head']): position
                          for position, q in enumerate(plan['queries'])}
    steps = [step for step in result['trace']['steps'] if step['kind'] == 'event']
    committed = [step for step in steps if step['stage'] != 'V']
    literal = result['literal_prefix']
    if len(committed) != len(literal):
        raise ValueError('committed prefix differs from non-V trace decisions')
    located = {}
    for step, decision in zip(committed, literal):
        stage = decision.stage if hasattr(decision, 'stage') else decision['stage']
        query = decision.query if hasattr(decision, 'query') else decision['query']
        query = query if isinstance(query, dict) else {f: getattr(query, f) for f in
                ('head', 'operation', 'target_slot', 'tree_path', 'record_index', 'component_index')}
        if stage != step['stage']:
            raise ValueError('committed prefix order differs from trace order')
        if stage == 'S' or stage.startswith('T'):
            row = row_of_stage[stage]
            key = (query['operation'], query['target_slot'], tuple(query['tree_path']), query['head'])
            located[id(step)] = (row, banks[row][key], query['head'])
    events = {'row': [], 'qpos': [], 'group': [], 'kind': [], 'int': [], 'float': [],
              'bits': [], 'bits_off': [0]}
    counts = dict.fromkeys(GROUPS, 0)
    for step in steps:
        if not step['scored']:
            continue
        row, position, head_name = located.get(id(step)) or paths[step['path']]
        if STAGES[rows['stage'][row]] != step['stage']:
            raise ValueError('event stage differs from its plan')
        kind, ints, floats, bits = _event_constants(step['distribution_contract'], step['value'],
                                                    head_specs[head_name])
        events['row'].append(row)
        events['qpos'].append(position)
        events['group'].append(GROUPS.index(_group(step['stage'])))
        events['kind'].append(KINDS.index(kind))
        events['int'].append(ints)
        events['float'].append(floats)
        if bits is not None:
            events['bits'].extend(bits)
        events['bits_off'].append(len(events['bits']))
        counts[_group(step['stage'])] += 1
    expected = result['scores']['stage_event_counts']
    if {g: n for g, n in counts.items() if n} != dict(expected):
        raise ValueError('compiled scored event counts differ from the trace scores')
    record = {
        'version': RECORD_VERSION, 'pair_id': pair_id,
        'head_names': [h.name for h in decoder_config.heads],
        'operation_names': [op.name for op in decoder_config.operations],
        'row_stage': np.asarray(rows['stage'], np.int8),
        'row_q': np.asarray(rows['q'], np.int32),
        'row_p': np.asarray(rows['p'], np.int32),
        'row_k': np.asarray(rows['k'], np.int32),
        'q': np.asarray(q_rows, np.int32).reshape(-1, QUERY_FIELDS),
        'p': np.asarray(p_rows, np.int32).reshape(-1, PREFIX_FIELDS),
        'p_scalar': np.asarray(p_scalar, np.float64),
        'p_bits': np.asarray(p_bits, np.bool_),
        'p_bits_off': np.asarray(p_bits_off, np.int64),
        'k_slot': np.asarray(k_slot, np.int32),
        'k_feat': np.asarray(k_feat, np.float64).reshape(-1, 12),
        'e_row': np.asarray(events['row'], np.int32),
        'e_qpos': np.asarray(events['qpos'], np.int32),
        'e_group': np.asarray(events['group'], np.int8),
        'e_kind': np.asarray(events['kind'], np.int8),
        'e_int': np.asarray(events['int'], np.int64).reshape(-1, 4),
        'e_float': np.asarray(events['float'], np.float64).reshape(-1, 8),
        'e_bits': np.asarray(events['bits'], np.bool_),
        'e_bits_off': np.asarray(events['bits_off'], np.int64),
        'group_counts': np.asarray([counts[g] for g in GROUPS], np.int32),
        'reference_sft_loss': float(result['scores']['sft_loss'].detach()),
        'reference_whole_log_prob': float(result['scores']['whole_log_prob'].detach()),
    }
    if tokens is not None:
        record['input_ids'] = np.asarray(tokens['input_ids'], np.int32).reshape(-1)
        record['image_grid_thw'] = np.asarray(tokens['image_grid_thw'], np.int32).reshape(-1, 3)
    return record


def stage_raw_rows(result, record):
    """Old-engine raw outputs ordered like compiled (row, query) positions."""
    by_stage = result['stage_raws']
    rows = []
    for stage_index, count in zip(record['row_stage'], record['row_q']):
        raws = by_stage[STAGES[stage_index]]
        if len(raws) != count:
            raise ValueError('stage raw count differs from compiled row')
        rows.append(tuple(raws))
    return rows
