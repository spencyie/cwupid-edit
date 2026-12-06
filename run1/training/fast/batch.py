"""Host-side collation of compiled originals into one decoder/loss batch.

Runs in data-loader workers. Produces only index/constant arrays; the training
process copies them to the device and launches a fixed, small set of batched
kernels. Every value-dependent branch of the original laws is resolved here.

Layout conventions (all flat, record-major):
  queries   qsrc = [query embeddings (sum Q) | zero row]
  memory    msrc = [tap0 tokens | tap1 tokens | tap2 tokens (each sum T)
                    | prefix extras (sum P) | raster extras (sum K) | zero row]
  outputs   xq   = concatenation of every bucket's valid query outputs
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .records import (FEATURE_BITS, FEATURE_INDEX, FEATURE_SCALAR, GROUPS, KINDS, MAX_DEFAULTS,
                      MAX_DEPTH, QUERY_FIELDS)

N_GROUPS = len(GROUPS)
# Largest [events x summed head width] output block one banked head chunk may
# compute (elements). Heads are packed narrowest-first until a chunk would exceed it.
BANK_BUDGET = 1 << 23
# Finite stand-in for log(0) in the merged cardinality DP: logaddexp(x, SENTINEL)
# == x exactly for any realistic x, and its gradients stay finite (no inf - inf).
SENTINEL = -1e30
# Cardinality DP chunking: positions are split into chunks of about sqrt(P)
# whose success-count distributions are built in parallel, then convolved in
# turn, so the sequential depth is ~2 sqrt(P) instead of P. 0 disables.
CARD_CHUNKED = True
# EXPERIMENTAL (brush-mask test, third batch; off by default): choices removed from a categorical
# head wherever it is scored, {head index: (value columns,)}. The removed columns are treated like
# padding, so the law of every policy scored with this batch (actor and frozen reference alike) is
# renormalised over the remaining choices. rl_train --no-brush sets it for the mask-kind heads.
MASKED_CHOICES = {}

# Shared cross-attention projections (decoder.decoder_flat): keys and values of
# every memory row are projected once per decoder layer and each query row gathers
# its own (base + extras) rows of them, instead of gathering raw memory per row and
# projecting it again. False restores the per-row projection.
SHARED_KV = True
K_BERN, K_CAT, K_CARD, K_UNIF, K_CNORM, K_CCNORM, K_LUM = range(len(KINDS))


@dataclass(frozen=True)
class HeadInfo:
    name: str
    kind: str
    output_width: int
    feature_width: int
    low: float
    high: float
    defaults: tuple


@dataclass(frozen=True)
class DecoderSchema:
    """What collation needs from the live decoder (picklable for workers)."""
    heads: tuple
    operations: tuple
    memory_taps: int

    @classmethod
    def from_decoder(cls, decoder):
        return cls.from_config(decoder.config)

    @classmethod
    def from_config(cls, c):
        heads = tuple(HeadInfo(h.name, h.kind, h.output_width, h.feature_width, float(h.low),
                               float(h.high), tuple(h.defaults)) for h in c.heads)
        return cls(heads, tuple(op.name for op in c.operations), len(c.memory_layers))


def _remap(names, table, what):
    try:
        return np.asarray([table[n] for n in names], np.int64)
    except KeyError as error:
        raise ValueError('compiled ' + what + ' missing from live decoder: ' + str(error)) from None


def _buckets(lengths, *, max_ratio=1.5, max_rows=None):
    """Group row indices by query count so padding stays within max_ratio."""
    order = np.argsort(-lengths, kind='stable')
    buckets, current, top = [], [], None
    for row in order:
        n = int(lengths[row])
        if current and (top > max_ratio * max(n, 1) or (max_rows and len(current) >= max_rows)):
            buckets.append(current)
            current = []
        if not current:
            top = n
        current.append(int(row))
    if current:
        buckets.append(current)
    return buckets


def collate(records, schema, *, loss_denominator, bucket_ratio=1.5, blocks=None, block_tokens=None,
            all_outputs=False, share_s_rows=False, max_rows=None,
            bank_budget=BANK_BUDGET, census=False, kl_atoms=False):
    """Compiled records -> dict of numpy arrays describing one microbatch.

    blocks[r] names the backbone token block record r reads (default: its own).
    Several records can share one block: RL siblings of one photo share one
    backbone pass. block_tokens gives each block's token count (default: the
    records' own input_ids lengths). share_s_rows computes the S row once per
    block when every sibling's S row is identical (static S queries, no prefix,
    no raster); siblings' S events read the shared row. all_outputs scores no
    events and returns every query's head output (rollout sampling).

    census=True adds host-only per-event labels for ``training.fast.census``
    (``census_host``; each bank kind gets ``members_host``). Training batches
    leave it off and are unchanged.

    kl_atoms=True adds, per censored-normal event, its distinct atoms as groups
    of candidate terms (``kl_atom_flags`` / ``kl_atom_valid``) for the exact
    per-decision KL of ``training.fast.kl`` (diagnostics and experimental RL
    arms). Off by default: training batches are unchanged.
    """
    head_index = {h.name: i for i, h in enumerate(schema.heads)}
    op_index = {name: i for i, name in enumerate(schema.operations)}
    taps = schema.memory_taps
    B = len(records)
    if blocks is None:
        blocks = np.arange(B, dtype=np.int64)
        tokens = np.asarray([len(r['input_ids']) for r in records], np.int64)
    else:
        blocks = np.asarray(blocks, np.int64)
        tokens = np.asarray(block_tokens, np.int64)
        if len(blocks) != B or (len(blocks) and (blocks.min() < 0 or blocks.max() >= len(tokens))):
            raise ValueError('every record needs a token block')
    tok_off = np.concatenate(([0], np.cumsum(tokens)))
    total_tokens = int(tok_off[-1])

    q_parts, p_parts, row_stage, row_record, row_q, row_p, row_k = [], [], [], [], [], [], []
    p_scalar, p_bits_rows, k_feat, k_slot = [], [], [], []
    ev = {key: [] for key in ('row', 'qpos', 'group', 'kind', 'int', 'float', 'record')}
    ev_bits = []
    row_offset = 0
    for r, rec in enumerate(records):
        if rec.get('programless'):
            # rl_capture: an RL pair's record holds the photo context only. Everything that scores a
            # recorded human edit comes through here: SFT training and evaluation, RL's warmup,
            # anchor, replay, probes and injected edits.
            raise ValueError('record of pair %r has no recorded edit (a program-less RL record, '
                             'training.fast.rl_capture): it can start RL rollouts only. Teacher terms, replay, '
                             'probes and SFT need compiled SFT records' % (rec.get('pair_id'),))
        heads = _remap(rec['head_names'], head_index, 'head')
        ops = _remap(rec['operation_names'], op_index, 'operation')
        n_rows = len(rec['row_stage'])
        row_stage.append(rec['row_stage'].astype(np.int64))
        row_record.append(np.full(n_rows, r, np.int64))
        row_q.append(rec['row_q'].astype(np.int64))
        row_p.append(rec['row_p'].astype(np.int64))
        row_k.append(rec['row_k'].astype(np.int64))
        q = rec['q'].astype(np.int64).copy()
        q[:, 0] = heads[q[:, 0]]
        q[:, 1] = ops[q[:, 1]]
        q_parts.append(q)
        p = rec['p'].astype(np.int64).copy()
        if len(p):
            p[:, 0] = heads[p[:, 0]]
            p[:, 1] = ops[p[:, 1]]
        p_parts.append(p)
        p_scalar.append(rec['p_scalar'])
        off = rec['p_bits_off']
        for i in range(len(p)):
            if p[i, QUERY_FIELDS + 1] == FEATURE_BITS:
                p_bits_rows.append(rec['p_bits'][off[i]:off[i + 1]])
        k_feat.append(rec['k_feat'])
        k_slot.append(rec['k_slot'].astype(np.int64))
        n_ev = len(rec['e_kind'])
        ev['row'].append(rec['e_row'].astype(np.int64) + row_offset)
        ev['qpos'].append(rec['e_qpos'].astype(np.int64))
        ev['group'].append(rec['e_group'].astype(np.int64))
        ev['kind'].append(rec['e_kind'].astype(np.int64))
        ev['int'].append(rec['e_int'])
        ev['float'].append(rec['e_float'])
        ev['record'].append(np.full(n_ev, r, np.int64))
        boff = rec['e_bits_off']
        for i in range(n_ev):
            if rec['e_kind'][i] == K_CARD:
                ev_bits.append(rec['e_bits'][boff[i]:boff[i + 1]])
        row_offset += n_rows

    row_stage = np.concatenate(row_stage)
    row_record = np.concatenate(row_record)
    row_q, row_p, row_k = (np.concatenate(x) for x in (row_q, row_p, row_k))
    q_all = np.concatenate(q_parts)
    p_all = np.concatenate(p_parts) if p_parts else np.zeros((0, QUERY_FIELDS + 3), np.int64)
    p_scalar = np.concatenate(p_scalar)
    k_feat = np.concatenate(k_feat)
    k_slot = np.concatenate(k_slot)
    q_off = np.concatenate(([0], np.cumsum(row_q)))
    p_off = np.concatenate(([0], np.cumsum(row_p)))
    k_off = np.concatenate(([0], np.cumsum(row_k)))
    n_q, n_p, n_k = int(q_off[-1]), int(p_off[-1]), int(k_off[-1])

    # Query features: head, op, target+1, stage, record, component, tree_len, tree[0..3]
    q_stage = np.repeat(row_stage, row_q)
    q_fields = np.concatenate((q_all[:, :3], q_stage[:, None], q_all[:, 3:]), axis=1)
    p_fields = np.concatenate((p_all[:, :3], p_all[:, QUERY_FIELDS:QUERY_FIELDS + 1], p_all[:, 3:QUERY_FIELDS]), axis=1)

    # Prefix value projections: grouped by head so each head runs once.
    p_head = p_all[:, 0]
    p_kind = p_all[:, QUERY_FIELDS + 1]
    p_order = np.argsort(p_head, kind='stable')
    p_inverse = np.empty_like(p_order)
    p_inverse[p_order] = np.arange(len(p_order))
    value_groups = []
    bits_cursor = 0
    bits_index = np.cumsum(p_kind == FEATURE_BITS) - 1
    for head in np.unique(p_head):
        members = p_order[p_head[p_order] == head]
        kinds = np.unique(p_kind[members])
        if len(kinds) != 1:
            raise ValueError('one prefix feature kind per head required')
        kind = int(kinds[0])
        group = {'head': int(head), 'kind': kind, 'count': len(members)}
        if kind == FEATURE_INDEX:
            group['index'] = p_all[members, QUERY_FIELDS + 2]
        elif kind == FEATURE_SCALAR:
            group['scalar'] = p_scalar[members]
        else:
            group['bits'] = np.stack([p_bits_rows[bits_index[m]] for m in members]).astype(np.float32)
        value_groups.append(group)

    # Memory: base tokens for each row's record, then its prefixes and rasters.
    pad_q = n_q
    base_rows = taps * total_tokens
    prefix_base = base_rows
    raster_base = base_rows + n_p
    pad_m = raster_base + n_k
    n_rows = len(row_stage)
    # Shared S rows: one canonical row per block; aliases read its outputs.
    alias = np.arange(n_rows, dtype=np.int64)
    if share_s_rows:
        first = {}
        row_start = np.concatenate(([0], np.cumsum([len(r['row_stage']) for r in records])))
        for r, rec in enumerate(records):
            for local in np.flatnonzero(rec['row_stage'] == 0):
                row = int(row_start[r] + local)
                if row_p[row] or row_k[row]:
                    continue
                key = int(blocks[r])
                if key not in first:
                    first[key] = row
                    continue
                canon = first[key]
                if row_q[canon] == row_q[row] and np.array_equal(q_all[q_off[canon]:q_off[canon + 1]],
                                                                 q_all[q_off[row]:q_off[row + 1]]):
                    alias[row] = canon
    computed = np.flatnonzero(alias == np.arange(n_rows))
    buckets = []
    out_order = []
    for rows in _buckets(row_q[computed], max_ratio=bucket_ratio, max_rows=max_rows):
        rows = computed[np.asarray(rows, np.int64)]
        q_len = row_q[rows]
        m_len = taps * tokens[blocks[row_record[rows]]] + row_p[rows] + row_k[rows]
        Q, M = int(q_len.max()), int(m_len.max())
        qindex = np.full((len(rows), Q), pad_q, np.int64)
        for i, row in enumerate(rows):
            qindex[i, :q_len[i]] = np.arange(q_off[row], q_off[row + 1])
            out_order.append(qindex[i, :q_len[i]])

        def base_of(block):
            t0, t = tok_off[block], tokens[block]
            return np.concatenate([tap * total_tokens + t0 + np.arange(t) for tap in range(taps)])

        def extras_of(row):
            return np.concatenate((prefix_base + np.arange(p_off[row], p_off[row + 1]),
                                   raster_base + np.arange(k_off[row], k_off[row + 1])))
        bucket = {'qindex': qindex, 'qmask': qindex != pad_q,
                  'qflat': np.flatnonzero(qindex.reshape(-1) != pad_q)}
        mindex = np.full((len(rows), M), pad_m, np.int64)
        for i, row in enumerate(rows):
            index = np.concatenate((base_of(blocks[row_record[row]]), extras_of(row)))
            mindex[i, :len(index)] = index
        bucket.update(mindex=mindex, mmask=mindex != pad_m)
        buckets.append(bucket)
    out_order = np.concatenate(out_order) if out_order else np.zeros(0, np.int64)
    out_position = np.full(n_q, -1, np.int64)
    out_position[out_order] = np.arange(len(out_order))

    # Events -> (head, output row) plans and per-kind constants.
    e_row = np.concatenate(ev['row'])
    e_qpos = np.concatenate(ev['qpos'])
    e_group = np.concatenate(ev['group'])
    e_kind = np.concatenate(ev['kind'])
    e_int = np.concatenate(ev['int'])
    e_float = np.concatenate(ev['float'])
    e_record = np.concatenate(ev['record'])
    e_query = q_off[alias[e_row]] + e_qpos
    e_head = q_fields[e_query, 0]
    if all_outputs:
        # Every computed query's output, grouped by head in flat query order.
        head_plans, q_slot = [], np.full(n_q, -1, np.int64)
        valid = out_order[np.argsort(out_order, kind='stable')]
        for head in np.unique(q_fields[valid, 0]):
            members = valid[q_fields[valid, 0] == head]
            q_slot[members] = np.arange(len(members))
            if schema.heads[head].output_width:
                head_plans.append({'head': int(head), 'positions': out_position[members]})
        return {
            'records': B, 'tokens': tokens, 'blocks': blocks, 'loss_denominator': float(loss_denominator),
            'q_fields': q_fields, 'p_fields': p_fields, 'p_inverse': p_inverse,
            'tree_active_q': [bool((q_fields[:, 7 + d] >= 0).any()) for d in range(MAX_DEPTH)],
            'tree_active_p': [bool((p_fields[:, 7 + d] >= 0).any()) for d in range(MAX_DEPTH)] if n_p else [False] * MAX_DEPTH,
            'value_groups': value_groups, 'k_feat': k_feat, 'k_slot': k_slot,
            'buckets': buckets, 'shared_kv': SHARED_KV, 'head_plans': head_plans, 'kinds': [],
            'n_rows': n_rows, 'n_queries': n_q, 'n_prefix': n_p, 'n_raster': n_k,
            'q_off': q_off, 'q_head': q_fields[:, 0].copy(), 'q_slot': q_slot, 'row_record': row_record,
            'q_position': out_position,
        }
    order = np.lexsort((e_kind, e_head))
    head_plans = []
    event_slot = np.empty(len(order), np.int64)   # row within its head's output
    for head in np.unique(e_head[order]):
        members = order[e_head[order] == head]
        if schema.heads[head].output_width == 0:
            continue
        head_plans.append({'head': int(head), 'positions': out_position[e_query[members]]})
        event_slot[members] = np.arange(len(members))
    kinds = []
    card_index = np.cumsum(e_kind == K_CARD) - 1
    for kind in range(len(KINDS)):
        members = order[e_kind[order] == kind]
        if not len(members):
            continue
        if kind == K_CARD:
            # One DP per (positions, minimum, maximum) shape.
            shape = np.asarray([(len(ev_bits[card_index[m]]), e_int[m, 0], e_int[m, 1]) for m in members])
            parts = [members[(shape == key).all(axis=1)] for key in np.unique(shape, axis=0)]
        else:
            parts = [members]
        for part in parts:
            segments = []
            for head in np.unique(e_head[part]):
                sub = part[e_head[part] == head]
                segments.append((int(head), event_slot[sub]))
            entry = _kind_constants(kind, part, segments, e_int, e_float, ev_bits, card_index, schema)
            entry['kind'] = kind
            entry['segment'] = e_record[part] * N_GROUPS + e_group[part]
            entry['record'] = e_record[part]
            kinds.append(entry)
    counts = np.zeros(B * N_GROUPS, np.float64)
    np.add.at(counts, e_record * N_GROUPS + e_group, 1.)
    bank = _bank_plan(schema, order, e_head, e_kind, out_position[e_query], e_int, e_float, e_record,
                      e_group, ev_bits, card_index, bank_budget, census=census, kl_atoms=kl_atoms)
    extra = {}
    if census:
        positions = np.ones(len(e_kind), np.int64)
        card = np.flatnonzero(e_kind == K_CARD)
        positions[card] = [len(ev_bits[card_index[m]]) for m in card]
        extra['census_host'] = {'head': e_head, 'operation': q_fields[e_query, 1],
                                'target': q_fields[e_query, 2] - 1, 'group': e_group,
                                'stage': row_stage[e_row], 'record': e_record, 'kind': e_kind,
                                'int': e_int, 'float': e_float, 'positions': positions}
    return extra | {
        'records': B, 'tokens': tokens, 'blocks': blocks, 'loss_denominator': float(loss_denominator),
        'q_fields': q_fields, 'p_fields': p_fields, 'p_inverse': p_inverse,
        'tree_active_q': [bool((q_fields[:, 7 + d] >= 0).any()) for d in range(MAX_DEPTH)],
        'tree_active_p': [bool((p_fields[:, 7 + d] >= 0).any()) for d in range(MAX_DEPTH)] if n_p else [False] * MAX_DEPTH,
        'value_groups': value_groups, 'k_feat': k_feat, 'k_slot': k_slot,
        'buckets': buckets, 'shared_kv': SHARED_KV, 'head_plans': head_plans, 'kinds': kinds, 'bank': bank,
        'group_counts': counts, 'n_rows': n_rows, 'n_queries': n_q, 'n_prefix': n_p, 'n_raster': n_k,
        'xq_query': out_order, 'q_row': np.repeat(np.arange(n_rows), row_q),
        'q_pos': np.arange(n_q) - np.repeat(q_off[:-1], row_q), 'row_record': row_record,
        'row_alias': alias, 'rows_computed': len(computed),
    }


def _bank_plan(schema, order, e_head, e_kind, e_pos, e_int, e_float, e_record, e_group, ev_bits,
               card_index, budget, census=False, kl_atoms=False):
    """Banked head outputs and one law call per kind (see decoder.banked_*).

    chunks: groups of heads whose weights are concatenated and applied in one
      linear to the chunk's events; the output is flattened and all chunks are
      concatenated into one vector, the bank.
    kinds: one entry per law kind. ``index`` [E, C] addresses the bank;
      ``pad``/``pad_value`` replace padded columns (0 or -inf) after gathering.
    """
    widths = np.asarray([h.output_width for h in schema.heads], np.int64)
    scored = order[widths[e_head[order]] > 0]          # head-major, as the per-head path
    heads, counts = np.unique(e_head[scored], return_counts=True)
    groups, current, n_events, n_width = [], [], 0, 0
    for head, count in sorted(zip(heads.tolist(), counts.tolist()), key=lambda hc: (widths[hc[0]], hc[0])):
        width = int(widths[head])
        if current and (n_events + count) * (n_width + width) > budget:
            groups.append(current)
            current, n_events, n_width = [], 0, 0
        current.append(head)
        n_events += count
        n_width += width
    if current:
        groups.append(current)
    ev_base = np.full(len(e_head), -1, np.int64)
    chunks, base = [], 0
    for group in groups:
        offsets = np.concatenate(([0], np.cumsum(widths[group])))
        width = int(offsets[-1])
        members = [scored[e_head[scored] == head] for head in group]
        events = np.concatenate(members)
        head_offset = np.concatenate([np.full(len(m), offsets[i], np.int64) for i, m in enumerate(members)])
        ev_base[events] = base + np.arange(len(events)) * width + head_offset
        chunks.append({'heads': [int(h) for h in group], 'positions': e_pos[events], 'width': width})
        base += len(events) * width
    kinds = []
    for kind in range(len(KINDS)):
        members = order[e_kind[order] == kind]
        if not len(members):
            continue
        n = len(members)
        I, Fl = e_int[members], e_float[members]
        b, W = ev_base[members], widths[e_head[members]]
        entry = {'kind': kind, 'segment': e_record[members] * N_GROUPS + e_group[members],
                 'record': e_record[members]}
        if census:
            entry['members_host'] = members
        if kind == K_BERN:
            entry.update(index=b[:, None], sign=I[:, 0].astype(np.float64))
        elif kind == K_CAT:
            cols = np.arange(W.max())[None, :]
            pad = (cols >= W[:, None]) | (cols < I[:, :1])
            if MASKED_CHOICES:
                event_heads = e_head[members]
                for head, columns in MASKED_CHOICES.items():
                    hit = event_heads == head
                    if hit.any():
                        pad[np.ix_(hit, list(columns))] = True
            entry.update(index=np.where(pad, 0, b[:, None] + cols), pad=pad,
                         pad_value=np.where(pad, -np.inf, 0.), target=I[:, 1])
        elif kind == K_CARD:
            bits_rows = [ev_bits[card_index[m]] for m in members]
            positions = np.asarray([len(x) for x in bits_rows], np.int64)
            if (positions != W).any():
                raise ValueError('cardinality bits must span the head output')
            cols = np.arange(positions.max())[None, :]
            valid = cols < positions[:, None]
            bits = np.zeros(valid.shape, bool)
            for i, row in enumerate(bits_rows):
                bits[i, :len(row)] = row
            top = np.minimum(positions, I[:, 1])
            states = int(top.max()) + 1
            k = np.arange(states)[None, :]
            guard = np.zeros(states)
            guard[0] = SENTINEL
            dp0 = np.full((n, states), SENTINEL)
            dp0[:, 0] = 0.
            entry.update(index=np.where(valid, b[:, None] + cols, 0), pad=~valid, pad_value=np.zeros(valid.shape),
                         valid=valid, bits=bits, allowed=(k >= I[:, :1]) & (k <= top[:, None]),
                         guard=guard, dp0=dp0)
            longest = int(positions.max())
            chunk = int(math.ceil(math.sqrt(longest))) if CARD_CHUNKED else 0
            if 1 < chunk < longest:
                width = chunk + 1
                chunk_guard = np.zeros(width)
                chunk_guard[0] = SENTINEL
                chunk_dp0 = np.full(width, SENTINEL)
                chunk_dp0[0] = 0.
                entry.update(chunk=chunk, chunk_guard=chunk_guard, chunk_dp0=chunk_dp0)
        elif kind == K_UNIF:
            entry['constant'] = Fl[:, 0]
        else:
            constants = _kind_constants(kind, members, [], e_int, e_float, ev_bits, card_index, schema)
            constants.pop('segments')
            entry.update(constants)
            if kl_atoms and kind == K_CNORM:
                entry.update(_atom_groups(Fl[:, 0], Fl[:, 1], Fl[:, 3:3 + MAX_DEFAULTS], I[:, 0]))
            if kind == K_LUM:
                entry['index'] = b[:, None] + np.arange(2)[None, :]
            else:
                atoms = 1 + MAX_DEFAULTS
                k = np.arange(atoms)[None, :]
                real = (W > 2)[:, None] & (k < (W - 2)[:, None])
                zero = (W <= 2)[:, None] & (k == 0)
                entry['index'] = np.concatenate((b[:, None] + np.arange(2)[None, :],
                                                 np.where(real, b[:, None] + 2 + k, 0)), axis=1)
                entry['pad'] = np.concatenate((np.zeros((n, 2), bool), ~real), axis=1)
                entry['pad_value'] = np.concatenate((np.zeros((n, 2)), np.where(zero, 0., -np.inf)), axis=1)
        kinds.append(entry)
    return {'chunks': chunks, 'kinds': kinds, 'size': base}


def _atom_groups(low, high, defaults, n_def):
    """Distinct atoms of a censored normal as groups of its candidate terms
    [low tail, high tail, default_0, ...]: group 0 is the low limit, group 1 the
    high limit, then one group per default that is neither a limit nor an
    earlier default. Each term belongs to exactly one group."""
    n, T = len(low), 2 + MAX_DEFAULTS
    has_def = np.arange(MAX_DEFAULTS)[None, :] < n_def[:, None]
    flags = np.zeros((n, T, T), bool)
    valid = np.zeros((n, T), bool)
    flags[:, 0, 0] = flags[:, 1, 1] = True
    flags[:, 0, 2:] = has_def & (defaults == low[:, None])
    flags[:, 1, 2:] = has_def & (defaults == high[:, None])
    valid[:, :2] = True
    taken = flags[:, 0, 2:] | flags[:, 1, 2:]
    for j in range(MAX_DEFAULTS):
        fresh = has_def[:, j] & ~taken[:, j]
        same = has_def & (defaults == defaults[:, j:j + 1]) & fresh[:, None]
        flags[:, 2 + j, 2:] = same
        valid[:, 2 + j] = fresh
        taken |= same
    return {'kl_atom_flags': flags, 'kl_atom_valid': valid}


def _kind_constants(kind, members, segments, e_int, e_float, ev_bits, card_index, schema):
    """Per-kind constant arrays, in segment (head) order."""
    out = {'segments': segments}
    I, Fl = e_int[members], e_float[members]
    if kind == K_BERN:
        out['sign'] = I[:, 0].astype(np.float64)
    elif kind == K_CAT:
        out['start'] = I[:, 0]
        out['target'] = I[:, 1]
        sliced, offset = [], 0
        for _, slot in segments:
            sliced.append(bool((I[offset:offset + len(slot), 0] > 0).any()))
            offset += len(slot)
        out['sliced'] = sliced
    elif kind == K_CARD:
        out['bits'] = np.stack([ev_bits[card_index[m]] for m in members])
        minimum, maximum = np.unique(I[:, 0]), np.unique(I[:, 1])
        if len(minimum) != 1 or len(maximum) != 1:
            raise ValueError('one cardinality interval per group required')
        out['minimum'], out['maximum'] = int(minimum[0]), int(maximum[0])
    elif kind == K_UNIF:
        out['constant'] = Fl[:, 0]
    elif kind in (K_CNORM, K_CCNORM):
        low, high, value = Fl[:, 0], Fl[:, 1], Fl[:, 2]
        n_def = I[:, 0]
        defaults = Fl[:, 3:3 + MAX_DEFAULTS]
        has_def = np.arange(MAX_DEFAULTS)[None, :] < n_def[:, None]
        out.update(low=low, high=high, value=value, n_defaults=n_def,
                   log_floor=np.asarray([math.log(1e-3 * (h - l)) for l, h in zip(low, high)]),
                   log_range=np.asarray([math.log(h - l) for l, h in zip(low, high)]))
        at_low, at_high = value == low, value == high
        at_def = has_def & (defaults == value[:, None])
        out['flags'] = np.concatenate((at_low[:, None], at_high[:, None], at_def), axis=1)
        out['is_atom'] = out['flags'].any(axis=1)
        if kind == K_CCNORM:
            previous, following = Fl[:, 5], Fl[:, 6]
            atom_flags = np.zeros((len(members), 2 + MAX_DEFAULTS, 2 + MAX_DEFAULTS), bool)
            atom_valid = np.zeros((len(members), 2 + MAX_DEFAULTS), bool)
            for e in range(len(members)):
                atoms = list(dict.fromkeys((low[e], high[e], *defaults[e, :n_def[e]])))
                k = 0
                for atom in atoms:
                    if previous[e] < atom < following[e]:
                        atom_flags[e, k] = [atom == low[e], atom == high[e],
                                            *(has_def[e] & (defaults[e] == atom))]
                        atom_valid[e, k] = True
                        k += 1
            lo, hi = np.maximum(low, previous), np.minimum(high, following)
            out.update(atom_flags=atom_flags, atom_valid=atom_valid,
                       interval_lo=lo, interval_hi=hi, interval_valid=lo < hi)
            if not (previous < value).all() or not (value < following).all():
                raise ValueError('split teacher value outside its strict neighbours')
    elif kind == K_LUM:
        previous, value = Fl[:, 0], Fl[:, 1]
        out.update(previous=previous, value=value,
                   log_floor_base=np.full(len(members), math.log(1e-3 * (1. - 0.))),
                   log_floor=np.asarray([math.log(1e-3 * (1. - p)) for p in previous]),
                   at_previous=value == previous, at_one=value == 1.)
    return out
