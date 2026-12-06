"""Batched teacher-forced SharedDecoder pass and stage-averaged event NLL.

Uses the live SharedDecoder's own modules and parameters, so weights, optimizer
state and checkpoints are shared with the original implementation. One call
covers every (original x stage) row of a microbatch:

  1. query and prefix embeddings for all rows in a few gathers
  2. tap projections once per original, shared by all of its stage rows
  3. the existing decoder Blocks on length buckets of padded rows
  4. one output linear per head over that head's scored events
  5. the seven event laws vectorized, then per-original stage means

The math equals SharedDecoder.forward + TraceSession.scores; batching only
changes floating-point reduction order. No value is read back to the host.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import laws
from .batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM, K_UNIF, N_GROUPS
from .records import FEATURE_INDEX, FEATURE_SCALAR, MAX_DEFAULTS, MAX_DEPTH

def to_torch(value):
    """numpy arrays -> CPU tensors, recursively (worker side, before pinning)."""
    import numpy as np
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, dict):
        return {k: to_torch(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_torch(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_torch(v) for v in value)
    return value


def to_device(value, device):
    """Recursively move tensors; dict entries whose key ends in ``_host`` stay on the host."""
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: v if k.endswith('_host') else to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(to_device(v, device) for v in value)
    return value


# False restores boolean-mask gathers of bucket outputs (one device sync per bucket).
SYNC_FREE = True


PACK_ON_CPU = False     # tests: exercise the packing path without a GPU
PACKED_UPLOAD = True    # False: one copy per array (legacy)


class _Leaf:
    __slots__ = ('index',)

    def __init__(self, index):
        self.index = index


def to_device_packed(value, device):
    """to_device(to_torch(value)) with ONE host-to-device copy per dtype.

    A collated batch holds hundreds of small arrays (per bucket indices and
    masks, per kind constants); copying each one is a separate memcpy and
    launch. Here every array/CPU tensor (except keys ending in ``_host``) is
    flattened into one pinned buffer per dtype, copied once, and returned as
    read-only views of the device buffer. Values are identical.
    """
    import numpy as np
    if not PACKED_UPLOAD:
        return to_device(to_torch(value), device)
    leaves = []

    def collect(v):
        if isinstance(v, np.ndarray):
            v = torch.from_numpy(np.ascontiguousarray(v))
        if isinstance(v, torch.Tensor):
            if v.device.type != 'cpu':
                return v
            leaves.append(v)
            return _Leaf(len(leaves) - 1)
        if isinstance(v, dict):
            return {k: (to_torch(x) if k.endswith('_host') else collect(x)) for k, x in v.items()}
        if isinstance(v, list):
            return [collect(x) for x in v]
        if isinstance(v, tuple):
            return tuple(collect(x) for x in v)
        return v
    shell = collect(value)
    cuda = str(device).startswith('cuda')
    if not cuda and not PACK_ON_CPU:
        out = [t for t in leaves]
    else:
        out = [None] * len(leaves)
        by_dtype = {}
        for i, t in enumerate(leaves):
            by_dtype.setdefault(t.dtype, []).append(i)
        for dtype, members in by_dtype.items():
            flat = torch.cat([leaves[i].reshape(-1) for i in members])
            moved = flat.pin_memory().to(device, non_blocking=True) if cuda else flat
            offset = 0
            for i in members:
                n = leaves[i].numel()
                out[i] = moved[offset:offset + n].view(leaves[i].shape)
                offset += n

    def rebuild(v):
        if isinstance(v, _Leaf):
            return out[v.index]
        if isinstance(v, dict):
            return {k: rebuild(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rebuild(x) for x in v]
        if isinstance(v, tuple):
            return tuple(rebuild(x) for x in v)
        return v
    return rebuild(shell)
# True: output heads run as banked chunks and each law kind is one call
# (decoder_outputs returns the flat bank). False: one linear per head and one
# law call per (kind, head) segment, as the first fast path.
BANKED = True


def query_embeddings(decoder, fields, active):
    """SharedDecoder._queries for flat rows of [head, op, target+1, stage,
    record, component, tree_len, tree0..3]; same addition order."""
    x = (decoder.query_head(fields[:, 0]) + decoder.query_operation(fields[:, 1])
         + decoder.query_target(fields[:, 2]) + decoder.query_stage(fields[:, 3])
         + decoder.query_record(fields[:, 4]) + decoder.query_component(fields[:, 5])
         + decoder.query_tree_length(fields[:, 6]))
    for depth in range(MAX_DEPTH):
        if not active[depth]:
            continue
        column = fields[:, 7 + depth]
        embedded = decoder.query_tree[depth](column.clamp(min=0))
        x = x + torch.where((column >= 0)[:, None], embedded, embedded.new_zeros(()))
    return x


def prefix_extras(decoder, batch):
    """SharedDecoder._prior for every committed prefix: query + value projection."""
    query = query_embeddings(decoder, batch['p_fields'], batch['tree_active_p'])
    parts = []
    for group in batch['value_groups']:
        weight = decoder.value_projection[group['head']].weight   # [width, feature_width]
        if group['kind'] == FEATURE_INDEX:
            parts.append(F.embedding(group['index'], weight.t()))
        elif group['kind'] == FEATURE_SCALAR:
            # Linear(1 -> width) on a rounded feature: one exact product per
            # output, rounded once. fp32 is exact for bf16/fp16 operands.
            feature = group['scalar'].to(weight.dtype)
            product = torch.float32 if weight.dtype in (torch.bfloat16, torch.float16) else weight.dtype
            parts.append((feature.to(product)[:, None] * weight[:, 0].to(product)[None, :]).to(weight.dtype))
        else:
            parts.append(F.linear(group['bits'].to(weight.dtype), weight))
    if not parts:
        return query
    return query + torch.cat(parts).index_select(0, batch['p_inverse'])


def raster_extras(decoder, batch):
    features = batch['k_feat'].to(decoder.raster_projection.weight.dtype)
    return decoder.raster_projection(features) + decoder.query_target.weight[batch['k_slot'] + 1]


def project_taps(decoder, taps):
    """Memory projections of the backbone taps (shared by every stage pass)."""
    return [projection(tap) + decoder.memory_layer.weight[i]
            for i, (projection, tap) in enumerate(zip(decoder.memory_projection, taps))]


def decoder_outputs(decoder, batch, taps, *, projected=None):
    """Raw head outputs for every scored event (or every query when the batch
    was collated with all_outputs).

    taps: list of [sum T, memory_width] valid-token hidden states, one per
    decoder.config.memory_layers entry, block-major. ``projected`` reuses
    project_taps(decoder, taps) across passes over the same blocks. Returns the
    flat bank (``banked_head_outputs``) when BANKED and the batch carries a bank
    plan, else a dict of per-head outputs. ``stage_nll`` accepts either.
    """
    flat = decoder_flat(decoder, batch, taps, projected=projected)
    if BANKED and 'bank' in batch:
        return banked_head_outputs(decoder, batch['bank'], flat)
    return {plan['head']: decoder.output_heads[plan['head']](flat.index_select(0, plan['positions']))
            for plan in batch['head_plans']}


def banked_head_outputs(decoder, bank, flat):
    """One linear per head chunk (concatenated head weights), flattened into one vector."""
    parts = []
    for chunk in bank['chunks']:
        heads = [decoder.output_heads[h] for h in chunk['heads']]
        if len(heads) == 1:
            weight, bias = heads[0].weight, heads[0].bias
        else:
            weight = torch.cat([h.weight for h in heads])
            bias = torch.cat([h.bias for h in heads])
        parts.append(F.linear(flat.index_select(0, chunk['positions']), weight, bias).reshape(-1))
    if not parts:
        return flat.new_zeros(0)
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def decoder_flat(decoder, batch, taps, *, projected=None):
    """Final-norm outputs of every valid query, in out_order."""
    anchor = decoder.query_head.weight
    zero = anchor.new_zeros((1, decoder.config.width))
    projected = project_taps(decoder, taps) if projected is None else projected
    pieces = projected + [prefix_extras(decoder, batch) if batch['n_prefix'] else zero[:0]]
    pieces += [raster_extras(decoder, batch) if batch['n_raster'] else zero[:0], zero]
    memory = torch.cat(pieces)
    queries = torch.cat((query_embeddings(decoder, batch['q_fields'], batch['tree_active_q']), zero))
    outputs = []
    kv = None
    for bucket in batch['buckets']:
        x = queries[bucket['qindex']]
        if batch.get('shared_kv'):
            # K/V projected once per memory row (row_block), chosen at collate time
            if kv is None:
                kv = memory_keys(decoder, memory)
            recompute = CHECKPOINT_BLOCKS and torch.is_grad_enabled()
            for block, (keys, values) in zip(decoder.blocks, kv):
                if recompute:
                    from torch.utils.checkpoint import checkpoint
                    x = checkpoint(row_block, block, x, bucket['qmask'], bucket['mindex'], bucket['mmask'],
                                   keys, values, use_reentrant=False)
                else:
                    x = row_block(block, x, bucket['qmask'], bucket['mindex'], bucket['mmask'], keys, values)
        else:
            mem = memory[bucket['mindex']]
            for block in decoder.blocks:
                x = block(x, bucket['qmask'], mem, bucket['mmask'])
        normed = decoder.final_norm(x)
        if SYNC_FREE and 'qflat' in bucket:
            outputs.append(normed.flatten(0, 1).index_select(0, bucket['qflat']))
        else:
            outputs.append(normed[bucket['qmask']])
    return torch.cat(outputs)


def memory_keys(decoder, memory):
    """Cross-attention keys and values of every memory row, once per decoder layer."""
    out = []
    for block in decoder.blocks:
        mha = block.cross_attention
        E = mha.embed_dim
        kv = F.linear(memory, mha.in_proj_weight[E:], mha.in_proj_bias[E:])
        out.append((kv[:, :E], kv[:, E:]))
    return out


def row_block(block, x, query_mask, mindex, memory_mask, keys, values):
    """policy_decoder_v1.core.Block.forward with the cross-attention keys and
    values gathered from per-layer projections of the whole memory.

    nn.MultiheadAttention's own computation (packed input projection, SDPA at
    the default scale with the key padding mask broadcast over queries, output
    projection); a row's keys are exactly its own memory rows, as before. Only
    where the K/V projection happens changes (once per memory row, not once per
    (query row, memory row)).
    """
    norm = block.norm1(x)
    x = x + block.self_attention(norm, norm, norm, key_padding_mask=~query_mask, need_weights=False)[0]
    mha = block.cross_attention
    E, H = mha.embed_dim, mha.num_heads
    d = E // H
    R, Q, _ = x.shape
    M = mindex.shape[1]
    q = F.linear(block.norm2(x), mha.in_proj_weight[:E], mha.in_proj_bias[:E]).view(R, Q, H, d).transpose(1, 2)
    flat = mindex.reshape(-1)
    k = keys.index_select(0, flat).view(R, M, H, d).transpose(1, 2)
    v = values.index_select(0, flat).view(R, M, H, d).transpose(1, 2)
    attended = F.scaled_dot_product_attention(q, k, v, attn_mask=memory_mask[:, None, None, :])
    x = x + mha.out_proj(attended.transpose(1, 2).reshape(R, Q, E))
    x = x + block.feedforward(block.norm3(x))
    return x.masked_fill(~query_mask.unsqueeze(-1), 0.)


# Under autograd, recompute each decoder block in backward instead of storing
# its per-row keys/values ([rows, memory, width] per layer): the RL learning
# pass then keeps only block inputs. Off by default (SFT keeps its behaviour).
CHECKPOINT_BLOCKS = False


def outputs_from_raws(batch, raw_rows):
    """Per-head outputs assembled from reference raw tensors instead of a forward.

    raw_rows[global_row][position] is the original engine's raw head output
    for that query. Used to check compilation + laws without any decoder.
    """
    xq_query = batch['xq_query'].tolist()
    q_row, q_pos = batch['q_row'].tolist(), batch['q_pos'].tolist()
    outputs = {}
    for plan in batch['head_plans']:
        rows = [raw_rows[q_row[g]][q_pos[g]] for g in (xq_query[i] for i in plan['positions'].tolist())]
        outputs[plan['head']] = torch.stack(rows)
    return outputs


def _atom_logits(raw):
    """CensoredNormal atom head as [E, 1+MAX_DEFAULTS] with -inf padding.

    Heads with defaults carry atom logits in raw[2:]; heads without defaults
    use the original zeros(1) atom head.
    """
    E = raw.shape[0]
    logits = raw[:, 2:] if raw.shape[1] > 2 else raw.new_zeros((E, 1))
    pad = 1 + MAX_DEFAULTS - logits.shape[1]
    if pad:
        logits = torch.cat((logits, logits.new_full((E, pad), float('-inf'))), dim=1)
    return logits


def event_log_probs(outputs, batch):
    """(raw, normalized, segment, record) for all scored events, float64."""
    raws, norms, segments, records = [], [], [], []
    for c in batch['kinds']:
        kind = c['kind']
        if kind == K_UNIF:
            raw = norm = c['constant']
        elif kind == K_CAT:
            parts, offset = [], 0
            for (head, slot), sliced in zip(c['segments'], c['sliced']):
                n = slot.shape[0]
                logits = outputs[head].index_select(0, slot).double()
                start = c['start'][offset:offset + n] if sliced else None
                parts.append(laws.categorical(logits, start, c['target'][offset:offset + n])[0])
                offset += n
            raw = norm = torch.cat(parts)
        else:
            gathered = [outputs[head].index_select(0, slot) for head, slot in c['segments']]
            if kind == K_BERN:
                raw, norm = laws.bernoulli(torch.cat([g[:, 0] for g in gathered]).double(), c['sign'])
            elif kind == K_CARD:
                raw, norm = laws.cardinality(torch.cat(gathered).double(), c['bits'],
                                             c['minimum'], c['maximum'])
            elif kind == K_LUM:
                values = torch.cat([g[:, :2] for g in gathered]).double()
                raw, norm = laws.luminance(values[:, 0], values[:, 1], c)
            else:
                values = torch.cat([g[:, :2] for g in gathered]).double()
                atoms = torch.cat([_atom_logits(g) for g in gathered]).double()
                law = laws.censored_normal if kind == K_CNORM else laws.conditional_censored_normal
                raw, norm = law(values[:, 0], values[:, 1], atoms, c)
        raws.append(raw); norms.append(norm)
        segments.append(c['segment']); records.append(c['record'])
    return torch.cat(raws), torch.cat(norms), torch.cat(segments), torch.cat(records)


def banked_log_probs(bank, batch):
    """event_log_probs from the flat bank: one gather and one law call per kind."""
    raws, norms, segments, records = [], [], [], []
    for c in batch['bank']['kinds']:
        kind = c['kind']
        if kind == K_UNIF:
            raw = norm = c['constant']
        else:
            index = c['index']
            x = bank.index_select(0, index.reshape(-1)).view(index.shape).double()
            if 'pad' in c:
                x = torch.where(c['pad'], c['pad_value'], x)
            if kind == K_BERN:
                raw, norm = laws.bernoulli(x[:, 0], c['sign'])
            elif kind == K_CAT:
                raw, norm = laws.categorical(x, None, c['target'])
            elif kind == K_CARD:
                raw, norm = laws.cardinality_merged(x, c)
            elif kind == K_LUM:
                raw, norm = laws.luminance(x[:, 0], x[:, 1], c)
            else:
                law = laws.censored_normal if kind == K_CNORM else laws.conditional_censored_normal
                raw, norm = law(x[:, 0], x[:, 1], x[:, 2:], c)
        raws.append(raw); norms.append(norm)
        segments.append(c['segment']); records.append(c['record'])
    return torch.cat(raws), torch.cat(norms), torch.cat(segments), torch.cat(records)


def stage_nll(outputs, batch, *, details=False):
    """Per-original sft_loss and whole_log_prob, plus the normalized batch loss.

    details=True also returns per-original stage-group means [B, 4] (S, T, G,
    V; NLL, i.e. negated mean log-prob) and the scored-event counts.
    """
    if isinstance(outputs, torch.Tensor):
        raw, norm, segment, record = banked_log_probs(outputs, batch)
    else:
        raw, norm, segment, record = event_log_probs(outputs, batch)
    B = batch['records']
    counts = batch['group_counts']
    sums = norm.new_zeros(B * N_GROUPS).index_add(0, segment, norm)
    means = torch.where(counts > 0, sums / counts.clamp(min=1.), 0.)
    sft = -means.view(B, N_GROUPS).sum(dim=1)
    whole = raw.new_zeros(B).index_add(0, record, raw)
    loss = sft.sum() / batch['loss_denominator']
    if details:
        return loss, sft, whole, -means.view(B, N_GROUPS), counts.view(B, N_GROUPS)
    return loss, sft, whole
