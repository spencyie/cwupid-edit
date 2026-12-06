"""Batched rollout sampling for the lean engine.

Every live rollout has exactly one pending StageRequest (one of the engine's
own decoder passes). A round takes all ready requests, whatever their stage,
and runs

  1. host collation (sibling S rows of one photo are identical, so each group
     computes its S row once and its rollouts draw from it independently)
  2. ONE batched decoder forward over the unique rows
  3. vectorized draws per head on the device: Bernoulli, Gumbel-max
     categoricals, censored normals with default atoms, Poisson-binomial knot
     vectors (suffix DP), plus sufficient statistics for the laws that depend
     on a value drawn earlier in the same stage (luminance thresholds, curve y
     chains, parametric splits, dab fields)
  4. ONE device-to-host copy of a packed float64 buffer
  5. host-side control flow (engine generators) consuming those draws

V requests wait for their raster observation (renderer worker pool); the
driver keeps running other rounds while rasters are in flight.
"""
from __future__ import annotations

import contextlib

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import engine, laws
from .batch import collate
from .decoder import decoder_flat, decoder_outputs, to_device, to_device_packed, to_torch
from .records import FEATURE_BITS, MAX_DEPTH, PREFIX_FIELDS, QUERY_FIELDS, STAGES

NEG_INF = float('-inf')


# ---------------------------------------------------------------- pseudo-records

def query_rows(t, queries):
    head_index, op_index = t.head_index, t.op_index
    rows = np.empty((len(queries), QUERY_FIELDS), np.int32)
    for i, (head, op, target, tree, record, component) in enumerate(queries):
        rows[i, :6] = (head_index[head], op_index[op], target + 1, record, component, len(tree))
        rows[i, 6:] = -1
        rows[i, 6:6 + len(tree)] = tree
    return rows


class PrefixCache:
    """Prefix rows of one rollout, extended as the engine commits decisions."""

    def __init__(self, t, log):
        self.t, self.log = t, log
        self.rows, self.scalar, self.bits = [], [], []

    def arrays(self, prefix_len):
        log, t = self.log, self.t
        while len(self.rows) < prefix_len:
            d = log.decisions[log.prefix[len(self.rows)]]
            fkind, findex, scalar, bits = d.feature
            head, op, target, tree, record, component = d.query
            self.rows.append([t.head_index[head], t.op_index[op], target + 1, record, component, len(tree),
                              *tree, *([-1] * (MAX_DEPTH - len(tree))), STAGES.index(d.stage), fkind, findex])
            self.scalar.append(scalar)
            self.bits.append(bits)
        rows = np.asarray(self.rows[:prefix_len], np.int32).reshape(-1, PREFIX_FIELDS)
        bits, off = [], [0]
        for b in self.bits[:prefix_len]:
            if b is not None:
                bits.extend(b)
            off.append(len(bits))
        return rows, np.asarray(self.scalar[:prefix_len], np.float64), np.asarray(bits, np.bool_), \
            np.asarray(off, np.int64)


_EMPTY = {'e_row': np.zeros(0, np.int32), 'e_qpos': np.zeros(0, np.int32), 'e_group': np.zeros(0, np.int8),
          'e_kind': np.zeros(0, np.int8), 'e_int': np.zeros((0, 4), np.int64), 'e_float': np.zeros((0, 8)),
          'e_bits': np.zeros(0, np.bool_), 'e_bits_off': np.zeros(1, np.int64)}


def stage_record(t, request, prefix, s_rows=None):
    rows, scalar, bits, off = prefix.arrays(request.prefix_len)
    raster = request.raster or []
    q = s_rows if s_rows is not None else query_rows(t, request.queries)
    return {'head_names': t.head_names, 'operation_names': t.operation_names,
            'row_stage': np.asarray([STAGES.index(request.stage)], np.int8),
            'row_q': np.asarray([len(request.queries)], np.int32),
            'row_p': np.asarray([request.prefix_len], np.int32),
            'row_k': np.asarray([len(raster)], np.int32), 'q': q, 'p': rows, 'p_scalar': scalar, 'p_bits': bits,
            'p_bits_off': off, 'k_slot': np.asarray([s for s, _ in raster], np.int32),
            'k_feat': np.asarray([f for _, f in raster], np.float64).reshape(-1, 12), **_EMPTY}


# ---------------------------------------------------------------- device draws

# PREVIEW ONLY (rl_train --sample-noise, scan mode): scale of the sampling noise. 1.0 is the policy's own
# distribution, bit for bit. Below 1 every draw is pulled toward its most likely value: categorical and
# ordered draws use softmax(logits / NOISE), yes/no draws sigmoid(logit / NOISE), and normal draws
# centre + NOISE * sigma * z. Near 0 this shows what the policy considers most likely. It must stay 1.0
# whenever log-probabilities are used (any learning pass): they describe the unscaled distribution.
# The host-side draws (brush dabs, curve splits) are not scaled.
NOISE = 1.0


def _gumbel_argmax(logits, generator):
    """Exact categorical draw by Gumbel-max. float32 represents the bf16 head
    outputs exactly; float64 throughput on this GPU class is 1/64 of float32."""
    logits = logits.float()
    u = torch.rand(logits.shape, dtype=torch.float32, device=logits.device, generator=generator)
    u = u.clamp_(min=torch.finfo(torch.float32).tiny, max=1 - torch.finfo(torch.float32).eps / 2)
    return (logits - NOISE * torch.log(-torch.log(u))).argmax(dim=1)


def sample_normal(raw, head, generator, *, with_component=False):
    """CensoredNormal(low, high, raw[0], raw[1], defaults, raw[2:]).sample."""
    low, high = float(head.low), float(head.high)
    defaults = tuple(dict.fromkeys(float(v) for v in head.defaults))
    n = raw.shape[0]
    if low == high:
        value = raw.new_full((n,), low)
        comp = torch.zeros(n, dtype=torch.long, device=raw.device)
        return (value, comp) if with_component else value
    floor = math.log(1e-3 * (high - low))
    sigma = raw[:, 1].clamp(min=floor).exp()
    z = torch.randn(n, dtype=torch.float64, device=raw.device, generator=generator)
    value = (laws.bound_centre(raw[:, 0], sigma, low, high) + sigma * z * NOISE).clamp(low, high)
    if defaults:
        comp = _gumbel_argmax(raw[:, 2:3 + len(defaults)], generator)
        for k, default in enumerate(defaults):
            value = torch.where(comp == k + 1, default, value)
    else:
        comp = torch.zeros(n, dtype=torch.long, device=raw.device)
    return (value, comp) if with_component else value


def sample_normal_rows(raw, constants, hid, generator):
    """sample_normal for rows of different heads of one class (same raw width
    and number of default atoms). constants: per-head float64 tensors 'low',
    'high', 'floor' [H] and 'defaults' [H, D]; hid [n] picks each row's head
    (None: a single head). Returns (value, component) like sample_normal; a
    head with low == high gives (low, 0)."""
    pick = (lambda x: x.index_select(0, hid)) if hid is not None else (lambda x: x.expand(raw.shape[0], *x.shape[1:]))
    low, high, floor = pick(constants['low']), pick(constants['high']), pick(constants['floor'])
    n = raw.shape[0]
    sigma = torch.maximum(raw[:, 1], floor).exp()
    z = torch.randn(n, dtype=torch.float64, device=raw.device, generator=generator)
    value = torch.minimum(torch.maximum(laws.bound_centre(raw[:, 0], sigma, low, high) + sigma * z * NOISE, low), high)
    D = constants['defaults'].shape[1]
    if D:
        comp = _gumbel_argmax(raw[:, 2:3 + D], generator)
        defaults = pick(constants['defaults'])
        for k in range(D):
            value = torch.where(comp == k + 1, defaults[:, k], value)
        comp = torch.where(low == high, 0, comp)
    else:
        comp = torch.zeros(n, dtype=torch.long, device=raw.device)
    return torch.where(low == high, low, value), comp


# True: sampler rounds compute head outputs and draw once per law class (heads
# of one kind, law and width) instead of once per head: ~30 classes vs
# hundreds of heads, each costing a head linear and ~10 sampling kernels.
BANKED_SAMPLING = True


def sample_cardinality(logits, minimum, maximum, generator):
    """CardinalityBernoulli(logits, minimum, maximum).sample, vectorized over rows."""
    E, n = logits.shape
    width = maximum + 1
    on, off = F.logsigmoid(logits), F.logsigmoid(-logits)
    suffix = logits.new_full((n + 1, E, width), NEG_INF)
    suffix[n, :, 0] = 0.
    for i in range(n - 1, -1, -1):
        dp = suffix[i + 1]
        shifted = torch.cat((dp.new_full((E, 1), NEG_INF), dp[:, :-1]), dim=1)
        suffix[i] = torch.logaddexp(dp + off[:, i:i + 1], shifted + on[:, i:i + 1])
    k = torch.arange(width, device=logits.device)
    chosen = torch.zeros(E, dtype=torch.long, device=logits.device)
    bits = torch.zeros((E, n), dtype=torch.bool, device=logits.device)
    u = torch.rand((E, n), dtype=torch.float64, device=logits.device, generator=generator)
    for i in range(n):
        remaining = n - i - 1
        terms = []
        for bit in (0, 1):
            low = (minimum - chosen - bit).clamp(min=0)
            high = torch.minimum(torch.full_like(chosen, remaining), maximum - chosen - bit)
            mask = (k[None, :] >= low[:, None]) & (k[None, :] <= high[:, None])
            mass = torch.logsumexp(torch.where(mask, suffix[i + 1], NEG_INF), dim=1)
            terms.append((on if bit else off)[:, i] + mass)
        off_term, on_term = terms
        p_on = torch.where(torch.isneginf(on_term), 0., torch.where(torch.isneginf(off_term), 1.,
                                                                     torch.sigmoid((on_term - off_term) / NOISE)))
        bit = u[:, i] < p_on
        bits[:, i] = bit
        chosen = chosen + bit.long()
    return bits


def suffix_argmax(logits, generator):
    """For each lower bound p, argmax_{j >= p} (logit_j + Gumbel_j): exact draws of
    ordered_integer_category(previous=p) sharing one noise vector per query."""
    logits = logits.float()
    u = torch.rand(logits.shape, dtype=torch.float32, device=logits.device, generator=generator)
    noisy = logits - NOISE * torch.log(-torch.log(u.clamp_(min=torch.finfo(torch.float32).tiny,
                                                           max=1 - torch.finfo(torch.float32).eps / 2)))
    _, index = torch.cummax(noisy.flip(1), dim=1)
    return (logits.shape[1] - 1 - index).flip(1)


# ---------------------------------------------------------------- host view

class StageResult:
    """Draws for one request; the engine asks by query position."""

    def __init__(self, sampler, primary, extras, ext_off, request):
        self.s, self.primary, self.extras, self.ext_off = sampler, primary, extras, ext_off
        self.request = request
        self._dabs = {}

    def _ext(self, qpos):
        return self.extras[self.ext_off[qpos]:self.ext_off[qpos + 1]]

    def presence(self, qpos):
        return bool(self.primary[qpos] > .5)

    def categorical(self, qpos, draw=0):
        head = self.s.t.head_index[self.request.queries[qpos][0]]
        if self.s.t.special[head] != engine.LAW_DAB:
            return int(self.primary[qpos])
        draws = self._dabs.get(qpos)
        if draws is None:
            logits = self._ext(qpos)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            draws = self.s.rng.choice(len(p), size=1024, p=p)
            self._dabs[qpos] = draws
        return int(draws[draw])

    def bits(self, qpos):
        return tuple(bool(v > .5) for v in self._ext(qpos))

    def uniform(self, qpos, low, high):
        return low if low == high else int(self.s.rng.integers(low, high + 1))

    def normal(self, qpos):
        return float(self.primary[qpos])

    def luminance(self, qpos, previous):
        return min(max(float(self.primary[qpos]), previous), 1.)

    def curve_y(self, qpos, previous):
        return int(self._ext(qpos)[0 if previous is None else previous])

    def tone(self, qpos):
        value = float(self.primary[qpos])
        head = self.s.t.heads[self.s.t.head_index[self.request.queries[qpos][0]]]
        if (self._ext(qpos)[0] == 0 and head.low < value < head.high
                and value in tuple(float(v) for v in head.defaults)):
            raise engine.EngineHeld('continuous curve Gaussian draw collides with interior default atom')
        return value

    def split(self, qpos, head, previous, following, default):
        from policy_probability_v1 import CensoredNormal, ConditionalCensoredNormal
        from policy_parametric_split_events_v1.events import sample_split
        raw = torch.from_numpy(np.array(self._ext(qpos), np.float64))
        low, high = float(self.s.t.split_low), float(self.s.t.split_high)
        sigma = raw[1].clamp(min=math.log(1e-3 * (high - low))).exp() if high > low else raw[1].exp()
        base = CensoredNormal(self.s.t.split_low, self.s.t.split_high, laws.bound_centre(raw[0], sigma, low, high),
                              raw[1], defaults=(default,), atom_logits=raw[2:])
        return float(sample_split(ConditionalCensoredNormal(base, previous, following), self.s.cpu_generator))


# ---------------------------------------------------------------- driver

class Sampler:
    """Draws one round of decisions for many rollouts with one forward."""

    def __init__(self, tables, decoder, *, seed, max_rows=None):
        t = self.t = tables
        if not hasattr(t, 'head_names'):
            t.head_names = [h.name for h in t.heads]
            t.operation_names = [op.name for op in t.config.operations]
            t.s_rows = query_rows(t, t.s_queries)
        self.decoder = decoder
        from .batch import DecoderSchema
        self.schema = DecoderSchema.from_decoder(decoder)
        self.device = decoder.query_head.weight.device
        self.seed = seed
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.cpu_generator = torch.Generator().manual_seed(seed + 1)
        self.rng = np.random.default_rng(seed + 2)
        self.max_rows = max_rows
        heads = t.heads
        self.ext_width = np.zeros(len(heads), np.int64)
        for i, h in enumerate(heads):
            special = t.special[i]
            if h.kind == 'knot_vector' or special in (engine.LAW_DAB, engine.LAW_CURVE_Y, engine.LAW_SPLIT):
                self.ext_width[i] = h.output_width
            elif special == engine.LAW_TONE:
                self.ext_width[i] = 1
        self._build_classes()
        self.masked = {}            # EXPERIMENTAL: {head index: (value columns,)} that may not be sampled
        self.capture = None         # tests: list collecting (query indices, raw head outputs) per draw
        self.rounds = []
        self.span = lambda name: contextlib.nullcontext()
        # Optional side CUDA stream for rounds: the round's device-to-host copy
        # then waits only for the round, not for learning work queued on the
        # default stream. inputs_event orders it after the taps it reads.
        self.stream = None
        self.inputs_event = None
        self.timing = dict.fromkeys(('collate_seconds', 'device_and_copy_seconds', 'engine_host_seconds',
                                     'raster_wait_seconds'), 0.)

    def _build_classes(self):
        """Sampling classes: heads that share kind, law, output width (and DP
        bounds / default count), so one linear and one draw serve all of them."""
        t = self.t
        heads = t.heads
        self.class_of_head = np.full(len(heads), -1, np.int64)
        self.local_of_head = np.zeros(len(heads), np.int64)
        self.classes, keys = [], {}
        for h, head in enumerate(heads):
            if head.output_width == 0:
                continue
            special = t.special[h]
            if head.kind == 'presence':
                mode = 'presence'
            elif head.kind == 'categorical':
                if special == engine.LAW_DAB:
                    mode = 'copy'
                elif special == engine.LAW_CURVE_Y:
                    mode = 'curve_y'
                elif len(head.values) == 1:
                    continue                      # the only value: primary stays 0
                else:
                    mode = 'categorical'
            elif head.kind == 'knot_vector':
                mode = 'cardinality'
            elif special == engine.LAW_LUMINANCE:
                mode = 'luminance'
            elif special == engine.LAW_SPLIT:
                mode = 'copy'
            elif special == engine.LAW_TONE:
                mode = 'tone'
            else:
                mode = 'normal'
            key = (mode, int(head.output_width), int(self.ext_width[h]))
            if mode == 'cardinality':
                key += (int(head.minimum), int(head.maximum))
            if mode in ('normal', 'tone'):
                key += (len(dict.fromkeys(float(v) for v in head.defaults)),)
            c = keys.setdefault(key, len(self.classes))
            if c == len(self.classes):
                self.classes.append({'mode': mode, 'width': int(head.output_width), 'ext': int(self.ext_width[h]),
                                     'heads': [], 'key': key})
            self.class_of_head[h] = c
            self.local_of_head[h] = len(self.classes[c]['heads'])
            self.classes[c]['heads'].append(h)
        self._class_weights = None
        self._class_constants = None

    def _weights(self):
        """Concatenated head weights per class; rebuilt at every reseed (the
        decoder only changes at the optimizer step that ends an update)."""
        if self._class_weights is None:
            out = []
            for c in self.classes:
                heads = [self.decoder.output_heads[h] for h in c['heads']]
                if len(heads) == 1:
                    out.append((heads[0].weight, heads[0].bias))
                else:
                    out.append((torch.cat([h.weight for h in heads]), torch.cat([h.bias for h in heads])))
            self._class_weights = out
        if self._class_constants is None:
            consts = []
            for c in self.classes:
                if c['mode'] not in ('normal', 'tone'):
                    consts.append(None)
                    continue
                rows = []
                for h in c['heads']:
                    head = self.t.heads[h]
                    low, high = float(head.low), float(head.high)
                    rows.append((low, high, math.log(1e-3 * (high - low)) if high > low else NEG_INF,
                                 tuple(dict.fromkeys(float(v) for v in head.defaults))))
                f64 = lambda values: torch.tensor(values, dtype=torch.float64, device=self.device)
                consts.append({'low': f64([r[0] for r in rows]), 'high': f64([r[1] for r in rows]),
                               'floor': f64([r[2] for r in rows]),
                               'defaults': f64([list(r[3]) for r in rows]).reshape(len(rows), -1)})
            self._class_constants = consts
        return self._class_weights

    def _sample_banked(self, flat_out, rows, rq_head, ext_off, primary, extras):
        """Draw every rollout query, one linear and one draw per class.

        flat_out [queries, width] final-norm outputs; rows[j] the row of
        rollout query j in it; writes primary / extras in place."""
        t, g = self.t, self.generator
        weights = self._weights()
        cls = self.class_of_head[rq_head]
        order = np.argsort(cls, kind='stable')
        present = np.unique(cls)
        present = present[present >= 0]
        left = np.searchsorted(cls[order], present, side='left')
        right = np.searchsorted(cls[order], present, side='right')
        pieces, spans, cursor = [], [], 0
        members_of = []
        for c, a, b in zip(present, left, right):
            info = self.classes[c]
            members = order[a:b]
            members_of.append(members)
            parts = [members, rows[members]]
            parts.append(self.local_of_head[rq_head[members]] if len(info['heads']) > 1 else None)
            parts.append((ext_off[members][:, None] + np.arange(info['ext'])[None, :]).reshape(-1)
                         if info['ext'] else None)
            span = []
            for part in parts:
                if part is None:
                    span.append(None)
                    continue
                span.append((cursor, cursor + len(part)))
                pieces.append(part)
                cursor += len(part)
            spans.append(span)
        packed = torch.from_numpy(np.concatenate(pieces).astype(np.int64) if pieces else np.zeros(0, np.int64))
        packed = (packed.pin_memory() if self.device.type == 'cuda' else packed).to(self.device, non_blocking=True)
        take = lambda span: None if span is None else packed[span[0]:span[1]]
        for c, span, members in zip(present, spans, members_of):
            info = self.classes[c]
            idx, row, hid, ext = (take(x) for x in span)
            weight, bias = weights[c]
            W = info['width']
            y = F.linear(flat_out.index_select(0, row), weight, bias)
            if hid is not None:
                y = y.gather(1, hid[:, None] * W + torch.arange(W, device=self.device)[None, :])
            raw = y.double()
            if self.capture is not None:
                self.capture.append((idx.cpu(), raw.cpu()))
            n, mode = raw.shape[0], info['mode']
            if mode == 'presence':
                u = torch.rand(n, dtype=torch.float64, device=self.device, generator=g)
                primary[idx] = (u < torch.sigmoid(raw[:, 0] / NOISE)).double()
            elif mode == 'categorical':
                if self.masked:
                    # EXPERIMENTAL: choices that may not be sampled (rl_train --no-brush); the draw is
                    # from the law renormalised over the rest, as the scorer scores it
                    heads_here = rq_head[members]
                    for head, columns in self.masked.items():
                        hit = np.flatnonzero(heads_here == head)
                        if len(hit):
                            hit_rows = torch.from_numpy(hit).to(self.device)
                            for column in columns:
                                raw[hit_rows, column] = NEG_INF
                primary[idx] = _gumbel_argmax(raw, g).double()
            elif mode == 'copy':
                extras[ext] = raw.reshape(-1)
            elif mode == 'curve_y':
                extras[ext] = suffix_argmax(raw, g).double().reshape(-1)
            elif mode == 'cardinality':
                extras[ext] = sample_cardinality(raw, info['key'][3], info['key'][4], g).double().reshape(-1)
            elif mode == 'luminance':
                z = torch.randn(n, dtype=torch.float64, device=self.device, generator=g)
                sigma = raw[:, 1].clamp(min=math.log(1e-3)).exp()
                primary[idx] = laws.bound_centre(raw[:, 0], sigma, 0., 1.) + sigma * z * NOISE
            else:
                value, comp = sample_normal_rows(raw, self._class_constants[c], hid, g)
                primary[idx] = value
                if mode == 'tone':
                    extras[ext] = comp.double()

    def use_stream(self, enabled=True):
        self.stream = torch.cuda.Stream(device=self.device) if enabled and self.device.type == 'cuda' else None
        return self.stream is not None

    def mark_inputs(self):
        """Call after (re)building taps/projections on the current stream."""
        if self.stream is not None:
            self.inputs_event = torch.cuda.Event()
            self.inputs_event.record(torch.cuda.current_stream(self.device))

    def round(self, items, taps, projected, block_tokens):
        if self.stream is None:
            return self._round(items, taps, projected, block_tokens)
        with torch.cuda.stream(self.stream):
            if self.inputs_event is not None:
                self.stream.wait_event(self.inputs_event)
            return self._round(items, taps, projected, block_tokens)

    def reseed(self, update):
        """Draw streams as a function of (seed, update): a resumed run samples
        exactly what the uninterrupted run would at the same update."""
        base = self.seed + 7919 * (update + 1)
        self._class_weights = None
        self.generator.manual_seed(base)
        self.cpu_generator.manual_seed(base + 1)
        self.rng = np.random.default_rng(base + 2)

    @torch.no_grad()
    def _round(self, items, taps, projected, block_tokens):
        """items: list of (request, prefix_cache, block). Returns StageResults."""
        import time
        t = self.t
        t0 = time.perf_counter()
        unique, unique_blocks, row_of = [], [], []
        s_shared = {}
        for request, prefix, block in items:
            if request.stage == 'S':
                key = block
                if key not in s_shared:
                    s_shared[key] = len(unique)
                    unique.append(stage_record(t, request, prefix, t.s_rows))
                    unique_blocks.append(block)
                row_of.append(s_shared[key])
            else:
                row_of.append(len(unique))
                unique.append(stage_record(t, request, prefix))
                unique_blocks.append(block)
        from .rl import BUCKET_RATIO
        batch = collate(unique, self.schema, loss_denominator=1, blocks=unique_blocks, block_tokens=block_tokens,
                        bucket_ratio=BUCKET_RATIO,
                        all_outputs=True, max_rows=self.max_rows)
        q_off, q_head, q_slot = batch['q_off'], batch['q_head'], batch['q_slot']
        t1 = time.perf_counter()
        banked = BANKED_SAMPLING
        skip = ('q_off', 'q_head', 'q_slot', 'row_record', 'q_position') + (('head_plans',) if banked else ())
        device_batch = to_device_packed(({k: v for k, v in batch.items() if k not in skip}), self.device)
        if banked:
            flat_out = decoder_flat(self.decoder, device_batch, taps, projected=projected)
        else:
            outputs = decoder_outputs(self.decoder, device_batch, taps, projected=projected)
        # rollout-level query list
        rq_off = np.zeros(len(items) + 1, np.int64)
        flats = []
        for i, u in enumerate(row_of):
            flats.append(np.arange(q_off[u], q_off[u + 1]))
            rq_off[i + 1] = rq_off[i] + len(flats[-1])
        flat = np.concatenate(flats) if flats else np.zeros(0, np.int64)
        rq_head, rq_slot = q_head[flat], q_slot[flat]
        ext_w = self.ext_width[rq_head]
        ext_off = np.concatenate(([0], np.cumsum(ext_w)))
        n = len(flat)
        primary = torch.zeros(n, dtype=torch.float64, device=self.device)
        extras = torch.zeros(int(ext_off[-1]), dtype=torch.float64, device=self.device)
        if banked:
            self._sample_banked(flat_out, batch['q_position'][flat], rq_head, ext_off, primary, extras)
        order = np.argsort(rq_head, kind='stable')
        heads_present = np.unique(rq_head) if not banked else np.zeros(0, np.int64)
        bounds = np.searchsorted(rq_head[order], heads_present, side='left')
        bounds = np.append(bounds, len(order))
        # every index array of the round in ONE non-blocking upload
        pieces, spans = [], {}
        cursor = 0
        for k, h in enumerate(heads_present):
            if t.heads[h].output_width == 0:
                continue
            members = order[bounds[k]:bounds[k + 1]]
            parts = [members, rq_slot[members]]
            if self.ext_width[h]:
                w = int(self.ext_width[h])
                parts.append((ext_off[members][:, None] + np.arange(w)[None, :]).reshape(-1))
            span = []
            for part in parts:
                span.append((cursor, cursor + len(part)))
                pieces.append(part)
                cursor += len(part)
            spans[int(h)] = span
        packed_index = torch.from_numpy(np.concatenate(pieces).astype(np.int64) if pieces else
                                        np.zeros(0, np.int64)).to(self.device, non_blocking=True)
        g = self.generator
        for k, h in enumerate(heads_present):
            head = t.heads[h]
            if head.output_width == 0:
                continue
            members = order[bounds[k]:bounds[k + 1]]
            span = spans[int(h)]
            idx = packed_index[span[0][0]:span[0][1]]
            raw = outputs[int(h)].index_select(0, packed_index[span[1][0]:span[1][1]]).double()
            if self.capture is not None:
                self.capture.append((idx.cpu(), raw.cpu()))
            special = t.special[h]
            ext_index = packed_index[span[2][0]:span[2][1]] if len(span) > 2 else None
            if head.kind == 'presence':
                u = torch.rand(len(members), dtype=torch.float64, device=self.device, generator=g)
                primary[idx] = (u < torch.sigmoid(raw[:, 0] / NOISE)).double()
            elif head.kind == 'categorical':
                if special == engine.LAW_DAB:
                    extras[ext_index] = raw.reshape(-1)
                elif special == engine.LAW_CURVE_Y:
                    extras[ext_index] = suffix_argmax(raw, g).double().reshape(-1)
                elif len(head.values) == 1:
                    primary[idx] = 0.
                else:
                    primary[idx] = _gumbel_argmax(raw, g).double()
            elif head.kind == 'knot_vector':
                extras[ext_index] = sample_cardinality(raw, head.minimum, head.maximum, g).double().reshape(-1)
            elif special == engine.LAW_LUMINANCE:
                z = torch.randn(len(members), dtype=torch.float64, device=self.device, generator=g)
                sigma = raw[:, 1].clamp(min=math.log(1e-3)).exp()
                primary[idx] = laws.bound_centre(raw[:, 0], sigma, 0., 1.) + sigma * z * NOISE
            elif special == engine.LAW_SPLIT:
                extras[ext_index] = raw.reshape(-1)
            elif special == engine.LAW_TONE:
                value, comp = sample_normal(raw, head, g, with_component=True)
                primary[idx] = value
                extras[ext_index] = comp.double()
            else:
                primary[idx] = sample_normal(raw, head, g)
        packed = torch.cat((primary, extras))
        if self.stream is not None:
            # the round's single device-to-host copy, waiting on this stream only
            host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
            host.copy_(packed, non_blocking=True)
            done = torch.cuda.Event()
            done.record(self.stream)
            done.synchronize()
            packed = host.numpy()
        else:
            packed = packed.cpu().numpy()   # the round's single device-to-host copy
        t2 = time.perf_counter()
        self.timing['collate_seconds'] += t1 - t0
        self.timing['device_and_copy_seconds'] += t2 - t1
        primary_h, extras_h = packed[:n], packed[n:]
        results = []
        for i, (request, _, _) in enumerate(items):
            a, b = rq_off[i], rq_off[i + 1]
            results.append(StageResult(self, primary_h[a:b], extras_h, ext_off[a:b + 1], request))
        self.rounds.append({'requests': len(items), 'unique_rows': len(unique), 'queries': n,
                            'stages': sorted({r.stage for r, _, _ in items})})
        return results


class RolloutRunner:
    """Steppable driver of engine generators (see run_rollouts).

    step(block) runs at most one round. With block=False it returns False when
    every active rollout waits on an unfinished raster, so the caller can put
    other GPU work (learning passes) in that gap. Blocks (photo contexts) can
    be appended for repairs with add_blocks; rollouts with add.
    """

    def __init__(self, sampler, taps, block_tokens, *, rasterize, on_done=None):
        self.sampler, self.taps, self.block_tokens = sampler, list(taps), list(block_tokens)
        self.rasterize, self.on_done = rasterize, on_done
        self.projected = None
        self.states = []
        self.active = 0

    def add_blocks(self, taps, block_tokens):
        """Append token blocks; returns the index of the first new block."""
        import torch
        first = len(self.block_tokens)
        self.taps = [torch.cat((a, b)) for a, b in zip(self.taps, taps)]
        self.block_tokens.extend(block_tokens)
        if self.projected is not None:
            from .decoder import project_taps
            with torch.no_grad():
                self.projected = [torch.cat((a, b)) for a, b in
                                  zip(self.projected, project_taps(self.sampler.decoder, taps))]
        self.sampler.mark_inputs()
        return first

    def add(self, rollouts, *, wave=None):
        import time
        host = time.perf_counter()
        added = []
        for r in rollouts:
            if wave is not None:
                r = {**r, 'wave': wave}
            cache = PrefixCache(self.sampler.t, r['log'])
            try:
                request = next(r['gen'])
                state = {'request': request, 'cache': cache, 'raster': None, 'done': None, **r}
            except StopIteration as stop:
                state = {'done': stop.value, **r}
                if self.on_done is not None:
                    self.on_done(state)
            self.states.append(state)
            added.append(state)
        self.sampler.timing['engine_host_seconds'] += time.perf_counter() - host
        return added

    def pending(self):
        return any(s['done'] is None for s in self.states)

    def step(self, block=True):
        import time
        sampler = self.sampler
        pending = [s for s in self.states if s['done'] is None]
        if not pending:
            return False
        last_wave = max(s.get('wave', 0) for s in pending)
        live = [s for s in pending if s.get('wave', 0) <= self.active]
        for s in live:
            if s['request'].stage == 'V' and s['raster'] is None:
                s['raster'] = self.rasterize(s['block'], s['request'].structural)
        ready = [s for s in live if s['request'].stage != 'V' or s['raster'].ready()]
        # Waves: a later wave starts only when every active rollout waits on a
        # raster, so its S..G rounds run on the GPU while those rasters render.
        if self.active < last_wave and not any(s['request'].stage != 'V' for s in live):
            self.active += 1
            if not ready:
                return True
        if not ready:
            if not block:
                return False
            waiting = [s for s in live if s['request'].stage == 'V']
            if WAIT_ANY:
                # Block only until the next pool result, then run a V round for
                # every raster that is ready: the GPU does not wait on the
                # wave's slowest raster.
                started = time.perf_counter()
                with sampler.span('round_raster_wait'):
                    handles = [s['raster'] for s in waiting]
                    need = min(WAIT_MIN, len(handles))
                    while True:
                        _wait_any(handles)
                        if sum(h.ready() for h in handles) >= need or getattr(handles[0], 'pool', None) is None:
                            break
                sampler.timing['raster_wait_seconds'] += time.perf_counter() - started
                ready = [s for s in waiting if s['raster'].ready()]
                if not ready:
                    return True
            else:
                ready = waiting
        waited = time.perf_counter()
        held = []
        with sampler.span('round_raster_wait'):
            for s in ready:
                if s['request'].stage == 'V':
                    try:
                        s['request'].raster = s['raster'].result()
                    except Exception as error:
                        # The original observe_rasters raises at the same point; the
                        # attempt is held (G4 holds its batch). The driver decides.
                        held.append(s)
                        _hold(s, 'raster: ' + str(error)[:300])
                        if self.on_done is not None:
                            self.on_done(s)
        sampler.timing['raster_wait_seconds'] += time.perf_counter() - waited
        ready = [s for s in ready if s not in held]
        if not ready:
            return True
        if self.projected is None:
            import torch
            from .decoder import project_taps
            with torch.no_grad():
                self.projected = project_taps(sampler.decoder, self.taps)
            sampler.mark_inputs()
        with sampler.span('round_decoder'):
            results = sampler.round([(s['request'], s['cache'], s['block']) for s in ready], self.taps,
                                    self.projected, self.block_tokens)
        host = time.perf_counter()
        with sampler.span('round_engine'):
            for s, result in zip(ready, results):
                try:
                    s['request'] = s['gen'].send(result)
                    s['raster'] = None
                except StopIteration as stop:
                    s['done'] = stop.value
                    if self.on_done is not None:
                        self.on_done(s)
                except (engine.EngineHeld, ValueError) as error:
                    _hold(s, 'engine: ' + str(error)[:300])
                    if self.on_done is not None:
                        self.on_done(s)
        sampler.timing['engine_host_seconds'] += time.perf_counter() - host
        return True


def run_rollouts(sampler, rollouts, taps, block_tokens, *, rasterize, on_done=None):
    """Drive engine generators to completion.

    rollouts: list of dicts with 'gen', 'log', 'block' (and optional 'wave').
    rasterize(block, structural) -> handle with .ready()/.result() giving
    raster rows. Returns the finished logs in input order.
    """
    runner = RolloutRunner(sampler, taps, block_tokens, rasterize=rasterize, on_done=on_done)
    runner.add(rollouts)
    while runner.pending():
        runner.step(block=True)
    return [s['done'] for s in runner.states]


# True: a blocking step waits for the next raster result, not for all of them.
WAIT_ANY = True
# ... and for at least this many ready rasters (or all pending ones): tiny V
# rounds cost a full per-head launch loop each.
WAIT_MIN = 1


def _wait_any(handles):
    pool = getattr(handles[0], 'pool', None) if handles else None
    if pool is not None:
        if sum(h.ready() for h in handles) < min(WAIT_MIN, len(handles)):
            pool.poll(block=True)
    elif handles:
        try:
            handles[0].result()
        except Exception:
            pass        # surfaces again in the round, where the rollout is held


def _hold(state, reason):
    log = state['log']
    log.terminal, log.invalid_reason = 'held', reason
    state['done'] = log
    try:
        state['gen'].close()
    except Exception:
        pass


class InlineRaster:
    """Synchronous raster handle (tests, or a single-process driver).
    ``fn`` computes the rows lazily, so its errors surface in result()."""

    def __init__(self, rows=None, fn=None):
        self.rows, self.fn = rows, fn

    def ready(self):
        return True

    def result(self):
        if self.fn is not None:
            self.rows, self.fn = self.fn(), None
        return self.rows
