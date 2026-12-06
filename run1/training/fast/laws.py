"""Vectorized float64 log-probabilities for the seven action-event laws.

Each function reproduces one primitive from policy_probability_v1 (and the
curve/geometry builders that wrap them) for a whole batch of teacher-forced
events at once. Inputs are head outputs already gathered per event; every
value-dependent branch of the original is resolved on the host when the batch
is built, so nothing here reads a GPU value back to Python.

Returns (raw, normalized) log-probabilities. ``raw`` feeds whole-trace
probabilities (RL); ``normalized`` feeds the SFT stage means.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

HALF_LOG_2PI = .5 * math.log(2 * math.pi)
LOG2 = math.log(2)
NEG_INF = float('-inf')


def bernoulli(logit, sign):
    """Bernoulli: logsigmoid(logit) if value else logsigmoid(-logit)."""
    lp = F.logsigmoid(logit * sign)
    return lp, lp


def categorical(logits, start, target):
    """Categorical over logits[start:]; target indexes the full row.

    Covers head categoricals (start=0) and ordered curve categoricals, whose
    support is previous..high and whose logits are the trailing slice.
    """
    if start is not None:
        positions = torch.arange(logits.shape[1], device=logits.device)
        logits = logits.masked_fill(positions[None, :] < start[:, None], NEG_INF)
    lp = logits.gather(1, target[:, None]).squeeze(1) - torch.logsumexp(logits, dim=1)
    return lp, lp


def cardinality(logits, bits, minimum, maximum):
    """Poisson-binomial knot vector with count in [minimum, maximum].

    Same recurrence as CardinalityBernoulli._dp, batched over events that share
    (positions, minimum, maximum); the width grows exactly as the original.
    """
    on = F.logsigmoid(logits)
    off = F.logsigmoid(-logits)
    selected = torch.where(bits, on, off).sum(dim=1)
    dp = logits.new_zeros((logits.shape[0], 1))
    for i in range(logits.shape[1]):
        o, a = off[:, i:i + 1], on[:, i:i + 1]
        dp = torch.cat((dp[:, :1] + o, torch.logaddexp(dp[:, 1:] + o, dp[:, :-1] + a),
                        dp[:, -1:] + a), dim=1)[:, :maximum + 1]
    lp = selected - torch.logsumexp(dp[:, minimum:maximum + 1], dim=1)
    return lp, lp


# EXPERIMENTAL (brush-mask test, results_20261111_rl_brush; measurement only, off by default).
# When set to k, the centre of every censored-normal law (plain, conditional, luminance) is
# bounded at [low - k sigma, high + k sigma] wherever the law is evaluated or sampled, for the
# actor and the frozen reference alike. The probability of a range limit is then at most
# Phi(k) instead of reaching 1, so samples keep landing inside the range. The gradient is
# passed straight through the bound (the head output keeps receiving the gradient of the
# bounded centre), so a saturated centre is still moved by the penalty. None = the adopted law.
CENTRE_BOUND = None


def bound_centre(mean, sigma, low, high):
    """The law's centre: ``mean`` itself, or with CENTRE_BOUND = k the mean limited to
    [low - k sigma, high + k sigma] (value) with the gradient of ``mean`` (straight-through).
    Luminance uses its field range [0, 1], which the sampler knows without the previous value."""
    if CENTRE_BOUND is None:
        return mean
    reach = CENTRE_BOUND * sigma.detach()
    bounded = torch.minimum(torch.maximum(mean.detach(), low - reach), high + reach)
    return mean + (bounded - mean.detach())


def _scale(log_scale, log_floor):
    log_sigma = torch.maximum(log_scale, log_floor)
    return log_sigma, log_sigma.exp()


def _atom_terms(mean, sigma, log_w, low, high):
    """Candidate atom terms: [low tail, high tail, default_0, default_1, ...]."""
    low_tail = log_w[:, 0] + torch.special.log_ndtr((low - mean) / sigma)
    high_tail = log_w[:, 0] + torch.special.log_ndtr((mean - high) / sigma)
    return torch.cat((low_tail[:, None], high_tail[:, None], log_w[:, 1:]), dim=1)


def _masked_logsumexp(terms, flags):
    return torch.logsumexp(torch.where(flags, terms, NEG_INF), dim=1)


def _interior(value, mean, log_sigma, sigma, log_w0):
    z = (value - mean) / sigma
    return log_w0 - .5 * z.square() - log_sigma - HALF_LOG_2PI


def censored_normal(mean, log_scale, atom_logits, c):
    """CensoredNormal(low, high, mean, log_scale, defaults, atom_logits).

    c holds per-event constants: low, high, value, log_floor, log_range,
    is_atom (bool), flags (bool [E, 2+D]) selecting candidate atom terms.
    atom_logits is [E, 1+D] with -inf padding; events without defaults carry
    [0, -inf, ...], matching the original zeros(1) atom head.
    """
    log_sigma, sigma = _scale(log_scale, c['log_floor'])
    mean = bound_centre(mean, sigma, c['low'], c['high'])
    log_w = F.log_softmax(atom_logits, dim=1)
    interior = _interior(c['value'], mean, log_sigma, sigma, log_w[:, 0])
    atom = _masked_logsumexp(_atom_terms(mean, sigma, log_w, c['low'], c['high']), c['flags'])
    raw = torch.where(c['is_atom'], atom, interior)
    normalized = torch.where(c['is_atom'], atom, interior + c['log_range'])
    return raw, normalized


def _interval_mass(mean, sigma, log_w0, lo, hi):
    """CensoredNormal.normal_interval_log_mass with both branches made safe."""
    lo_z = (lo - mean) / sigma
    hi_z = (hi - mean) / sigma
    positive = lo_z >= 0
    a = torch.where(positive, torch.special.log_ndtr(-lo_z), torch.special.log_ndtr(hi_z))
    b = torch.where(positive, torch.special.log_ndtr(-hi_z), torch.special.log_ndtr(lo_z))
    x = b - a
    small = x < -LOG2
    x_small = torch.where(small, x, -1.)
    x_large = torch.where(small, -1., x)
    logdiff = torch.where(small, torch.log1p(-x_small.exp()), torch.log(-torch.expm1(x_large)))
    return log_w0 + a + logdiff


def conditional_censored_normal(mean, log_scale, atom_logits, c):
    """ConditionalCensoredNormal(base, previous, following) for curve splits.

    Extra constants: atom_flags (bool [E, K, 2+D]) and atom_valid (bool [E, K])
    for the base atoms strictly between neighbours; interval_lo/hi and
    interval_valid for the continuous component.
    """
    log_sigma, sigma = _scale(log_scale, c['log_floor'])
    mean = bound_centre(mean, sigma, c['low'], c['high'])
    log_w = F.log_softmax(atom_logits, dim=1)
    terms = _atom_terms(mean, sigma, log_w, c['low'], c['high'])
    interior = _interior(c['value'], mean, log_sigma, sigma, log_w[:, 0])
    atom = _masked_logsumexp(terms, c['flags'])
    components = [torch.where(c['atom_valid'][:, k],
                              _masked_logsumexp(terms, c['atom_flags'][:, k]), NEG_INF)
                  for k in range(c['atom_flags'].shape[1])]
    lo = torch.where(c['interval_valid'], c['interval_lo'], c['low'])
    hi = torch.where(c['interval_valid'], c['interval_hi'], c['high'])
    interval = _interval_mass(mean, sigma, log_w[:, 0], lo, hi)
    components.append(torch.where(c['interval_valid'], interval, NEG_INF))
    log_normalizer = torch.logsumexp(torch.stack(components, dim=1), dim=1)
    raw = torch.where(c['is_atom'], atom, interior) - log_normalizer
    normalized = torch.where(c['is_atom'], atom, interior + c['log_range']) - log_normalizer
    return raw, normalized


def luminance(mean, log_scale, c):
    """LuminanceCensoring(previous, mean, log_scale): CensoredNormal on [p, 1].

    The base floor (1e-3 of [0, 1]) applies first, then the conditional floor
    (1e-3 of [p, 1]). No range Jacobian: normalized equals raw.
    """
    log_sigma = torch.maximum(torch.maximum(log_scale, c['log_floor_base']), c['log_floor'])
    sigma = log_sigma.exp()
    mean = bound_centre(mean, sigma, 0., 1.)
    low_tail = torch.special.log_ndtr((c['previous'] - mean) / sigma)
    high_tail = torch.special.log_ndtr((mean - 1.) / sigma)
    z = (c['value'] - mean) / sigma
    interior = 0. - .5 * z.square() - log_sigma - HALF_LOG_2PI
    lp = torch.where(c['at_previous'], low_tail, torch.where(c['at_one'], high_tail, interior))
    return lp, lp


def cardinality_merged(logits, c):
    """``cardinality`` for every knot-vector event at once, whatever its length or bounds.

    logits [E, P] are right-padded (``c['valid']``). The DP keeps a fixed
    ``S`` states; unreachable states hold a finite sentinel, padded positions
    are identity steps, and a guard stops the top state wrapping into state 0.
    Every reachable state follows the original recurrence operation for
    operation, so its values are the same; the allowed-count mask applies at
    the end. Steps = the longest event, not the sum over shapes.
    """
    on = F.logsigmoid(logits)
    off = F.logsigmoid(-logits)
    valid = c['valid']
    selected = torch.where(valid, torch.where(c['bits'], on, off), 0.).sum(dim=1)
    stay = torch.where(valid, off, 0.)
    sentinel = c['guard'][0]
    move = torch.where(valid, on, sentinel)
    if c.get('chunk'):
        dp = _chunked_counts(stay, move, c)
    else:
        dp = _count_dp(stay, move, c['dp0'], c['guard'])
    lp = selected - torch.logsumexp(torch.where(c['allowed'], dp, NEG_INF), dim=1)
    return lp, lp


def _count_dp(stay, move, dp, guard):
    """Fixed-width success-count DP over positions (columns), one step per position."""
    adds = move[:, :, None] + guard[None, None, :]
    for o, a in zip(stay.unbind(1), adds.unbind(1)):
        dp = torch.logaddexp(dp + o[:, None], torch.roll(dp, 1, 1) + a)
    return dp


def _chunked_counts(stay, move, c):
    """Count distribution as chunk distributions convolved in turn (log space).

    Each chunk's success-count distribution comes from the same DP, run for
    all chunks at once; the running distribution over the S kept states is
    then convolved with each chunk's. Mathematically the same distribution as
    one step per position; the summation order differs (float64 rounding).
    """
    E, P = stay.shape
    chunk = c['chunk']
    n = -(-P // chunk)
    sentinel = c['guard'][0]
    if n * chunk != P:
        stay = F.pad(stay, (0, n * chunk - P), value=0.)
        move = torch.cat((move, sentinel.expand(E, n * chunk - P)), dim=1)
    width = chunk + 1
    pieces = _count_dp(stay.reshape(E * n, chunk), move.reshape(E * n, chunk),
                       c['chunk_dp0'].expand(E * n, width), c['chunk_guard'])
    pieces = pieces.view(E, n, width).flip(2)          # [..., w] = log P(width-1-w successes)
    states = c['dp0'].shape[1]
    acc = None
    for piece in pieces.unbind(1):
        if acc is None:
            acc = piece.flip(1)[:, :states]
            if acc.shape[1] < states:
                acc = torch.cat((acc, sentinel.expand(E, states - acc.shape[1])), dim=1)
            continue
        padded = torch.cat((sentinel.expand(E, width - 1), acc), dim=1)
        acc = torch.logsumexp(padded.unfold(1, width, 1) + piece[:, None, :], dim=2)
    return acc
