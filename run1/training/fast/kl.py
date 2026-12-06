"""Exact per-decision KL(pi_a || pi_r) between two policies' laws for one decision.

Both policies score the same sampled prefix, so a decision has the same
constants (range, default atoms, neighbours) under both and only the head
outputs differ. Closed forms, float64, differentiable in the first policy:

  bernoulli, categorical                       sums over the support
  censored normal (with default atoms)         atoms + the normal on (low, high)
  conditional censored normal (curve splits)   the same, restricted to the atoms and the interval
                                               strictly between the neighbours and renormalized
  luminance censoring                          censored normal on [previous, 1], no default atoms

The knot-vector cardinality law (a Poisson-binomial conditioned on its count)
has no closed form here: its KL needs the conditional marginals of every
position, i.e. a second derivative through the count recurrence. It is left to
the sampled log-ratio. The uniform law is the same constant under both
policies: its KL is zero.

Diagnostics and experimental arms only (training.fast.rl.trace_terms); the
adopted estimator does not call this module.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import laws
from .batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM, K_UNIF

EXACT_KINDS = (K_BERN, K_CAT, K_CNORM, K_CCNORM, K_LUM)
SAMPLED_KINDS = (K_CARD,)
NEG_INF = float('-inf')


def bernoulli(logit_a, logit_r):
    p = torch.sigmoid(logit_a)
    return p * (F.logsigmoid(logit_a) - F.logsigmoid(logit_r)) + (1 - p) * (F.logsigmoid(-logit_a) - F.logsigmoid(-logit_r))


def categorical(logits_a, logits_r, pad=None):
    """KL over the support; ``pad`` marks columns outside it (their logits are -inf under both)."""
    la, lr = F.log_softmax(logits_a, dim=1), F.log_softmax(logits_r, dim=1)
    if pad is not None:
        la, lr = torch.where(pad, 0., la), torch.where(pad, 0., lr)
        return torch.where(pad, 0., la.exp() * (la - lr)).sum(dim=1)
    return (la.exp() * (la - lr)).sum(dim=1)


def _log_phi(z):
    return -.5 * z.square() - laws.HALF_LOG_2PI


def _normal_part(mean_a, log_sigma_a, sigma_a, log_w0_a, mean_r, log_sigma_r, sigma_r, log_w0_r, lo, hi):
    """The continuous component on (lo, hi).

    Returns (log mass under a, mean log-ratio): log of w0_a * (Phi(beta) - Phi(alpha)) and the
    average over that truncated normal of log[w0_a n_a(x)] - log[w0_r n_r(x)]. With
    u = (x - mean_a) / sigma_a: the average of u is M1 and of u^2 is M2 (truncated-normal moments).
    """
    alpha, beta = (lo - mean_a) / sigma_a, (hi - mean_a) / sigma_a
    log_z = laws._interval_mass(mean_a, sigma_a, 0., lo, hi)
    pa, pb = (_log_phi(alpha) - log_z).exp(), (_log_phi(beta) - log_z).exp()
    m1 = pa - pb
    m2 = 1. + alpha * pa - beta * pb
    ratio, delta = sigma_a / sigma_r, (mean_a - mean_r) / sigma_r
    mean_log_ratio = (log_w0_a - log_w0_r + log_sigma_r - log_sigma_a - .5 * m2
                      + .5 * (ratio.square() * m2 + 2. * ratio * delta * m1 + delta.square()))
    return log_w0_a + log_z, mean_log_ratio


def _atom_masses(terms, flags, valid):
    """log mass of every atom group [E, K]; invalid groups return 0 (callers mask them)."""
    masked = torch.where(flags, terms[:, None, :], NEG_INF)
    masked = torch.where(valid[:, :, None], masked, 0.)
    return torch.logsumexp(masked, dim=2)


def _scales(x, floor):
    log_sigma = torch.maximum(x[:, 1], floor)
    return log_sigma, log_sigma.exp()


def censored_normal(x_a, x_r, c, c_r=None):
    """x = [mean, log_scale, atom logits...] per decision; c_r: the reference's constants when its
    sigma floor differs (default: the same constants)."""
    c_r = c if c_r is None else c_r
    low, high = c['low'], c['high']
    ls_a, s_a = _scales(x_a, c['log_floor'])
    ls_r, s_r = _scales(x_r, c_r['log_floor'])
    m_a, m_r = laws.bound_centre(x_a[:, 0], s_a, low, high), laws.bound_centre(x_r[:, 0], s_r, low, high)
    lw_a, lw_r = F.log_softmax(x_a[:, 2:], dim=1), F.log_softmax(x_r[:, 2:], dim=1)
    flags, valid = c['kl_atom_flags'], c['kl_atom_valid']
    la = _atom_masses(laws._atom_terms(m_a, s_a, lw_a, low, high), flags, valid)
    lr = _atom_masses(laws._atom_terms(m_r, s_r, lw_r, low, high), flags, valid)
    atoms = torch.where(valid, la.exp() * (la - lr), 0.).sum(dim=1)
    log_mass, ratio = _normal_part(m_a, ls_a, s_a, lw_a[:, 0], m_r, ls_r, s_r, lw_r[:, 0], low, high)
    return atoms + log_mass.exp() * ratio


def conditional_censored_normal(x_a, x_r, c, c_r=None):
    """The base law restricted to the atoms and interval strictly between the neighbours."""
    c_r = c if c_r is None else c_r
    low, high = c['low'], c['high']
    ls_a, s_a = _scales(x_a, c['log_floor'])
    ls_r, s_r = _scales(x_r, c_r['log_floor'])
    m_a, m_r = laws.bound_centre(x_a[:, 0], s_a, low, high), laws.bound_centre(x_r[:, 0], s_r, low, high)
    lw_a, lw_r = F.log_softmax(x_a[:, 2:], dim=1), F.log_softmax(x_r[:, 2:], dim=1)
    flags, valid, interval = c['atom_flags'], c['atom_valid'], c['interval_valid']
    la = _atom_masses(laws._atom_terms(m_a, s_a, lw_a, low, high), flags, valid)
    lr = _atom_masses(laws._atom_terms(m_r, s_r, lw_r, low, high), flags, valid)
    lo = torch.where(interval, c['interval_lo'], low)
    hi = torch.where(interval, c['interval_hi'], high)
    mass_a, ratio = _normal_part(m_a, ls_a, s_a, lw_a[:, 0], m_r, ls_r, s_r, lw_r[:, 0], lo, hi)
    mass_r = lw_r[:, 0] + laws._interval_mass(m_r, s_r, 0., lo, hi)
    pieces_a = torch.cat((torch.where(valid, la, NEG_INF), torch.where(interval, mass_a, NEG_INF)[:, None]), dim=1)
    pieces_r = torch.cat((torch.where(valid, lr, NEG_INF), torch.where(interval, mass_r, NEG_INF)[:, None]), dim=1)
    norm_a, norm_r = torch.logsumexp(pieces_a, dim=1), torch.logsumexp(pieces_r, dim=1)
    atoms = torch.where(valid, (la - norm_a[:, None]).exp() * (la - lr), 0.).sum(dim=1)
    normal = torch.where(interval, (mass_a - norm_a).exp() * ratio, 0.)
    return atoms + normal + norm_r - norm_a


def luminance(x_a, x_r, c, c_r=None):
    """Censored normal on [previous, 1]: atoms at both ends, no default atoms."""
    c_r = c if c_r is None else c_r
    previous = c['previous']
    one = torch.ones_like(previous)
    ls_a = torch.maximum(torch.maximum(x_a[:, 1], c['log_floor_base']), c['log_floor'])
    ls_r = torch.maximum(torch.maximum(x_r[:, 1], c_r['log_floor_base']), c_r['log_floor'])
    s_a, s_r = ls_a.exp(), ls_r.exp()
    m_a, m_r = laws.bound_centre(x_a[:, 0], s_a, 0., 1.), laws.bound_centre(x_r[:, 0], s_r, 0., 1.)
    la = torch.stack((torch.special.log_ndtr((previous - m_a) / s_a), torch.special.log_ndtr((m_a - 1.) / s_a)), dim=1)
    lr = torch.stack((torch.special.log_ndtr((previous - m_r) / s_r), torch.special.log_ndtr((m_r - 1.) / s_r)), dim=1)
    atoms = (la.exp() * (la - lr)).sum(dim=1)
    interval = previous < 1.
    lo = torch.where(interval, previous, one - 1.)
    zero = torch.zeros_like(m_a)
    log_mass, ratio = _normal_part(m_a, ls_a, s_a, zero, m_r, ls_r, s_r, zero, lo, one)
    return atoms + torch.where(interval, log_mass.exp() * ratio, 0.)


def _normal_kl(mean_a, log_sigma_a, mean_r, log_sigma_r):
    return log_sigma_r - log_sigma_a + ((2. * log_sigma_a).exp() + (mean_a - mean_r).square()) \
        / (2. * (2. * log_sigma_r).exp()) - .5


def latent(kind, x_a, x_r, c, c_r=None):
    """An upper bound on the exact KL that keeps pulling when a slider is pinned on a range limit.

    A censored normal is a deterministic function of latent draws: which component (the normal
    or a default atom) and, for the normal, an uncensored value that is then clipped to the
    range. The KL of those latent draws, KL(component weights) + w_normal * KL(N_a || N_r), is
    never smaller than the KL of the censored values (clipping can only merge outcomes). Unlike
    the exact KL it does not go flat once the actor's mean has left the range: there the censored
    law is a point mass on the limit whatever the mean is, so neither the sampled log-ratio nor
    the exact KL moves the mean back, while the latent KL still grows with the distance of the
    means. Used for the censored normal and the luminance law; the conditional law (a
    renormalized restriction, where the bound does not hold) and the discrete laws use ``exact``.
    """
    c_r = c if c_r is None else c_r
    if kind == K_CNORM:
        weights, normal = latent_parts(x_a, x_r, c, c_r)
        return weights + normal
    if kind == K_LUM:
        ls_a = torch.maximum(torch.maximum(x_a[:, 1], c['log_floor_base']), c['log_floor'])
        ls_r = torch.maximum(torch.maximum(x_r[:, 1], c_r['log_floor_base']), c_r['log_floor'])
        m_a, m_r = laws.bound_centre(x_a[:, 0], ls_a.exp(), 0., 1.), laws.bound_centre(x_r[:, 0], ls_r.exp(), 0., 1.)
        return _normal_kl(m_a, ls_a, m_r, ls_r)
    return exact(kind, x_a, x_r, c, c_r)


def latent_parts(x_a, x_r, c, c_r=None):
    """The two terms of ``latent`` for a censored normal, per decision: (KL of the component
    weights, i.e. of the "default or set" draw; the normal component's weight times the KL of the
    uncensored normals). Their sum is ``latent``. Separate so that each can carry its own
    penalty weight (rl.weighted_latent, ``--beta-by-width``)."""
    c_r = c if c_r is None else c_r
    ls_a, s_a = _scales(x_a, c['log_floor'])
    ls_r, s_r = _scales(x_r, c_r['log_floor'])
    m_a = laws.bound_centre(x_a[:, 0], s_a, c['low'], c['high'])
    m_r = laws.bound_centre(x_r[:, 0], s_r, c['low'], c['high'])
    lw_a, lw_r = F.log_softmax(x_a[:, 2:], dim=1), F.log_softmax(x_r[:, 2:], dim=1)
    real = torch.isfinite(lw_r) & torch.isfinite(lw_a.detach())
    la, lr = torch.where(real, lw_a, 0.), torch.where(real, lw_r, 0.)
    weights = torch.where(real, la.exp() * (la - lr), 0.).sum(dim=1)
    return weights, lw_a[:, 0].exp() * _normal_kl(m_a, ls_a, m_r, ls_r)


def exact(kind, x_a, x_r, c, c_r=None):
    """KL per decision for one bank kind entry, or None for a kind left sampled."""
    if kind == K_BERN:
        return bernoulli(x_a[:, 0], x_r[:, 0])
    if kind == K_CAT:
        return categorical(x_a, x_r, c.get('pad'))
    if kind == K_CNORM:
        return censored_normal(x_a, x_r, c, c_r)
    if kind == K_CCNORM:
        return conditional_censored_normal(x_a, x_r, c, c_r)
    if kind == K_LUM:
        return luminance(x_a, x_r, c, c_r)
    if kind == K_UNIF:
        return None
    return None
