"""Held-out loss split by decision type and position, and the slider-width census.

Measurement only: the laws and their constants are the trainer's own
(``laws``, ``batch``); nothing here changes a law, a floor or a default.

Loss split
  For every (stage group, law kind, head) group: scored events, mean NLL per
  event, mean NLL per position (a knot-vector event is one joint decision over
  its P valid positions, so its NLL is divided by P; every other event has one
  position), and the share of the SFT loss the group carries. The SFT loss of
  an original is the sum over its stage groups of the group's mean event NLL,
  so event e of original r contributes nll_e / n(r, group(e)); shares are sums
  of those contributions over the held-out set. NLL is the normalized one the
  SFT objective uses (continuous densities carry the log-range Jacobian).

Slider census (censored normal, conditional censored normal, luminance)
  Per head and per operation family: predicted sigma as a fraction of the
  slider's range and the share at the 1e-3 floor; probability on range limits
  and on default atoms against how often the human value is at a limit or a
  default; the expected share of temperature-1 samples that land on a range
  limit (the mean of that probability; samples are drawn with the laws' own
  sample(): limits are the censored tails plus any default atom at a limit);
  and |z| of interior human values under the prediction.
"""
from __future__ import annotations

import math

import numpy as np

from .batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM, K_UNIF, N_GROUPS
from .records import GROUPS, KINDS, MAX_DEFAULTS, STAGES

CONTINUOUS = (K_CNORM, K_CCNORM, K_LUM)
FLOOR = 1e-3   # policy_probability_v1.distributions.CensoredNormal: 10^-3 of the original range


def _kind_log_probs(bank, c):
    """(raw, normalized, x) for one bank kind entry, exactly as decoder.banked_log_probs."""
    import torch
    from . import laws
    kind = c['kind']
    if kind == K_UNIF:
        return c['constant'], c['constant'], None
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
    return raw, norm, x


def slider_terms(kind, x, c, floats, ints):
    """Per-event slider statistics (numpy) for one continuous kind entry.

    floats/ints: the events' compiled e_float/e_int rows (host), in entry order.
    """
    import torch
    import torch.nn.functional as F
    from . import laws
    mean, log_scale = x[:, 0], x[:, 1]
    out = {}
    if kind == K_LUM:
        floor = torch.maximum(c['log_floor_base'], c['log_floor'])
        log_sigma = torch.maximum(log_scale, floor)
        sigma = log_sigma.exp()
        previous, value = c['previous'], c['value']
        span = 1. - previous
        p_low = torch.special.log_ndtr((previous - mean) / sigma).exp()
        p_high = torch.special.log_ndtr((mean - 1.) / sigma).exp()
        out.update(p_low_tail=p_low, p_high_tail=p_high, p_default=torch.zeros_like(mean),
                   p_limit=p_low + p_high, human_limit=c['at_previous'] | c['at_one'],
                   human_default=torch.zeros_like(c['at_one']), human_atom=c['at_previous'] | c['at_one'],
                   sigma_fraction=torch.where(span > 0, sigma / span.clamp(min=1e-300), torch.nan),
                   sigma_fraction_of_field=sigma, at_floor=log_scale <= floor,
                   sigma_units=sigma, range_units=span)
    else:
        floor = c['log_floor']
        log_sigma = torch.maximum(log_scale, floor)
        sigma = log_sigma.exp()
        low, high, value = c['low'], c['high'], c['value']
        log_w = F.log_softmax(x[:, 2:], dim=1)
        terms = laws._atom_terms(mean, sigma, log_w, low, high)          # [E, 2 + D]
        n_def = torch.as_tensor(ints[:, 0], device=x.device)
        defaults = torch.as_tensor(floats[:, 3:3 + MAX_DEFAULTS], device=x.device, dtype=x.dtype)
        has_def = torch.arange(MAX_DEFAULTS, device=x.device)[None, :] < n_def[:, None]
        def_at_limit = has_def & ((defaults == low[:, None]) | (defaults == high[:, None]))
        human_default = (has_def & (defaults == value[:, None])).any(dim=1)
        human_limit = (value == low) | (value == high)
        out.update(human_limit=human_limit, human_default=human_default, human_atom=c['is_atom'],
                   sigma_fraction=sigma / (high - low), at_floor=log_scale <= floor,
                   sigma_units=sigma, range_units=high - low)
        if kind == K_CNORM:
            w_def = log_w[:, 1:].exp() * has_def
            p_low, p_high = terms[:, 0].exp(), terms[:, 1].exp()
            out.update(p_low_tail=p_low, p_high_tail=p_high, p_default=w_def.sum(dim=1),
                       p_limit=p_low + p_high + (w_def * def_at_limit).sum(dim=1))
        else:
            # Strict-neighbour measure: components are the base atoms strictly
            # between the neighbours plus the continuous interval, renormalized.
            flags, valid = c['atom_flags'], c['atom_valid']
            components = [torch.where(valid[:, k], torch.logsumexp(torch.where(flags[:, k], terms, -math.inf), dim=1),
                                      -math.inf) for k in range(flags.shape[1])]
            lo = torch.where(c['interval_valid'], c['interval_lo'], low)
            hi = torch.where(c['interval_valid'], c['interval_hi'], high)
            interval = torch.where(c['interval_valid'], laws._interval_mass(mean, sigma, log_w[:, 0], lo, hi),
                                   -math.inf)
            stacked = torch.stack(components + [interval], dim=1)
            mass = (stacked - torch.logsumexp(stacked, dim=1, keepdim=True)).exp()
            is_limit = flags[:, :, 0] | flags[:, :, 1]
            is_default = flags[:, :, 2:].any(dim=2)
            atoms = mass[:, :-1]
            out.update(p_low_tail=(atoms * flags[:, :, 0]).sum(dim=1), p_high_tail=(atoms * flags[:, :, 1]).sum(dim=1),
                       p_default=(atoms * is_default).sum(dim=1), p_limit=(atoms * is_limit).sum(dim=1),
                       sigma_fraction_of_interval=torch.where(hi > lo, sigma / (hi - lo).clamp(min=1e-300), torch.nan))
    z = (value - mean) / sigma
    out['z'] = torch.where(out['human_atom'], torch.nan, z)
    # how far the predicted centre lies outside the slider's range, in predicted sigmas (<= 0: inside).
    # Luminance against its field range [0, 1], as laws.bound_centre does.
    lo, hi = (torch.zeros_like(mean), torch.ones_like(mean)) if kind == K_LUM else (c['low'], c['high'])
    out['centre_excess_sigma'] = torch.maximum(lo - mean, mean - hi) / sigma
    return {k: v.detach().cpu().numpy() for k, v in out.items()}


class Census:
    """Accumulates per-event loss contributions and slider terms over batches."""

    def __init__(self, head_names, operation_names):
        self.head_names, self.operation_names = list(head_names), list(operation_names)
        self.events = {k: [] for k in ('head', 'operation', 'target', 'group', 'stage', 'kind', 'positions', 'record',
                                       'nll', 'raw_nll', 'contribution', 'bits_on')}
        self.sliders = []
        self.records = 0
        self.sft = []
        self.max_sft_mismatch = 0.

    def add(self, bank, batch, sft=None):
        import torch
        meta = {k: np.asarray(v) for k, v in batch['census_host'].items()}
        counts = batch['group_counts'].detach().cpu().numpy()
        n = len(meta['kind'])
        nll = np.full(n, np.nan)
        raw_nll = np.full(n, np.nan)
        bits_on = np.full(n, -1, np.int64)
        for c in batch['bank']['kinds']:
            members = np.asarray(c['members_host'])
            raw, norm, x = _kind_log_probs(bank, c)
            nll[members] = -norm.detach().double().cpu().numpy()
            raw_nll[members] = -raw.detach().double().cpu().numpy()
            if c['kind'] == K_CARD:
                bits_on[members] = (c['bits'] & c['valid']).sum(dim=1).cpu().numpy()
            if c['kind'] in CONTINUOUS:
                terms = slider_terms(c['kind'], x, c, meta['float'][members], meta['int'][members])
                terms.update(head=meta['head'][members], operation=meta['operation'][members],
                             target=meta['target'][members], kind=np.full(len(members), c['kind']),
                             record=meta['record'][members] + self.records)
                self.sliders.append(terms)
        if np.isnan(nll).any():
            raise RuntimeError('census left an event unscored')
        segment = meta['record'] * N_GROUPS + meta['group']
        contribution = nll / counts[segment]
        B = int(batch['records'])
        per_record = np.zeros(B)
        np.add.at(per_record, meta['record'], contribution)
        if sft is not None:
            reference = sft.detach().double().cpu().numpy()
            self.max_sft_mismatch = max(self.max_sft_mismatch,
                                        float(np.max(np.abs(per_record - reference) / (1 + np.abs(reference)))))
        self.sft.append(per_record)
        for key, value in (('head', meta['head']), ('operation', meta['operation']), ('target', meta['target']),
                           ('group', meta['group']), ('stage', meta['stage']), ('kind', meta['kind']),
                           ('positions', meta['positions']), ('record', meta['record'] + self.records),
                           ('nll', nll), ('raw_nll', raw_nll), ('contribution', contribution), ('bits_on', bits_on)):
            self.events[key].append(np.asarray(value))
        self.records += B

    # ------------------------------------------------------------------ report
    def report(self):
        ev = {k: np.concatenate(v) if v else np.zeros(0) for k, v in self.events.items()}
        sft = np.concatenate(self.sft) if self.sft else np.zeros(0)
        total = float(ev['contribution'].sum())
        R = max(self.records, 1)
        rows = []
        keys = np.stack((ev['group'], ev['kind'], ev['head']), axis=1) if len(ev['kind']) else np.zeros((0, 3), int)
        for key in np.unique(keys, axis=0):
            m = (keys == key).all(axis=1)
            g, k, h = (int(v) for v in key)
            rows.append(self._split_row(ev, m, total, R, group=GROUPS[g], kind=KINDS[k], head=self.head_names[h],
                                        operations=sorted({self.operation_names[o] for o in np.unique(ev['operation'][m])})))
        rows.sort(key=lambda r: -r['sft_share'])
        by_kind = []
        for gk in np.unique(keys[:, :2], axis=0) if len(keys) else []:
            m = (keys[:, :2] == gk).all(axis=1)
            by_kind.append(self._split_row(ev, m, total, R, group=GROUPS[int(gk[0])], kind=KINDS[int(gk[1])]))
        by_kind.sort(key=lambda r: -r['sft_share'])
        stages = []
        for g, name in enumerate(GROUPS):
            m = ev['group'] == g
            if not m.any():
                continue
            row = self._split_row(ev, m, total, R, group=name)
            # The trainer's per-stage figure: mean over originals that have the
            # stage of the original's mean event NLL (heldout stage_nll_S_T_G_V).
            per = np.zeros(R); cnt = np.zeros(R)
            np.add.at(per, ev['record'][m], ev['nll'][m]); np.add.at(cnt, ev['record'][m], 1)
            has = cnt > 0
            row['stage_figure_mean_of_original_means'] = float((per[has] / cnt[has]).mean())
            row['originals_with_stage'] = int(has.sum())
            stages.append(row)
        fine = []
        sk = np.stack((ev['stage'], ev['kind']), axis=1) if len(ev['kind']) else np.zeros((0, 2), int)
        for key in np.unique(sk, axis=0):
            m = (sk == key).all(axis=1)
            fine.append(self._split_row(ev, m, total, R, stage=STAGES[int(key[0])], kind=KINDS[int(key[1])]))
        return {'schema': 'fast-step1-census/1', 'records': self.records,
                'sft_mean': float(sft.mean()) if len(sft) else None,
                'sft_mean_from_contributions': total / R,
                'max_relative_sft_mismatch_vs_stage_nll': self.max_sft_mismatch,
                'nll': 'normalized (the SFT objective); raw_nll_per_event is the unnormalized log-prob',
                'stage_totals': stages, 'by_group_and_kind': by_kind, 'by_stage_and_kind': fine,
                'loss_split': rows, 'sliders': self._sliders()}

    @staticmethod
    def _split_row(ev, m, total, R, **labels):
        n = int(m.sum())
        positions = int(ev['positions'][m].sum())
        nll = ev['nll'][m]
        row = dict(labels, events=n, events_per_original=n / R, positions=positions,
                   nll_per_event=float(nll.mean()) if n else None,
                   nll_per_position=float(nll.sum() / positions) if positions else None,
                   raw_nll_per_event=float(ev['raw_nll'][m].mean()) if n else None,
                   sft_contribution_per_original=float(ev['contribution'][m].sum()) / R,
                   sft_share=float(ev['contribution'][m].sum()) / total if total else None)
        card = m & (ev['kind'] == K_CARD)
        if card.any():
            row['knot_positions_mean'] = float(ev['positions'][card].mean())
            row['knot_bits_on_mean'] = float(ev['bits_on'][card].mean())
        return row

    def _sliders(self):
        if not self.sliders:
            return {}
        keys = set().union(*(s.keys() for s in self.sliders))
        s = {k: np.concatenate([x[k] if k in x else np.full(len(x['head']), np.nan) for x in self.sliders])
             for k in keys}
        out = {'all': _slider_stats(s, np.ones(len(s['head']), bool), self.records)}
        out['by_kind'] = {KINDS[k]: _slider_stats(s, s['kind'] == k, self.records) for k in np.unique(s['kind'])}
        out['by_scope'] = {name: _slider_stats(s, m, self.records)
                           for name, m in (('global', s['target'] < 0), ('local', s['target'] >= 0)) if m.any()}
        families = {}
        for k in np.unique(s['kind']):
            for o in np.unique(s['operation'][s['kind'] == k]):
                m = (s['kind'] == k) & (s['operation'] == o)
                families['%s | %s' % (KINDS[k], self.operation_names[o])] = _slider_stats(s, m, self.records)
        out['by_family'] = families
        out['by_head'] = {}
        for k in np.unique(s['kind']):
            for h in np.unique(s['head'][s['kind'] == k]):
                m = (s['kind'] == k) & (s['head'] == h)
                out['by_head']['%s | %s' % (KINDS[k], self.head_names[h])] = _slider_stats(s, m, self.records)
        return out


# Candidate widths k of the experimental centre bound (laws.CENTRE_BOUND), in predicted sigmas.
CENTRE_BOUND_GRID = (0., .5, 1., 1.5, 2., 3., 4., 6., 8., 12.)
QUANTILES = (.01, .05, .10, .25, .50, .75, .90, .95, .99)
QUANTILE_NAMES = ('p01', 'p05', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99')


def _q(values, qs):
    values = values[np.isfinite(values)]
    if not len(values):
        return [None] * len(qs)
    return [float(v) for v in np.quantile(values, qs)]


def _slider_stats(s, m, records):
    n = int(m.sum())
    if not n:
        return {'events': 0}
    frac = s['sigma_fraction'][m]
    p10, p50, p90 = _q(frac, (.1, .5, .9))
    z = np.abs(s['z'][m])
    z = z[np.isfinite(z)]
    zq = _q(z, (.5, .9, .99)) if len(z) else [None] * 3
    p_limit = s['p_limit'][m]
    # Probability that one temperature-1 sample of a whole edit puts at least
    # one of these sliders on a range limit (independent draws per decision).
    per_original = np.zeros(records)
    np.add.at(per_original, s['record'][m], np.log1p(-np.clip(p_limit, 0, 1 - 1e-16)))
    present = np.zeros(records, bool)
    present[s['record'][m]] = True
    row = {'events': n, 'sigma_fraction_p10_p50_p90': [p10, p50, p90],
           'share_at_floor': float(s['at_floor'][m].mean()),
           'p_limit_mean': float(p_limit.mean()),
           'p_low_tail_mean': float(s['p_low_tail'][m].mean()), 'p_high_tail_mean': float(s['p_high_tail'][m].mean()),
           'p_default_mean': float(s['p_default'][m].mean()),
           'human_at_limit_share': float(s['human_limit'][m].mean()),
           'human_at_default_share': float(s['human_default'][m].mean()),
           'human_atom_share': float(s['human_atom'][m].mean()),
           'p_limit_on_human_limit_events_mean': float(p_limit[s['human_limit'][m]].mean()) if s['human_limit'][m].any() else None,
           'p_limit_on_human_interior_events_mean': float(p_limit[~s['human_atom'][m]].mean()) if (~s['human_atom'][m]).any() else None,
           'interior_events': int(len(z)), 'abs_z_p50_p90_p99': zq,
           'abs_z_max': float(z.max()) if len(z) else None,
           'abs_z_share_over_3': float((z > 3).mean()) if len(z) else None,
           'abs_z_share_over_5': float((z > 5).mean()) if len(z) else None,
           'abs_z_share_over_10': float((z > 10).mean()) if len(z) else None,
           # Width in the slider's own units and as a fraction of its range (finer quantiles than
           # the p10/p50/p90 above), and the probability the prediction puts on any atom
           # (both censored tails plus every default atom).
           'sigma_fraction_quantiles': dict(zip(QUANTILE_NAMES, _q(frac, QUANTILES))),
           'sigma_units_quantiles': dict(zip(QUANTILE_NAMES, _q(s['sigma_units'][m], QUANTILES))),
           'range_units_p50': _q(s['range_units'][m], (.5,))[0],
           'p_atom_mean': float((s['p_low_tail'][m] + s['p_high_tail'][m] + s['p_default'][m]).mean()),
           'centre_outside_range_share': float((s['centre_excess_sigma'][m] > 0).mean()),
           'centre_excess_sigma_share_over': {'%g' % k: float((s['centre_excess_sigma'][m] > k).mean())
                                              for k in CENTRE_BOUND_GRID},
           'centre_excess_sigma_max': float(s['centre_excess_sigma'][m].max()),
           'samples_on_limit_per_original': float(p_limit.sum() / records),
           'originals_with_any_sample_on_limit_share': float((1 - np.exp(per_original[present])).mean())}
    if 'sigma_fraction_of_interval' in s:
        fi = s['sigma_fraction_of_interval'][m]
        if np.isfinite(fi).any():
            row['sigma_fraction_of_interval_p10_p50_p90'] = _q(fi, (.1, .5, .9))
    return row


def census(qwen, decoder, loader, taps, device, schema, *, keep_events=False, centre_bounds=CENTRE_BOUND_GRID):
    """Run the loss split and slider census over a census loader (RecordLoader(census=True)).

    centre_bounds: for each width k the held-out SFT loss is also evaluated with the experimental
    centre bound applied to this model's laws (``centre_bound`` in the result: the loss, its
    relative change, and the share of slider decisions whose centre the bound moves). The model
    and the census itself are evaluated without a bound."""
    import torch
    from . import laws
    from .backbone import backbone_taps
    from .decoder import decoder_outputs, stage_nll, to_device
    acc = Census([h.name for h in schema.heads], list(schema.operations))
    bounded = {k: [] for k in centre_bounds}
    if laws.CENTRE_BOUND is not None:
        raise RuntimeError('the census measures the unbounded law: laws.CENTRE_BOUND must be None')
    with torch.no_grad():
        for item in loader:
            batch = to_device(item['decoder'], device)
            hidden = backbone_taps(qwen, to_device(item['backbone'], device), taps)
            bank = decoder_outputs(decoder, batch, hidden)
            if not isinstance(bank, torch.Tensor):
                raise RuntimeError('census needs the banked head outputs (decoder.BANKED)')
            _, sft, _ = stage_nll(bank, batch)
            acc.add(bank, batch, sft)
            try:
                for k in centre_bounds:
                    laws.CENTRE_BOUND = float(k)
                    bounded[k].append(stage_nll(bank, batch)[1].double().cpu())
            finally:
                laws.CENTRE_BOUND = None
    result = acc.report()
    if centre_bounds and result.get('sft_mean') is not None:
        share = result['sliders']['all']['centre_excess_sigma_share_over'] if result.get('sliders') else {}
        base = result['sft_mean']
        result['centre_bound'] = {
            'what': 'held-out SFT loss with every censored-normal centre bounded at limit +- k sigma; '
                    'share = slider decisions whose centre lies beyond the bound',
            'unbounded_sft_mean': base,
            'by_k': {'%g' % k: {'sft_mean': float(torch.cat(bounded[k]).mean()),
                                'relative_change': float(torch.cat(bounded[k]).mean()) / base - 1.,
                                'share_of_slider_decisions_affected': share.get('%g' % k)}
                     for k in centre_bounds}}
    if keep_events:
        result['_accumulator'] = acc
    return result
