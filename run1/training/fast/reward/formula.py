"""The reward arithmetic of plan section 8.3. Pure Python, no image, no model.

    U = 0                              invalid or stopped
    U = 1 + c + u                      valid;  c = the weakest critical measured check (1 if there is none), 0 <= u < 1
    u = (1 - wJ) x v + wJ x J          v = weighted mean of similarity F, measured effect E, gated quality Q
    F = exp(-D)                        D = distance to the person's edit, in units of the SFT editor's typical distance
    Q paid = gate1 x gate2 x Q         gate1 = adherence, gate2 = similarity window; Q = Cwupid gain, 0.5 = unchanged

Roles: specific, general, open. Not built, by decision: the selective role
(mix.selective_share), the exact-number role (roles.numeric), the reference-set
bonus and any remix as a reference (reward.no_remix_reference). The editor's own
self-assessment is not an input (reward.self_assessment_out).

Every number comes from the settings file. The only literals below are 0 and 1.
Section numbers in comments refer to CURRENT_PLAN_LABELS_AND_REWARD.md; names
such as reward.bands are items of its register.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

from .labels import Change, checked_changes, critical_changes, names_nothing, pinning as label_pinning
from .parts import RewardParts
from .settings import COMPONENTS, METRICS, Settings

FULL = 'full'
SIMILARITY_ONLY = 'similarity_only'
MODES = (FULL, SIMILARITY_ONLY)

RULE_B_ID = 'min_visible_change'


@dataclass(frozen=True)
class CheckResult:
    """One measured check on one result (section 8.2, "did it do what was asked?")."""
    id: str
    attribute: str
    kind: str
    tier: Optional[str]
    critical: bool
    weight: float
    amount_stated: bool
    value: Optional[float]          # measured size in the asked direction; None = could not be measured
    low: float                      # the interval the value must fall in
    high: Optional[float]           # None = no upper cap
    satisfaction: float             # 1 inside the interval, falling to 0 across the ramp

    @property
    def passed(self) -> bool:
        return self.satisfaction >= 1

    def to_json(self) -> dict:
        return {'id': self.id, 'attribute': self.attribute, 'kind': self.kind, 'tier': self.tier,
                'critical': self.critical, 'weight': self.weight, 'amount_stated': self.amount_stated,
                'value': self.value, 'low': self.low, 'high': self.high, 'satisfaction': self.satisfaction,
                'passed': self.passed}


@dataclass(frozen=True)
class RewardResult:
    """U and every part that led to it.

    ``parts`` holds each derived number by name (None where it does not apply):
    D, D_untouched, closer_than_untouched, F, pinning, c, E, gate1_measured,
    gate1_judge, gate1, gate2_midpoint, gate2, rule_a_gate, rule_b_satisfaction,
    quality_gain, Q, quality_gate, Q_paid, judge_grade, J, J_monitor, w_judge,
    w_similarity, w_measured_effect, w_quality, share_similarity,
    share_measured_effect, share_quality, share_judge, v, u_raw, u.
    ``unresolved`` names every part that was needed and could not be measured.
    """
    utility: float
    band: int
    c: float
    u: float
    mode: str
    parts: Mapping[str, Optional[float]]
    checks: Sequence[CheckResult]
    unresolved: Sequence[str]
    settings_sha256: str
    plan_version: str

    def to_json(self) -> dict:
        return {'U': self.utility, 'band': self.band, 'c': self.c, 'u': self.u, 'mode': self.mode,
                'parts': dict(self.parts), 'checks': [check.to_json() for check in self.checks],
                'unresolved': list(self.unresolved), 'settings_sha256': self.settings_sha256,
                'plan_version': self.plan_version}


# --------------------------------------------------------------------------
# Small pieces
# --------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def _clip01(x: float) -> float:
    return min(max(x, 0), 1)


def _rise(x: float, zero_at: float, one_at: float) -> float:
    """0 at or below zero_at, 1 at or above one_at, linear between. Equal ends make it a step."""
    if one_at <= zero_at:
        return float(x > zero_at)
    return _clip01((x - zero_at) / (one_at - zero_at))


def trapezoid(value: float, low: float, high: Optional[float], margin_low: float, margin_high: float) -> float:
    """Satisfaction of one check: 1 inside [low, high], linear to 0 across each margin (reward.band_ramp)."""
    if value < low:
        gap, margin = low - value, margin_low
    elif high is not None and value > high:
        gap, margin = value - high, margin_high
    else:
        return 1.0
    if margin <= 0:
        return 0.0
    return max(0.0, 1 - gap / margin)


def check_interval(change: Change, settings: Settings, own: Optional[float] = None) -> tuple:
    """(low, high, margin_low, margin_high) for one asked change, in the change's own units.

    Asked for with no amount ("warmer"): from the visibility threshold to the
    plausible cap. Asked for with an amount: the size tier the label carries.
    A ramp spans a fraction of the edge it sits on (checks.ramp.*).

    own: the person's own measured change for this fact (the Lightroom final against
    the untouched photo, the way the request asks). Read only when no amount is stated,
    by checks.unstated_cap_rule: 'plan' keeps the plausible cap; 'none' drops the upper
    cap; 'own_factor' raises it to checks.unstated_cap_own_factor times ``own`` when that
    is larger. A missing ``own`` keeps the plausible cap.
    """
    scale = settings.scale(settings.kind_of(change.attribute))
    visible, t1, t2, cap = scale['visible'], scale['t1'], scale['t2'], scale['plausible']
    at_visible = settings.get('checks.ramp.visible_edge_fraction')
    at_tier = settings.get('checks.ramp.tier_edge_fraction')
    at_cap = settings.get('checks.ramp.plausible_edge_fraction')
    tier = change.tier if change.amount_stated else None
    low, low_fraction = (visible, at_visible) if tier in (None, 'slight') else \
        (t1, at_tier) if tier == 'moderate' else (t2, at_tier)
    high, high_fraction = (t1, at_tier) if tier == 'slight' else (t2, at_tier) if tier == 'moderate' else (cap, at_cap)
    if not change.amount_stated:
        rule = settings.unstated_cap_rule()
        if rule == 'none':
            high = None
        elif rule == 'own_factor' and high is not None and own is not None and math.isfinite(own):
            high = max(high, settings.get('checks.unstated_cap_own_factor') * own)
    return low, high, low_fraction * low, (high_fraction * high if high is not None else 0.0)


def run_check(change: Change, value: Optional[float], settings: Settings, *, critical: Optional[bool] = None,
              own: Optional[float] = None) -> CheckResult:
    tier = change.tier or settings.get('pinning.untiered_counts_as')
    low, high, margin_low, margin_high = check_interval(change, settings, own)
    if value is None:
        satisfaction = settings.get('checks.unresolved_satisfaction')    # reward.bands: unresolved counts as failed
    else:
        satisfaction = trapezoid(value, low, high, margin_low, margin_high)
    if critical is None:
        critical = tier in settings.get('checks.critical_tiers')
    return CheckResult(id=change.id, attribute=change.attribute, kind=settings.kind_of(change.attribute),
                       tier=change.tier, critical=critical,
                       weight=settings.get('checks.salience_weight')[tier], amount_stated=change.amount_stated,
                       value=value, low=low, high=high, satisfaction=float(satisfaction))


def distance(distances: Optional[Mapping[str, Optional[float]]], settings: Settings) -> Optional[float]:
    """D = sum of weight x distance / scale over CIEDE2000, FLIP and LPIPS (reward.metrics, reward.metric_mix).

    None when a metric that carries weight was not measured. A metric with
    weight 0 need not be present.
    """
    if distances is None:
        return None
    weights = settings.get('similarity.metric_weight')
    scales = settings.get('similarity.metric_scale')
    total = 0.0
    for metric in METRICS:
        if weights[metric] <= 0:
            continue
        value = distances.get(metric)
        if value is None:
            return None
        if value < 0:
            raise ValueError('a %s distance cannot be negative' % metric)
        total += weights[metric] * value / scales[metric]
    return total


def gate2_midpoint(role: str, pinning_value: float, settings: Settings) -> float:
    """The D at which the similarity gate is half open (section 8.5, gate 2).

    Tight for a tightly pinned request, wide for a loose one. Open requests pin
    nothing and so get the loose window (reward.open_rule); general requests get
    it too while ``gate2.general_uses_loose_window`` is on (reward.gate2_general).
    """
    loose = settings.get('gate2.loose_midpoint')
    strict = settings.get('gate2.strict_midpoint')
    if role == 'open' or (role == 'general' and settings.get('gate2.general_uses_loose_window')):
        return loose
    return loose - pinning_value * (loose - strict)


def similarity_gate(d: Optional[float], midpoint: float, settings: Settings) -> float:
    """Gate 2, in (0, 1). A distance that could not be measured closes it."""
    if d is None:
        return 0.0
    return _sigmoid((midpoint - d) / settings.get('gate2.smoothness'))


def quality_gain(result: Optional[Mapping[str, Optional[float]]], untouched: Optional[Mapping[str, Optional[float]]],
                 settings: Settings) -> Optional[float]:
    """Cwupid's quality gain of the result over the untouched photo (reward.quality_score).

    The weighted mean, over the quality parts, of result minus untouched. None
    when a part that carries weight is missing on either image.
    """
    if result is None or untouched is None:
        return None
    weights = settings.get('quality.part_weight')
    total = gain = 0.0
    for part, weight in weights.items():
        if weight <= 0:
            continue
        a, b = result.get(part), untouched.get(part)
        if a is None or b is None:
            return None
        gain += weight * (a - b)
        total += weight
    return gain / total


def quality_value(gain: float, settings: Settings) -> float:
    """Q in [0, 1]: ``quality.unchanged_value`` at no gain, 1 at ``quality.full_gain`` or more (reward.quality_scale)."""
    unchanged = settings.get('quality.unchanged_value')
    return _clip01(unchanged + (1 - unchanged) * gain / settings.get('quality.full_gain'))


def _check_grade(grade: float, settings: Settings) -> None:
    levels = settings.get('judge.level_range')
    if not levels['lowest'] <= grade <= levels['highest']:
        raise ValueError('judge grade %r is outside the judge\'s levels %s to %s; the judge adapter must '
                         'return a level' % (grade, levels['lowest'], levels['highest']))


def judge_score(grade: float, settings: Settings) -> float:
    """J: 0 at ``judge.score_zero_at_level`` or below, 1 at ``judge.score_one_at_level`` or above (reward.judge_score)."""
    _check_grade(grade, settings)
    return _rise(grade, settings.get('judge.score_zero_at_level'), settings.get('judge.score_one_at_level'))


def judge_quality_gate(grade: float, settings: Settings) -> float:
    """The judge's side of gate 1: closed at "not done", fully open one level up (reward.judge_blocks_quality)."""
    _check_grade(grade, settings)
    return _rise(grade, settings.get('judge.quality_closed_at_level'), settings.get('judge.quality_open_from_level'))


def weights_at(role: str, pinning_value: float, settings: Settings) -> Mapping[str, float]:
    """The role's weights inside v at one pinning value (reward.similarity_follows_pinning)."""
    out = {}
    for component in COMPONENTS:
        ends = settings.get('weights.%s.%s' % (role, component))
        out[component] = ends['at_pinning_0'] + pinning_value * (ends['at_pinning_1'] - ends['at_pinning_0'])
    return out


def judge_weight(role: str, settings: Settings) -> float:
    """wJ: the judge's share of u for this role, 0 where it has not qualified (reward.judge_rule)."""
    if not settings.get('judge.counts_for_role.' + role):
        return 0.0
    return min(settings.get('judge.weight.' + role), settings.get('judge.weight_cap'))


def visible_change(whole_change: Optional[Mapping[str, Optional[float]]], settings: Settings) -> Optional[float]:
    """Candidate rule (b) of proposal 4.8: how fully the result shows a visible whole-picture change.

    1 when one of the listed measures reaches its visibility threshold, with the
    same ramp below it as a measured check. None when nothing was measured.
    """
    if whole_change is None:
        return None
    fraction = settings.get('checks.ramp.visible_edge_fraction')
    best = None
    for kind in settings.get('nothing_named_rules.min_visible_change.kinds'):
        size = whole_change.get(kind)
        if size is None:
            continue
        visible = settings.scale(kind)['visible']
        best = max(best or 0.0, trapezoid(abs(size), visible, None, fraction * visible, 0.0))
    return best


# --------------------------------------------------------------------------
# The reward
# --------------------------------------------------------------------------

def _result(utility, band, c, u, mode, parts, checks, unresolved, settings) -> RewardResult:
    return RewardResult(utility=float(utility), band=band, c=float(c), u=float(u), mode=mode, parts=parts,
                        checks=tuple(checks), unresolved=tuple(unresolved), settings_sha256=settings.sha256,
                        plan_version=settings.plan_version)


def score_parts(parts: RewardParts, settings: Settings, mode: str = FULL) -> RewardResult:
    """U of one result from its raw parts. Never raises on a part that is merely missing.

    mode 'full' is section 8.3. mode 'similarity_only' is the first pilot rung
    (proposal section 4.11): U = base + ``similarity_only_mode.c_value`` + F for a
    valid result, with no check, judge or quality.
    """
    if mode not in MODES:
        raise ValueError('mode must be one of %s' % ', '.join(MODES))
    label = parts.label
    if not parts.valid:                                             # reward.bands: invalid or stopped = 0
        return _result(settings.get('bands.invalid_value'), 0, 0, 0, mode, {}, (), (), settings)

    base = settings.get('bands.valid_base')
    headroom = settings.get('bands.u_headroom')
    unresolved: list = []
    pin = label_pinning(label, settings)

    d = distance(parts.distances, settings)
    d_untouched = distance(parts.untouched_distances, settings)
    if d is None:
        unresolved.append('similarity')
    f = math.exp(-d) if d is not None else 0.0                     # 8.3: F = exp(-D); unresolved earns nothing
    closer = None if d is None or d_untouched is None else float(d < d_untouched)
    out = {'D': d, 'D_untouched': d_untouched, 'closer_than_untouched': closer, 'F': f, 'pinning': pin}

    if mode == SIMILARITY_ONLY:
        c = settings.get('similarity_only_mode.c_value')
        u = min(max(f, 0), 1 - headroom)
        out.update(c=c, u_raw=f, u=u)
        return _result(base + c + u, 1 + int(c >= 1), c, u, mode, out, (), unresolved, settings)

    role = label.role
    nothing_named = names_nothing(label, settings)

    # ---- measured checks: c and E (8.2 first question; 8.3) ----------------
    checks = []
    critical_ids = {c.id for c in critical_changes(label, settings)}
    for change in checked_changes(label, settings):
        value = parts.measurements.get(change.id)
        if value is None:
            unresolved.append('check:' + change.id)
        checks.append(run_check(change, value, settings, critical=change.id in critical_ids,
                                own=parts.own_measurements.get(change.id)))
    critical = [check.satisfaction for check in checks if check.critical]

    # Candidate rule (b), off by default: a request that names nothing needs a visible change.
    rule_b = None
    rule_b_on = nothing_named and settings.get('nothing_named_rules.min_visible_change.enabled')
    rule_b_critical = rule_b_on and settings.get('nothing_named_rules.min_visible_change.acts_as') == 'critical_check'
    if rule_b_on:
        rule_b = visible_change(parts.whole_change, settings)
        if rule_b is None:
            unresolved.append(RULE_B_ID)
            rule_b = settings.get('checks.unresolved_satisfaction')
        if rule_b_critical:
            critical.append(rule_b)

    if not critical:
        c = 1.0                                                     # 8.3: c = 1 if there is no critical check
    elif settings.get('bands.mode') == 'hard':
        c = float(all(s >= 1 for s in critical))                    # the 28 Oct step: all passed, or not
    else:
        c = min(critical)                                           # reward.band_ramp: the weakest critical check
    total_weight = math.fsum(check.weight for check in checks)
    e = math.fsum(check.weight * check.satisfaction for check in checks) / total_weight if checks else None

    # ---- the judge (8.6) -------------------------------------------------
    w_judge = judge_weight(role, settings)
    judge_counts = settings.get('judge.counts_for_role.' + role)
    grade = parts.judge_grade
    j = gate1_judge = None
    if judge_counts:
        if grade is None:
            unresolved.append('judge')
            j = 0.0                                                 # a grade that is missing earns nothing
        else:
            j = judge_score(grade, settings)
            gate1_judge = judge_quality_gate(grade, settings)       # its "not done" also closes the quality bonus

    # ---- the two quality gates (8.5) --------------------------------------
    # Gate 1, adherence: the weakest critical check; with none, the average of the named changes;
    # with nothing named, open.
    gate1_measured = c if critical else (e if e is not None else 1.0)
    gate1 = gate1_measured * (gate1_judge if gate1_judge is not None else 1)
    midpoint = gate2_midpoint(role, pin, settings)
    gate2 = similarity_gate(d, midpoint, settings)                  # gate 2, the similarity window
    quality_gate = gate1 * gate2

    # Candidate rule (a), off by default: the bonus only for a result closer to the comparison image
    # than the untouched photo is.
    rule_a = None
    if nothing_named and settings.get('nothing_named_rules.closer_than_untouched.enabled'):
        if closer is None:
            unresolved.append('closer_than_untouched')
        rule_a = closer or 0.0
        quality_gate *= rule_a
    if rule_b_on and not rule_b_critical:
        quality_gate *= rule_b

    # ---- quality Q (8.3; reward.quality_bounded) -----------------------------
    gain = q = q_paid = None
    if label.quality_applies:
        gain = quality_gain(parts.quality_result, parts.quality_untouched, settings)
        if gain is None:
            unresolved.append('quality')
            q_paid = 0.0
        else:
            q = quality_value(gain, settings)
            q_paid = quality_gate * q                               # 8.3: Q paid = gate1 x gate2 x Q

    # ---- v, u and U (8.3) ------------------------------------------------
    weights = weights_at(role, pin, settings)
    values = {'similarity': f, 'measured_effect': e, 'quality': q_paid}
    live = {name: weights[name] for name in COMPONENTS if weights[name] > 0 and values[name] is not None}
    live_total = math.fsum(live.values())
    v = math.fsum(live[name] * values[name] for name in live) / live_total if live else 0.0
    u_raw = (1 - w_judge) * v + w_judge * (j or 0)
    u = min(max(u_raw, 0), 1 - headroom)                            # 8.3: 0 <= u < 1
    utility = base + c + u

    out.update(c=c, E=e, gate1_measured=gate1_measured, gate1_judge=gate1_judge, gate1=gate1,
               gate2_midpoint=midpoint, gate2=gate2, rule_a_gate=rule_a, rule_b_satisfaction=rule_b,
               quality_gain=gain, Q=q, quality_gate=quality_gate, Q_paid=q_paid, judge_grade=grade, J=j,
               w_judge=w_judge, v=v, u_raw=u_raw, u=u)
    for name in COMPONENTS:
        out['w_' + name] = weights[name]
        out['share_' + name] = (1 - w_judge) * live[name] / live_total if name in live else 0.0
    out['share_judge'] = w_judge
    # reward.judge_rule: the judge runs on every result as a monitor, whether or not it counts for the role.
    out['J_monitor'] = judge_score(grade, settings) if grade is not None else None
    return _result(utility, 1 + int(c >= 1), c, u, mode, out, checks, unresolved, settings)
