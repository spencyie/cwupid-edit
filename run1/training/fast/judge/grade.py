"""Graded compliance label (DESIGN.md section 3): one requirement's outcome, then a grade from 1 to 5.

Standard library only. The measurement comes from the labeling session's measure.py (a candidate's NET change
against the original, per place); visibility bounds and size tiers are measured_sheet.BOUNDS
('bounds-meas-v1-placeholder'). Every threshold in this file is a PLACEHOLDER fixed in DESIGN.md before any
real data was graded.

Two witnesses (DESIGN 3.2, amendment A1). The net measure of one attribute moves when unrelated settings
change: exposure alone raises the contrast and detail measures, and on a photo with a colour bias it shifts
the mean a*/b*. So a requirement's outcome is labelled only when the candidate's PROGRAM makes the measured
outcome possible; otherwise it is left unlabelled ('unresolved'). The program-side witness is
  - for a candidate built from the program a request's label came from: what was done to the controls behind
    the requirement (kept or strengthened: the fact's direction; weakened: that direction or nothing;
    reversed: the opposite; zeroed or removed: nothing);
  - otherwise the candidate's own program fact sheet: the outcomes its settings can produce (a setting on
    the same attribute, or on a related one such as a lifted tone zone for "brighter"), and "nothing" unless
    a setting of that very place and attribute pushes. A program with a creative look, calibration or
    per-channel curves cannot be read this way and gives no witness.
Black and white is read from the render alone, and an exact number from the program alone.

  item      {'rid', 'scope', 'attribute', 'direction' (+1/-1), 'mode' ('direction'|'word'|'exact'),
             'tier' (word mode), 'critical', 'weight', 'colour'?, 'exact'? {'op', 'param', 'value'},
             'sources' (controls of the fact), 'fact_direction', 'fact_colour' (the fact as its program has it)}
  outcome   {'outcome': met|under|over|absent|reversed|unresolved, 'reason', 'value', 'tier'}
"""
from __future__ import annotations

import math

from .vendor import fact_sheet as fs
from .vendor import measured_sheet as ms
from . import program as pg

GRADE_VERSION = 'grade-v0a-placeholder'
OUTCOMES = ('met', 'under', 'over', 'absent', 'reversed')
CREDIT = {'met': 1.0, 'under': 0.5, 'over': 0.5, 'absent': 0.0, 'reversed': 0.0}          # DESIGN 3.2
THREE_WAY = {'met': 'fulfilled', 'under': 'partial', 'over': 'partial', 'absent': 'not', 'reversed': 'not'}
TIER_TOLERANCE = 0.25            # DESIGN 3.2: met within a quarter of the tier's width outside it
EXACT_RELATIVE = 0.25            # DESIGN 3.2: an exact number is met within 25% of its value (or the tolerance below)
EXACT_TOLERANCE = {('exposure', 'Exposure2012'): 0.05}   # REWARD_DESIGN 4.2: exposure 0.05 EV; 100-point sliders 2
EXACT_TOLERANCE_DEFAULT = 2.0
GRADE_STEPS = (0.25, 0.5, 0.75)  # DESIGN 3.3: S below 0.25 is 1; then 2, 3, 4; S = 1 is 5
CAP_CRITICAL_REVERSED = 2        # DESIGN 3.3
CAP_CRITICAL_ABSENT = 3
CAP_OUTSIDE = ((4.0, 2), (1.0, 3))                 # selective: outside mean colour difference >= 4 -> 2; >= 1 -> 3
CAP_UNCLAIMED = {'strong': 3, 'moderate': 4}       # specific: an unaccounted whole-image change
MIN_RESOLVED_WEIGHT = 0.5        # DESIGN 3.3: no grade when resolved requirements carry less than half the weight
NO_EDIT_STEPS = ((1.0, 5), (3.0, 3))               # "leave it as it is": colour difference < 1 -> 5; < 3 -> 3; else 1
UNCLAIMED_ATTRIBUTES = ('lightness', 'warmth', 'tint', 'chroma')
OPPOSITE_COLOUR = {'red': 'teal', 'orange': 'blue', 'yellow': 'blue', 'green': 'magenta', 'teal': 'red',
                   'blue': 'yellow', 'purple': 'green', 'magenta': 'green'}


def scope_key(scope):
    return fs._scope_key(scope)


# Program facts that can legitimately produce a requested change (the view-based witness reads these).
# Tone zones are percentile ranges of the original's lightness; kin zones overlap.
ZONE_KIN = {'blacks': ('blacks', 'shadows'), 'shadows': ('shadows', 'blacks'), 'darks': ('darks', 'midtones'),
            'midtones': ('midtones', 'darks', 'lights'), 'lights': ('lights', 'midtones'),
            'highlights': ('highlights', 'whites'), 'whites': ('whites', 'highlights')}
WHOLE_SUPPORT = {'lightness': ('lightness',), 'chroma': ('chroma', 'band_saturation'),
                 'contrast': ('contrast', 'dehaze', 'clarity')}
# Sources with no attribute of their own (a creative look, calibration, per-channel curves): they can move
# anything, so a program that has one cannot be read from its settings.
ATTRIBUTELESS = ('look', 'calibration', 'channel_curves', 'unknown')


def program_view(calls):
    """What a program's own settings say: {'facts': {(place..., attribute): {'d': +1 / -1 / 0 (too small to
    count) / None (cannot tell), 'colour', 'scope', 'attribute'}}, 'opaque': [attribute-less sources]}."""
    facts, opaque = {}, []
    for fact in fs.build_fact_sheet(list(calls))['facts']:
        if fact['attribute'] in ATTRIBUTELESS or fact['attribute'] not in ms.MEASURE:
            opaque.append(fact['attribute'])
            continue
        key = scope_key(fact['scope']) + (fact['attribute'],)
        entry = {'scope': fact['scope'], 'attribute': fact['attribute'], 'colour': fact.get('colour')}
        if fact['status'] == 'stated':
            entry['d'] = fact['direction']
        elif fact['status'] == 'negligible':
            entry['d'] = 0
        else:
            entry['d'] = None
        facts[key] = entry
    return {'facts': facts, 'opaque': sorted(set(opaque))}


# A whole-image cast setting seen as a named colour, and a named tint seen as a cast (CIELAB b* is the
# warm-cool axis, a* the magenta-green one).
CAST_COLOUR = {('warmth', 1): 'yellow', ('warmth', -1): 'blue', ('tint', 1): 'magenta', ('tint', -1): 'green'}


def _cast_sign(colour, attribute):
    """+1 / -1 / 0: which way a named tint moves warmth (b*) or tint (a*)."""
    angle = math.radians(ms.LAB_ANGLE[colour])
    part = math.sin(angle) if attribute == 'warmth' else math.cos(angle)
    return 0 if abs(part) < ms.COLOUR_AGREE_COS else (1 if part > 0 else -1)


def support_sides(item, entry):
    """(sides, direct): the net outcomes ('right' / 'reversed') one program fact can produce for this item,
    and whether the fact is the item's own place and attribute. An empty set: the fact has no bearing on it."""
    scope, attribute = item['scope'], item['attribute']
    other, kind, d = entry['scope'], entry['attribute'], entry['d']
    direct = kind == attribute and scope_key(other) == scope_key(scope)
    related = direct
    if not related and scope['type'] == 'whole':
        related = ((other['type'] == 'whole' and kind in WHOLE_SUPPORT.get(attribute, ()))
                   or (attribute == 'lightness' and kind == 'lightness' and other['type'] == 'zone')   # a lifted zone brightens the picture
                   or (attribute == 'chroma' and kind == 'band_saturation' and other['type'] == 'band'))
    if not related and scope['type'] == 'zone' and kind == attribute:
        related = ((other['type'] == 'whole' and attribute == 'lightness')              # a global brightening reaches every zone
                   or (other['type'] == 'zone' and other.get('ref') in ZONE_KIN.get(scope.get('ref'), ())))
    if related:
        if d is None:
            return {'right', 'reversed'}, direct             # opposing settings: either way is possible
        if d == 0:
            return set(), direct
        side = _relative(item, d, entry.get('colour'))
        return ({side} if side in ('right', 'reversed') else set()), direct
    # Casts and named tints overlap: a tint is a cast in some zone, a cast tints every zone.
    if attribute in ('warmth', 'tint') and kind == 'tint_colour' and d not in (0, None) and entry.get('colour') in ms.LAB_ANGLE:
        sign = _cast_sign(entry['colour'], attribute)
        return ({'right' if sign == item['direction'] else 'reversed'} if sign else set()), False
    if attribute == 'tint_colour' and kind in ('warmth', 'tint') and other['type'] == 'whole' and d not in (0, None):
        side = _relative(item, 1, CAST_COLOUR[(kind, d)])
        return ({side} if side in ('right', 'reversed') else set()), False
    return set(), False


def controls_of_item(item):
    out, scope = [], item['scope']
    for source in item.get('sources') or []:
        target = source.get('target')
        if target is None and scope['type'] == 'region':
            target = scope['ref']
        if source.get('param') is not None:
            out.append((source['op'], source['param'], target))
    return out


def _relative(item, direction, colour):
    """right / reversed / absent: a program push (direction, colour) seen from what the item asks for."""
    if direction == 0:
        return 'absent'
    if item['attribute'] == 'tint_colour':
        wanted = item.get('colour')
        if colour not in ms.LAB_ANGLE or wanted not in ms.LAB_ANGLE:
            return None
        cosine = math.cos(math.radians(ms.LAB_ANGLE[colour] - ms.LAB_ANGLE[wanted]))
        return 'right' if cosine >= ms.COLOUR_AGREE_COS else 'reversed' if cosine <= -ms.COLOUR_AGREE_COS else 'absent'
    return 'right' if direction == item['direction'] else 'reversed'


def _colour_side(angle, colour):
    cosine = math.cos(math.radians(angle - ms.LAB_ANGLE[colour]))
    return 'right' if cosine >= ms.COLOUR_AGREE_COS else 'reversed' if cosine <= -ms.COLOUR_AGREE_COS else 'absent'


def witness(item, *, view=None, base_calls=None, calls=None):
    """The set of net outcomes ({'right', 'reversed', 'absent'}) the candidate's program makes possible for
    this item, or None when the program cannot say.

    base_calls: the program the request's label was built from, when the candidate (calls) was derived from
    it; the witness is then what happened to the item's own controls. Otherwise view (program_view(calls)).
    """
    controls = controls_of_item(item)
    if base_calls is not None and calls is not None and controls and item.get('fact_direction') is not None:
        factors = [pg.control_factor(base_calls, calls, control) for control in controls]
        if any(f is None for f in factors):
            return None
        if all(f == 0 for f in factors):
            return {'absent'}
        if all(f > 0 for f in factors):
            side = _relative(item, item['fact_direction'], item.get('fact_colour'))
            if side is None:
                return None
            return {side} if all(f >= 0.999 for f in factors) else {side, 'absent'}
        if all(f < 0 for f in factors) and item['attribute'] != 'tint_colour':
            side = _relative(item, -item['fact_direction'], None)
            return {side} if all(f <= -0.999 for f in factors) else {side, 'absent'}
        return None
    if view is None or view['opaque']:
        return None
    possible, pushed = set(), False
    for entry in view['facts'].values():
        sides, direct = support_sides(item, entry)
        possible |= sides
        pushed = pushed or (direct and entry['d'] not in (0, None))
    if not pushed:
        possible.add('absent')            # nothing sets this place and attribute itself: no visible change is possible too
    return possible


def exact_values(calls):
    """{(op, param): summed value} of the whole-image numeric settings a numeric request may name."""
    out = {}
    for call in calls:
        if call['params'].get('target') is not None:
            continue
        for param, value in call['params'].items():
            if (call['op'], param) in fs.NUMERIC_KEYS and fs._is_number(value):
                out[(call['op'], param)] = out.get((call['op'], param), 0.0) + float(value)
    return out


def _amount(kind, magnitude, tier, bounds, tolerance_share=None):
    """met / under / over for an amount word: inside the tier or within a quarter of its width outside it."""
    low, mid, high = bounds[kind]
    lo, hi = {'slight': (low, mid), 'moderate': (mid, high), 'strong': (high, math.inf)}[tier]
    width = (hi - lo) if math.isfinite(hi) else (high - mid)      # 'strong' has no upper bound: moderate's width
    tolerance = (TIER_TOLERANCE if tolerance_share is None else tolerance_share) * width
    if magnitude < lo - tolerance:
        return 'under'
    if magnitude >= hi + tolerance:
        return 'over'
    return 'met'


def _exact(item, calls):
    if calls is None:
        return {'outcome': 'unresolved', 'reason': 'no_program'}
    spec = item['exact']
    key = (spec['op'], spec['param'])
    target, value = float(spec['value']), exact_values(calls).get(key, 0.0)
    tolerance = max(EXACT_TOLERANCE.get(key, EXACT_TOLERANCE_DEFAULT), EXACT_RELATIVE * abs(target))
    if abs(value - target) <= tolerance:
        result = 'met'
    elif abs(value) < 1e-9:
        result = 'absent'
    elif value * target < 0:
        result = 'reversed'
    else:
        result = 'under' if abs(value) < abs(target) else 'over'
    return {'outcome': result, 'reason': 'program', 'value': value}


def outcome(item, measurement, *, possible=None, calls=None, mono=False, bounds=None, guard=True, tier_tolerance=None):
    """One requirement against one candidate.

    measurement: the candidate's net measurement (measure.Session.measure). possible: witness(...) for this
    item and candidate. calls: the candidate's program (exact numbers). mono: the candidate is black and
    white (a whole-image tint is then read from the toned image). guard=False skips the second witness.
    """
    bounds = ms.BOUNDS if bounds is None else bounds
    if item['mode'] == 'exact':
        return _exact(item, calls)
    attribute, scope = item['attribute'], item['scope']
    if attribute not in ms.MEASURE:
        return {'outcome': 'unresolved', 'reason': 'no_measure_for_attribute'}
    if not measurement or measurement.get('size_mismatch'):
        return {'outcome': 'unresolved', 'reason': 'no_measurement'}
    block = ms.measure_fact(scope, attribute, measurement, program_monochrome=mono, bounds=bounds)
    out = {'value': block.get('value'), 'tier': block.get('tier')}
    if not block['measurable']:
        out.update(outcome='unresolved', reason=block.get('reason') or 'not_measurable')
        return out
    if attribute == 'monochrome':
        out.update(outcome='met' if block['visible'] else 'absent', reason='net')
        return out
    kind = block['kind']
    if attribute == 'tint_colour' and scope['type'] == 'zone' and item.get('colour') in ms.LAB_ANGLE and not mono:
        # A zone's tint shows as a difference from the other zones or, when every zone got it, as the zone's
        # own shift (the labeling code's 'zone_shift' reading). Either reading may show the asked colour.
        inside = ms._cells(measurement, scope)[0] or {}
        sides = [_colour_side(block['angle'], item['colour'])] if block['visible'] else []
        if inside.get('da') is not None and math.hypot(inside['da'], inside['db']) >= bounds[kind][0]:
            sides.append(_colour_side(math.degrees(math.atan2(inside['db'], inside['da'])), item['colour']))
        net = 'right' if 'right' in sides else 'reversed' if 'reversed' in sides else 'absent'
    elif not block['visible']:
        net = 'absent'
    elif attribute == 'tint_colour':
        colour = item.get('colour')
        if colour not in ms.LAB_ANGLE:
            out.update(outcome='unresolved', reason='unnamed_colour')
            return out
        net = _colour_side(block['angle'], colour)
    else:
        net = 'right' if block['direction'] == item['direction'] else 'reversed'
    if net == 'right':
        result = 'met'
        if item['mode'] == 'word' and item.get('tier') and kind in bounds:
            result = _amount(kind, abs(block['value']), item['tier'], bounds, tier_tolerance)
    else:
        result = net
    if guard:
        if possible is None:
            out.update(outcome='unresolved', reason='program_cannot_tell', net=result)
            return out
        if net not in possible:
            out.update(outcome='unresolved', reason='program_and_render_disagree', net=result)
            return out
    out.update(outcome=result, reason='net')
    return out


def unclaimed_changes(items, measurement, bounds=None):
    """[(attribute, tier)] of moderate or strong whole-image changes no stated requirement accounts for
    (the labeling session's CLAIMS families). Used for a specific request, which states everything."""
    bounds = ms.BOUNDS if bounds is None else bounds
    stated = {item['attribute'] for item in items if item['mode'] != 'exact'}
    exact = {fs.SIMPLE.get((i['exact']['op'], i['exact']['param']), (None,))[0] for i in items if i['mode'] == 'exact'}
    stated |= {a for a in exact if a}
    out = []
    for attribute in UNCLAIMED_ATTRIBUTES:
        family = ms.CLAIMS[attribute]
        if (family is None and stated) or (family is not None and stated & family):
            continue
        block = ms.measure_fact({'type': 'whole'}, attribute, measurement, bounds=bounds)
        if block['measurable'] and block['visible'] and block['tier'] in CAP_UNCLAIMED:
            out.append((attribute, block['tier']))
    return out


DEFAULT_RULE = {'credit': CREDIT, 'steps': GRADE_STEPS, 'top': 1.0, 'cap_reversed': CAP_CRITICAL_REVERSED,
                'cap_absent': CAP_CRITICAL_ABSENT, 'equal_weights': False, 'other_caps': True}
# Variants for the sensitivity table (how many graded examples change grade when a placeholder moves).
RULE_VARIANTS = {
    'equal_weights': {'equal_weights': True},
    'partial_credit_0.25': {'credit': dict(CREDIT, under=0.25, over=0.25)},
    'partial_credit_0.75': {'credit': dict(CREDIT, under=0.75, over=0.75)},
    'steps_stricter_0.35_0.60_0.85': {'steps': (0.35, 0.60, 0.85)},
    'steps_looser_0.15_0.40_0.65': {'steps': (0.15, 0.40, 0.65)},
    'grade5_from_S_0.9': {'top': 0.9},
    'no_caps': {'cap_reversed': 5, 'cap_absent': 5, 'other_caps': False},
    'caps_stricter_1_and_2': {'cap_reversed': 1, 'cap_absent': 2},
    'caps_looser_3_and_4': {'cap_reversed': 3, 'cap_absent': 4},
}
TOLERANCE_VARIANTS = {'tier_tolerance_0': 0.0, 'tier_tolerance_0.5': 0.5}


def _base(score, rule=DEFAULT_RULE):
    return 5 if score >= rule['top'] - 1e-9 else 1 + sum(score >= step for step in rule['steps'])


def grade(items, outcomes, *, role, measurement=None, rule=None):
    """The grade of one (candidate, request) from its requirement outcomes.

    Returns {'grade': 1..5 or None, 'lo', 'hi', 'S', 'caps': [...], 'resolved_share', 'reason'}.
    'grade' follows DESIGN 3.3 (None when a critical requirement is unresolved or under half the weight
    resolved). 'lo' and 'hi' bound it whatever the unresolved requirements turn out to be (amendment A2):
    lo counts each of them as reversed, hi as met. They are equal to the grade when everything resolved.
    rule: overrides of DEFAULT_RULE (the sensitivity analysis only).
    """
    rule = DEFAULT_RULE if rule is None else dict(DEFAULT_RULE, **rule)
    credit = rule['credit']
    out = {'grade': None, 'lo': None, 'hi': None, 'S': None, 'caps': [], 'resolved_share': None, 'reason': None,
           'version': GRADE_VERSION}
    if role == 'none':                                   # "leave it as it is"
        delta = ((measurement or {}).get('whole') or {}).get('delta_e')
        if delta is None:
            out['reason'] = 'no_measurement'
            return out
        out['grade'] = next((g for limit, g in NO_EDIT_STEPS if delta < limit), 1)
        out.update(S={5: 1.0, 3: 0.5, 1: 0.0}[out['grade']], lo=out['grade'], hi=out['grade'])
        return out
    if not items:
        out['reason'] = 'no_requirement'                 # open requests: no computed grade (DESIGN 3.3)
        return out
    w = (lambda item: 1.0) if rule['equal_weights'] else (lambda item: item['weight'])
    total = sum(w(item) for item in items)
    resolved = [(item, o) for item, o in zip(items, outcomes) if o['outcome'] in credit]
    weight = sum(w(item) for item, _ in resolved)
    earned = sum(w(item) * credit[o['outcome']] for item, o in resolved)
    out['resolved_share'] = round(weight / total, 4) if total else 0.0
    caps = []
    if any(item['critical'] and o['outcome'] == 'reversed' for item, o in resolved):
        caps.append(('critical_reversed', rule['cap_reversed']))
    if any(item['critical'] and o['outcome'] == 'absent' for item, o in resolved):
        caps.append(('critical_absent', rule['cap_absent']))
    if role == 'selective' and measurement is not None and rule['other_caps']:
        outside = (measurement.get('outside_regions') or {}).get('delta_e')
        if outside is not None:
            for limit, cap in CAP_OUTSIDE:
                if outside >= limit:
                    caps.append(('outside_changed', cap))
                    break
    if role == 'specific' and measurement is not None and rule['other_caps']:
        for attribute, tier in unclaimed_changes(items, measurement):
            caps.append(('unclaimed_' + attribute, CAP_UNCLAIMED[tier]))
    limit = min([5] + [cap for _, cap in caps])
    open_critical = any(item['critical'] and o['outcome'] not in credit for item, o in zip(items, outcomes))
    out['hi'] = min(_base((earned + total - weight) / total, rule), limit)
    out['lo'] = min(_base(earned / total, rule), limit, rule['cap_reversed'] if open_critical else 5)
    out['caps'] = [name for name, _ in caps]
    if open_critical:
        out['reason'] = 'critical_unresolved'
        return out
    if not resolved or weight < MIN_RESOLVED_WEIGHT * total:
        out['reason'] = 'too_little_resolved'
        return out
    score = earned / weight
    out.update(grade=min(_base(score, rule), limit), S=round(score, 4))
    return out


def evaluate(items, measurement, *, role, calls=None, base_calls=None, mono=False, guard=True, tier_tolerance=None):
    """Outcomes and grade of one candidate against one request's items.

    calls: the candidate's program. base_calls: the program the request's label was built from, when the
    candidate was derived from it (see witness)."""
    view = program_view(calls) if calls is not None else None
    outcomes = [outcome(item, measurement, possible=witness(item, view=view, base_calls=base_calls, calls=calls),
                        calls=calls, mono=mono, guard=guard, tier_tolerance=tier_tolerance) for item in items]
    result = grade(items, outcomes, role=role, measurement=measurement)
    result['outcomes'] = outcomes
    return result


CHANGE_KEYS = ('dL', 'da', 'db', 'chroma_rel', 'contrast_rel', 'delta_e')
CHANGE_ZONES = ('shadows', 'midtones', 'highlights')


def change_vector(measurement):
    """The auxiliary 'what changed' target (DESIGN section 6): whole-image numbers and three zone lightness
    shifts. None where a number is not measurable."""
    whole = (measurement or {}).get('whole') or {}
    out = [whole.get(key) for key in CHANGE_KEYS]
    zones = (measurement or {}).get('zones') or {}
    for name in CHANGE_ZONES:
        out.append(((zones.get(name) or {}).get('in') or {}).get('dL'))
    return out
