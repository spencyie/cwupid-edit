"""measured_sheet.py - the render-measured fact sheet (fs-meas-v1) and requests v1.

Proposal-stage build (LUNA_LABELING_DESIGN_20261110.md section 3.1 steps 2 to 6, SFT pairs,
our render only). Nothing here is adopted. Standard library only; needs fact_sheet.py beside it.

What it does. fact_sheet.py (fs-prog-v0) reads a pair's program and says what the settings
push. This file takes that sheet and one measurement record made on the box (measure.py:
before = our render of the empty program, after = our render of the original program) and
gives every program fact its measured value, whether the change is visible, the measured
direction, whether it agrees with the program, and a measured size tier. A fact whose result
the program could not tell (`needs_render`) gets its direction and tier from the measurement.
Creative looks, calibration and per-channel curves have no attribute of their own: they are
resolved by an ablation render (the program without them) that shows which cells they move.

Requests v1: a clause is worded only if its fact is visible and its direction is measured.
The role, register and every seeded choice are drawn exactly as in fs-prog-v0 (same hash
slots), so a pair keeps its drawn role and the two versions can be compared pair by pair.

Every bound in BOUNDS and every constant below is a PLACEHOLDER (LD fact-sheet design 2.3
where it gives a number; the rest are this file's first guesses). fs-prog-v0 is not changed.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fact_sheet as fs  # noqa: E402

SHEET_VERSION = 'fs-meas-v1'
BOUNDS_VERSION = 'bounds-meas-v1-placeholder'
LABEL_VERSION = 'lab-tmpl-v1'
# amounts rule -> (sheet version, label version, file tag). v1 is kept exactly as it was run on 11 November.
VERSIONS = {'own': (SHEET_VERSION, LABEL_VERSION, 'v1'), 'net': ('fs-meas-v2', 'lab-tmpl-v2', 'v2')}

# (slight, moderate, strong) lower bounds; below the first a change is "not visible". PLACEHOLDER.
BOUNDS = {
    'dL': (1.5, 4.0, 8.0),           # LD 2.3: L* shift of a region or zone mean
    'cast': (1.5, 4.0, 8.0),         # LD 2.3: a* / b* shift
    'chroma': (0.08, 0.20, 0.40),    # LD 2.3: relative change of chroma
    'hue': (5.0, 12.0, 25.0),        # LD 2.3: hue shift in degrees
    'contrast': (0.05, 0.12, 0.25),  # LD 2.3: relative change of the p95 - p5 L* range
    'local': (0.05, 0.12, 0.25),     # LD 2.3: relative change of local contrast (fine or medium band)
    'vignette': (2.0, 5.0, 10.0),    # LD 2.3: edge minus centre L* shift
    'hf': (0.10, 0.25, 0.50),        # this file's guess: relative change of detail above sigma 1 px
}
MONO_AFTER_MAX = 2.0      # LD 2.2: monochrome when the after mean C* is below 2
MONO_BEFORE_MIN = 4.0     # this file: a conversion needs a before image that had colour
BAND_MIN_SHARE = 0.03     # LD 2.2: a hue band is measured only at 3% of the frame or more
REGION_MIN_AREA = 0.01    # LD 2.4: regions under 1% of the frame are dropped
REGION_MAX_AREA = 0.99    # this file: a region with no outside has no inside-minus-outside
CHROMA_MIN_SHARE = 0.03   # this file: chroma is read only where 3% of the cell is chromatic
DELTA_E_BOUND = 1.0       # this file: mean colour difference below which "nothing changed"
COLOUR_AGREE_COS = 0.5    # this file: a named tint agrees if the measured cast is within 60 degrees
MAX_ISOLATIONS = 48       # this file: isolated renders per pair; facts beyond it fall back to the net change
MAX_DETAIL_CELLS = 3      # this file: more zone or band cells than this from one source is "too complex to word"
EXPOSURE_MISSING = 0.5    # LD 2.6 example: |Exposure| of half a stop with no measurable effect

# attribute -> (measurement key, bound kind, sign: +1 means the key rises when the fact is "+").
MEASURE = {
    'lightness': ('dL', 'dL', 1), 'band_luminance': ('dL', 'dL', 1),
    'contrast': ('contrast_rel', 'contrast', 1), 'dehaze': ('contrast_rel', 'contrast', 1),
    'warmth': ('db', 'cast', 1), 'tint': ('da', 'cast', 1),
    'chroma': ('chroma_rel', 'chroma', 1), 'band_saturation': ('chroma_rel', 'chroma', 1),
    'band_hue': ('dh', 'hue', 1), 'hue_rotation': ('dh', 'hue', 1),
    'black_point': ('black_dL', 'dL', 1), 'white_point': ('white_dL', 'dL', 1),
    'clarity': ('medium_rel', 'local', 1), 'texture': ('fine_rel', 'local', 1),
    'sharpness': ('hf_edge_rel', 'hf', 1), 'grain': ('hf_flat_rel', 'hf', 1),
    'noise': ('hf_flat_rel', 'hf', -1), 'colour_noise': ('chf_flat_rel', 'hf', -1),
    'vignette': ('vignette', 'vignette', 1),
    'tint_colour': ('cast_vec', 'cast', None), 'monochrome': ('chroma_after_mean', None, None),
}
# Haze has no measure of its own in LD 2.2; overall contrast stands in for it. A proxy never
# flips the wording: if it disagrees with the program the fact is not worded.
PROXY = {'dehaze'}
# No attribute of their own: resolved by an ablation render, or not at all.
ATTRIBUTELESS = ('look', 'calibration', 'channel_curves', 'unknown')
ABLATION_KINDS = ('look', 'calibration', 'channel_curves')
SUPPRESSED_UNDER_MONO = {'chroma', 'warmth', 'tint', 'band_saturation', 'band_hue', 'tint_colour'}
# Whole-image cells looked at for every pair, with or without a program fact (LD 2.2 first rows).
STANDARD_WHOLE = ('lightness', 'contrast', 'warmth', 'tint', 'chroma')
# Whole-image cells an ablation is scanned for.
ABLATION_WHOLE = ('lightness', 'contrast', 'warmth', 'tint', 'chroma', 'black_point', 'white_point', 'clarity',
                  'texture', 'sharpness', 'vignette')
ABLATION_ZONES = ('shadows', 'midtones', 'highlights')      # LD 2.2's three zones
ABLATION_REGION = ('lightness', 'contrast', 'warmth', 'tint', 'chroma')
# Ops that cannot explain a change of overall tone or colour (for the unexplained_change flag).
NOT_EXPLAINING = {'mask', 'sharpen', 'nr_luminance', 'nr_colour', 'grain', 'texture'}
# Which worded attributes account for an otherwise unclaimed whole-image change (None: any worded fact).
_TONE = {'lightness', 'black_point', 'white_point', 'band_luminance', 'vignette', 'monochrome'}
_CAST = {'warmth', 'tint', 'tint_colour', 'band_hue', 'monochrome'}
CLAIMS = {'lightness': _TONE, 'contrast': _TONE | {'contrast', 'dehaze', 'clarity'}, 'warmth': _CAST, 'tint': _CAST,
          'chroma': None}
# CIELAB hue angle (degrees) each colour word lands on in our renderer, and the limits (midpoints) used to
# name a measured cast. Calibrated on the 20,000 training rows only: the circular mean of the isolated,
# visible tint of every program fact carrying that word (n = 288 to 2,527 per word). PLACEHOLDER.
LAB_ANGLE = {'red': 10.8, 'orange': 49.5, 'yellow': 90.2, 'green': 152.5, 'teal': 199.4, 'blue': 250.5,
             'purple': 312.4, 'magenta': 343.2}
LAB_NAME_LIMITS = ((30.0, 'red'), (70.0, 'orange'), (121.0, 'yellow'), (176.0, 'green'), (225.0, 'teal'),
                   (281.0, 'blue'), (328.0, 'purple'), (357.0, 'magenta'), (360.0, 'red'))
VISIBLE_STATUSES = ('visible', 'masked', 'redundant', 'suppressed', 'unwordable', 'side_effect')


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def lab_colour(angle):
    angle = angle % 360.0
    for upper, name in LAB_NAME_LIMITS:
        if angle < upper:
            return name
    return 'red'


def _tier(kind, magnitude, bounds):
    low, mid, high = bounds[kind]
    if magnitude < low:
        return None
    return 'slight' if magnitude < mid else 'moderate' if magnitude < high else 'strong'


def _sign(value):
    return 1 if value > 0 else -1 if value < 0 else 0


def _scope_id(scope):
    return '%s:%s:%s' % fs._scope_key(scope)


def _cell_id(scope, attribute):
    return _scope_id(scope) + '|' + MEASURE[attribute][0]


def ablation_programs(calls):
    """{kind: calls without that kind's sources} for the kinds this program contains."""
    out = {}
    is_look = lambda c: (c['op'] == 'look' and not str(c['params'].get('name', '')).upper().startswith('B&W')
                         and c['params'].get('amount', 1.0) != 0)
    if any(is_look(c) for c in calls):
        out['look'] = [copy.deepcopy(c) for c in calls if not is_look(c)]
    if any(c['op'] == 'calibration' for c in calls):
        out['calibration'] = [copy.deepcopy(c) for c in calls if c['op'] != 'calibration']
    has_channels = lambda c: (c['op'] == 'curves' and isinstance(c['params'].get('curves'), dict)
                              and any(k in c['params']['curves'] for k in fs.CURVE_CHANNELS))
    if any(has_channels(c) for c in calls):
        kept = []
        for call in calls:
            call = copy.deepcopy(call)
            if has_channels(call):
                for name in fs.CURVE_CHANNELS:
                    call['params']['curves'].pop(name, None)
                if not call['params']['curves']:
                    del call['params']['curves']
                if set(call['params']) <= {'target'} | fs.QUALIFIERS.get('curves', set()):
                    continue
            kept.append(call)
        out['channel_curves'] = kept
    return out


def ablate_sources(calls, sources):
    """The calls without the given settings ({op, param, target}); None when nothing was removed.

    A master tone curve is removed whole; a creative look is removed as a call; a tint loses its
    hue with its saturation. A call left with nothing but its target and shaping parameters is dropped.
    """
    out = [copy.deepcopy(c) for c in calls]
    touched, dropped = set(), set()
    for source in sources:
        op, param, target = source['op'], source.get('param'), source.get('target')
        for index, call in enumerate(out):
            params = call['params']
            own = params.get('target') if isinstance(params.get('target'), str) else None
            if call['op'] != op or own != target or index in dropped:
                continue
            if op == 'curves' and isinstance(params.get('curves'), dict) and param in params['curves']:
                del params['curves'][param]
                if not params['curves']:
                    del params['curves']
                touched.add(index)
            elif op == 'look' and param == 'name':
                dropped.add(index)
            elif param in params:
                del params[param]
                for tint in fs.TINTS:
                    if tint[0] == op and tint[2] == param:
                        params.pop(tint[1], None)
                touched.add(index)
    if not touched and not dropped:
        return None
    kept = []
    for index, call in enumerate(out):
        if index in dropped:
            continue
        if index in touched and set(call['params']) <= {'target'} | fs.QUALIFIERS.get(call['op'], set()):
            continue
        kept.append(call)
    return kept


def isolation_plans(program, limit=None):
    """{fact id: {'calls', 'scope'}}: for each program fact, the program without that fact's settings.

    Rendering it and measuring it against the full render gives the fact's own effect, free of
    what the other settings do to the same pixels (LD fact-sheet design 2.1, "isolated-action
    rendering"). Monochrome is read off the after image and needs none.
    """
    limit = MAX_ISOLATIONS if limit is None else limit
    calls = fs._calls(program)
    plans = {}
    for fact in fs.build_fact_sheet(program)['facts']:
        if fact['attribute'] not in MEASURE or fact['attribute'] == 'monochrome' or len(plans) >= limit:
            continue
        sources = [dict(src) for src in fact['sources'] + fact.get('negligible_sources', [])]
        if fact['scope']['type'] == 'region':
            for src in sources:                             # a needs_render source carries no target of its own
                src.setdefault('target', fact['scope']['ref'])
        without = ablate_sources(calls, sources)
        if without is not None:
            plans[fact['id']] = {'calls': without, 'scope': fact['scope']}
    return plans


def region_zone_pairs(program):
    """(region, zone) intersections the program's facts need measured."""
    sheet = fs.build_fact_sheet(program)
    return sorted({(f['scope']['ref'], f['scope']['zone']) for f in sheet['facts']
                   if f['scope']['type'] == 'region' and f['scope'].get('zone')})


# --------------------------------------------------------------------------
# One fact against one measurement
# --------------------------------------------------------------------------
def _cells(measurement, scope):
    """(inside cell, comparison cell, gate reason or None)."""
    kind = scope['type']
    if kind == 'whole':
        return measurement.get('whole'), None, None
    if kind == 'zone':
        entry = (measurement.get('zones') or {}).get(scope['ref']) or {}
        return entry.get('in'), entry.get('rest'), None
    if kind == 'band':
        entry = (measurement.get('bands') or {}).get(scope['ref']) or {}
        if (entry.get('share') or 0.0) < BAND_MIN_SHARE:
            return None, None, 'band_below_3pct'
        return entry.get('in'), entry.get('rest'), None
    entry = (measurement.get('regions') or {}).get(scope['ref'])
    if not entry or 'in' not in entry:
        return None, None, 'region_not_rasterized'
    area = entry.get('area') or 0.0
    if area < REGION_MIN_AREA:
        return None, None, 'region_below_1pct'
    if area > REGION_MAX_AREA:
        return None, None, 'region_covers_frame'
    if scope.get('zone'):
        entry = (entry.get('zones') or {}).get(scope['zone']) or {}
    return entry.get('in'), entry.get('out'), None


def measure_fact(scope, attribute, measurement, *, program_monochrome=False, bounds=None, own_effect=False):
    """The measured block for one (scope, attribute) cell.

    own_effect: the measurement is of an isolated render (the fact's own effect), so a zone's
    tint is its own colour shift; in a net measurement it is the zone's shift minus the rest's.
    """
    bounds = BOUNDS if bounds is None else bounds
    key, kind, sign = MEASURE[attribute]
    block = {'key': key, 'kind': kind, 'measurable': False, 'visible': None, 'direction': 0, 'tier': None}
    if attribute in PROXY:
        block['proxy'] = True
    inside, other, gate = _cells(measurement, scope)
    if gate or not inside or inside.get('dL') is None:
        block['reason'] = gate or 'no_pixels'
        return block
    regional = scope['type'] == 'region'

    if attribute == 'monochrome':
        before, after = inside.get('chroma_before_mean'), inside.get('chroma_after_mean')
        block.update(measurable=True, value=after, before=before,
                     visible=bool(after < MONO_AFTER_MAX and before >= MONO_BEFORE_MIN))
        if block['visible']:
            block['direction'] = 1
        elif before < MONO_BEFORE_MIN:
            block['reason'] = 'already_monochrome'
        return block

    if attribute == 'tint_colour':
        if program_monochrome and not regional:
            vector, basis = (inside['a_after'], inside['b_after']), 'after_tone'
        elif own_effect and not regional:
            vector, basis = (inside['da'], inside['db']), 'shift'
        elif other is not None and other.get('da') is not None:
            vector, basis = (inside['da'] - other['da'], inside['db'] - other['db']), 'inside_minus_rest'
        elif scope['type'] == 'whole':
            vector, basis = (inside['da'], inside['db']), 'shift'
        else:
            block['reason'] = 'no_comparison_pixels'
            return block
        magnitude = math.hypot(*vector)
        angle = math.degrees(math.atan2(vector[1], vector[0])) % 360.0
        block.update(measurable=True, value=round(magnitude, 4), vector=[round(v, 4) for v in vector], basis=basis,
                     angle=round(angle, 1), colour=lab_colour(angle), visible=magnitude >= bounds[kind][0],
                     tier=_tier(kind, magnitude, bounds))
        block['direction'] = 1 if block['visible'] else 0
        return block

    raw = inside.get(key)
    if raw is None:
        block['reason'] = 'not_measurable_here'
        return block
    if key == 'chroma_rel' and (inside.get('chroma_share') or 0.0) < CHROMA_MIN_SHARE * (inside.get('share') or 0.0):
        block['reason'] = 'achromatic'
        return block
    value = sign * raw
    if regional:
        outside = None if other is None else other.get(key)
        if outside is None:
            block['reason'] = 'no_comparison_pixels'
            return block
        block.update(inside=round(sign * raw, 4), outside=round(sign * outside, 4))
        value = sign * (raw - outside)
    elif other is not None and other.get(key) is not None:
        block['rest'] = round(sign * other[key], 4)
    magnitude = abs(value)
    block.update(measurable=True, value=round(value, 4), visible=magnitude >= bounds[kind][0],
                 tier=_tier(kind, magnitude, bounds))
    block['direction'] = _sign(value) if block['visible'] else 0
    if 'rest' in block and block['visible']:
        block['distinct'] = (value - block['rest']) * block['direction'] >= bounds[kind][0]
    return block


def _colour_agrees(block, colour):
    if colour not in LAB_ANGLE or 'angle' not in block:
        return None
    return math.cos(math.radians(block['angle'] - LAB_ANGLE[colour])) >= COLOUR_AGREE_COS


def moved_cells(ablation, bounds=None):
    """Cells an ablated source moves visibly: [{'scope', 'attribute', 'direction', 'value', 'tier'}]."""
    out = []

    def consider(scope, attribute, need_distinct=False):
        block = measure_fact(scope, attribute, ablation, bounds=bounds)
        if not block['visible'] or (need_distinct and block.get('distinct') is False):
            return
        item = {'scope': scope, 'attribute': attribute, 'direction': block['direction'], 'value': block['value'],
                'tier': block['tier']}
        if 'colour' in block:
            item['colour'] = block['colour']
        out.append(item)

    whole = {'type': 'whole'}
    consider(whole, 'monochrome')
    for attribute in ABLATION_WHOLE:
        consider(whole, attribute)
    flat = measure_fact(whole, 'grain', ablation, bounds=bounds)
    if flat['visible']:
        attribute = 'grain' if flat['direction'] > 0 else 'noise'
        out.append({'scope': whole, 'attribute': attribute, 'direction': 1, 'value': abs(flat['value']), 'tier': flat['tier']})
    # Zone and band cells are a fallback: they are read only when the source moves no whole-image
    # cell of that family (a cast moves every band's hue; that is one change, not eight).
    tone_moved = any(i['attribute'] in ('lightness', 'contrast', 'black_point', 'white_point', 'monochrome') for i in out)
    colour_moved = any(i['attribute'] in ('warmth', 'tint', 'chroma', 'monochrome') for i in out)
    whole_count = len(out)
    for zone in ABLATION_ZONES:
        if not tone_moved:
            consider({'type': 'zone', 'ref': zone}, 'lightness', need_distinct=True)
        if not colour_moved:
            consider({'type': 'zone', 'ref': zone}, 'tint_colour')
    for band in sorted(ablation.get('bands') or {}):
        scope = {'type': 'band', 'ref': band}
        if not colour_moved:
            consider(scope, 'band_saturation', need_distinct=True)
            consider(scope, 'band_hue')
        if not tone_moved:
            consider(scope, 'band_luminance', need_distinct=True)
    if len(out) - whole_count > MAX_DETAIL_CELLS:
        del out[whole_count:]
        out.append({'scope': whole, 'attribute': 'unknown', 'direction': 0, 'value': None, 'tier': None,
                    'note': 'more than %d zone or band cells moved' % MAX_DETAIL_CELLS})
    for region in sorted(ablation.get('regions') or {}):
        for attribute in ABLATION_REGION:
            consider({'type': 'region', 'ref': region}, attribute)
    return out


# --------------------------------------------------------------------------
# The measured sheet
# --------------------------------------------------------------------------
def _phrase_exists(fact, direction):
    phrase = fs._phrase_key(fact)
    if phrase in ('band_hue', 'tint_whole', 'tint_zone', 'tint_region', 'monochrome'):
        direction = 1
    return (phrase, direction) in fs.PHRASES


def _weight(fact):
    if fact['attribute'] == 'monochrome':
        return fs.TIER_WEIGHT['strong']
    tier = fact.get('tier_worded', fact['tier_measured'])
    return 1 if (tier is None or fact['attribute'] in fs.MINOR_ATTRIBUTES) else fs.TIER_WEIGHT[tier]


def build_measured_sheet(program, record, *, bounds=None, amounts='own'):
    """Measured sheet (JSON-serialisable). record: one line of the box's measurement file, or None.

    amounts: where a worded fact's size comes from. 'own' (fs-meas-v1): the settings' isolated effect.
    'net' (fs-meas-v2): the net before-to-after change in that scope, which is what a viewer sees and
    what any check of the pair measures; the isolated effect then only decides whether the fact is stated.
    """
    if amounts not in VERSIONS:
        raise ValueError('amounts must be one of %s' % sorted(VERSIONS))
    bounds = BOUNDS if bounds is None else bounds
    base = fs.build_fact_sheet(program)
    calls = fs._calls(program)
    record = record or {}
    main = record.get('main') or {}
    ok = bool(record.get('ok')) and bool(main) and not main.get('size_mismatch')
    sheet = dict(base)
    sheet.update(fact_sheet_version=VERSIONS[amounts][0], amounts=amounts, program_fact_sheet_version=base['fact_sheet_version'],
                 bounds_version=BOUNDS_VERSION, source='render', visibility_checked=ok,
                 render={'ok': ok, 'error': record.get('error'), 'space': record.get('space'), 'icc': record.get('icc'),
                         'measure_shape': main.get('shape'), 'identity': record.get('identity'),
                         'ablation_errors': {k: v['error'] for k, v in (record.get('ablations') or {}).items()
                                             if isinstance(v, dict) and 'error' in v}})
    facts = [dict(f) for f in base['facts']]
    for fact in facts:
        fact.update(origin='program', program_status=fact.pop('status'), program_direction=fact['direction'],
                    program_tier=fact['tier'], program_reason=fact.pop('reason'), visible=None, direction_measured=0,
                    direction_agrees=None, tier_measured=None, wordable=False, status='unverified')
    integrity = []
    if main.get('size_mismatch'):
        integrity.append('size_mismatch')
    if not ok:
        sheet.update(facts=facts, monochrome_confirmed=None, blocked=True, integrity=integrity + ['render_failed'],
                     wordable=[], visible=[], unresolved=[f['id'] for f in facts], unclaimed=[], side_effects=[])
        return sheet

    program_mono = any(f['attribute'] == 'monochrome' and f['program_status'] == 'stated' for f in facts)
    ablations = record.get('ablations') or {}
    usable = {k: v for k, v in ablations.items() if isinstance(v, dict) and 'whole' in v and not v.get('size_mismatch')}
    moved = {kind: moved_cells(usable[kind], bounds) for kind in usable}

    isolated = record.get('isolated') or {}

    def apply(fact):
        """Measure one fact that has an attribute of its own: its isolated effect when the box rendered
        the program without it, else the net change of the pair."""
        block = measure_fact(fact['scope'], fact['attribute'], main, program_monochrome=program_mono, bounds=bounds)
        fact['basis'] = 'net'
        alone = isolated.get(fact.get('id'))
        if isinstance(alone, dict) and fact['attribute'] != 'monochrome':
            if 'error' in alone or alone.get('size_mismatch'):
                fact['isolation_error'] = alone.get('error', 'size mismatch')
            else:
                fact.update(basis='isolated', net=block)
                block = measure_fact(fact['scope'], fact['attribute'], alone, bounds=bounds, own_effect=True)
        fact['measured'] = block
        if not block['measurable']:
            fact['status'] = 'not_measurable'
            return
        fact.update(visible=bool(block['visible']), direction_measured=block['direction'], tier_measured=block['tier'])
        fact['status'] = 'visible' if block['visible'] else 'not_visible'
        if not block['visible']:
            return
        if fact['attribute'] == 'tint_colour':
            if fact.get('colour'):
                fact['direction_agrees'] = _colour_agrees(block, fact['colour'])
        elif fact['attribute'] == 'monochrome':
            fact['direction_agrees'] = True
        elif fact['program_direction']:
            fact['direction_agrees'] = block['direction'] == fact['program_direction']

    for fact in facts:
        if fact['attribute'] in MEASURE:
            apply(fact)

    cells = {}                                      # cell id -> facts that read it
    for fact in facts:
        if fact['attribute'] in MEASURE:
            cells.setdefault(_cell_id(fact['scope'], fact['attribute']), []).append(fact)

    # Facts that exist only because the measurement shows them: cells an ablated source moves.
    extra = {}
    for kind in sorted(moved):
        for item in moved[kind]:
            if item['attribute'] not in MEASURE:
                continue
            cell = _cell_id(item['scope'], item['attribute'])
            if cell in cells and any(f['origin'] == 'program' for f in cells[cell]):
                continue
            key = (_scope_id(item['scope']), item['attribute'])
            if key not in extra:
                fact = {'scope': item['scope'], 'attribute': item['attribute'], 'direction': 0, 'tier': None,
                        'sources': [], 'origin': 'measured_only', 'supported_by': [], 'ablation_direction': item['direction'],
                        'program_status': None, 'program_direction': 0, 'program_tier': None, 'program_reason': None,
                        'visible': None, 'direction_measured': 0, 'direction_agrees': None, 'tier_measured': None,
                        'wordable': False, 'status': 'unverified'}
                apply(fact)
                extra[key] = fact
                cells.setdefault(cell, []).append(fact)
            if kind not in extra[key]['supported_by']:
                extra[key]['supported_by'].append(kind)
    for index, fact in enumerate(extra.values()):
        fact['id'] = 'M%d' % (index + 1)
        if fact['status'] == 'visible' and fact['attribute'] not in ('tint_colour', 'monochrome') \
                and fact['direction_measured'] != fact['ablation_direction']:
            fact['status'] = 'side_effect'              # the net change runs against what the source pushes
    facts += list(extra.values())

    # Whole-image changes nobody claims: recorded as side effects, never worded.
    mono_confirmed = any(f['attribute'] == 'monochrome' and f['status'] == 'visible' for f in facts)
    side = []
    for attribute in STANDARD_WHOLE:
        cell = _cell_id({'type': 'whole'}, attribute)
        if cell in cells or (mono_confirmed and attribute in SUPPRESSED_UNDER_MONO):
            continue
        fact = {'scope': {'type': 'whole'}, 'attribute': attribute, 'direction': 0, 'tier': None, 'sources': [],
                'origin': 'side_effect', 'program_status': None, 'program_direction': 0, 'program_tier': None,
                'program_reason': None, 'visible': None, 'direction_measured': 0, 'direction_agrees': None,
                'tier_measured': None, 'wordable': False, 'status': 'unverified'}
        apply(fact)
        if fact['status'] == 'visible':
            fact.update(status='side_effect', id='S%d' % (len(side) + 1))
            side.append(fact)
    facts += side

    # The program converts to black and white but the after image still has colour (a toned
    # conversion, or one this renderer did not perform): nothing here can word it, so it stays open.
    for fact in facts:
        if fact['attribute'] == 'monochrome' and fact['origin'] == 'program' and fact['program_status'] == 'stated' \
                and fact['status'] == 'not_visible' and fact['measured'].get('reason') != 'already_monochrome':
            fact.update(status='unresolved', status_reason='monochrome_not_confirmed')
    whole = main.get('whole') or {}
    said_whole = {}                                 # measurement key -> direction a worded whole-image fact states
    for fact in sorted(facts, key=lambda f: f['scope']['type'] != 'whole'):
        if fact['status'] != 'visible':
            continue
        scope, attribute, block = fact['scope'], fact['attribute'], fact['measured']
        direction = block['direction']
        net = fact.get('net')
        if net is not None and attribute == 'tint_colour':
            shown = bool(net.get('visible')) and math.cos(math.radians(net['angle'] - block['angle'])) >= COLOUR_AGREE_COS
            inside = _cells(main, scope)[0] if scope['type'] == 'zone' else None
            if not shown and inside and inside.get('da') is not None:
                # The same tint in every zone shows as the zone's own shift, not as a difference between zones.
                size = math.hypot(inside['da'], inside['db'])
                angle = math.degrees(math.atan2(inside['db'], inside['da']))
                shown = size >= bounds['cast'][0] and math.cos(math.radians(angle - block['angle'])) >= COLOUR_AGREE_COS
                if shown:
                    fact.update(net_basis='zone_shift', net_shift_tier=_tier('cast', size, bounds))
        elif net is not None:
            shown = bool(net.get('visible')) and net['direction'] == direction
        if mono_confirmed and scope['type'] != 'region' and attribute in SUPPRESSED_UNDER_MONO:
            fact.update(status='suppressed', status_reason='monochrome')
        elif net is not None and not shown:
            # The settings do this on their own, but the pair as a whole does not show it.
            fact.update(status='masked', status_reason='net_change_opposite' if net.get('visible') else 'net_change_not_visible')
        elif net is None and scope['type'] in ('zone', 'band') and block.get('distinct') is False and \
                said_whole.get(block['key']) == MEASURE[attribute][2] * direction:
            fact.update(status='redundant', status_reason='same_as_whole_image')
        elif attribute in fs.POSITIVE_ONLY and direction < 0:
            fact.update(status='unwordable', status_reason='no_phrase_for_direction')
        elif block.get('proxy') and fact['direction_agrees'] is False:
            fact.update(status='unwordable', status_reason='proxy_disagrees_with_program')
        elif not _phrase_exists(fact, direction):
            fact.update(status='unwordable', status_reason='no_phrase')
        else:
            fact['wordable'] = True
            if attribute == 'tint_colour':
                fact['colour_worded'] = fact['colour'] if fact.get('colour') and fact['direction_agrees'] else block['colour']
            if attribute == 'band_hue':
                fact['toward_worded'] = fs.HUE_TOWARD[scope['ref'].capitalize()][0 if direction < 0 else 1]
            if scope['type'] == 'whole' and MEASURE[attribute][2] is not None:
                said_whole[block['key']] = MEASURE[attribute][2] * direction

    # Sources with no attribute of their own.
    for fact in facts:
        if fact['origin'] != 'program' or fact['attribute'] in MEASURE:
            continue
        kind = fact['attribute']
        if kind not in ABLATION_KINDS:
            fact.update(status='unresolved', status_reason='no_ablation_for_this_kind')
        elif kind not in usable:
            fact.update(status='unresolved', status_reason='ablation_failed' if kind in ablations else 'ablation_missing')
        else:
            items = moved[kind]
            residual = (usable[kind].get('whole') or {}).get('delta_e')
            fact['ablation'] = {'delta_e': residual, 'moved': [
                {'scope': i['scope'], 'attribute': i['attribute'], 'direction': i['direction'], 'tier': i['tier']} for i in items]}
            if not items:
                if residual is not None and residual < DELTA_E_BOUND:
                    fact.update(status='resolved_not_visible', visible=False)
                else:
                    fact.update(status='unresolved', status_reason='visible_but_no_cell_moved', visible=True)
            else:
                unworded = [f for i in items if i['attribute'] in MEASURE
                            for f in cells.get(_cell_id(i['scope'], i['attribute']), [])
                            if f['origin'] == 'measured_only' and f['status'] == 'unwordable']
                fact['visible'] = True
                if any(i['attribute'] not in MEASURE for i in items):
                    fact.update(status='unresolved', status_reason='too_many_zone_or_band_cells')
                elif unworded:
                    fact.update(status='unresolved', status_reason='effect_has_no_wording')
                else:
                    fact['status'] = 'resolved_visible'

    covered = {_cell_id(f['scope'], f['attribute']) for f in facts if f['wordable']}
    unresolved = [f['id'] for f in facts if f['status'] == 'unresolved'
                  or (f['status'] == 'unwordable' and _cell_id(f['scope'], f['attribute']) not in covered)]
    # A moderate or strong whole-image change that no worded fact of its family accounts for.
    worded = {f['attribute'] for f in facts if f['wordable']}
    unclaimed = [f['id'] for f in facts if f['origin'] == 'side_effect' and f['tier_measured'] in ('moderate', 'strong')
                 and not (worded & CLAIMS[f['attribute']] if CLAIMS[f['attribute']] else worded)]

    if not any(f['status'] in VISIBLE_STATUSES or f['status'] in ('resolved_visible', 'unresolved') and f.get('visible')
               for f in facts):
        integrity.append('no_visible_change')
    families = set(base['families'])
    if any(f['origin'] == 'side_effect' and f['tier_measured'] in ('moderate', 'strong') for f in facts) \
            and not (families - NOT_EXPLAINING):
        integrity.append('unexplained_change')
    exposure = sum(float(c['params']['Exposure2012']) for c in calls
                   if c['op'] == 'exposure' and c['params'].get('target') is None and fs._is_number(c['params'].get('Exposure2012')))
    lightness = measure_fact({'type': 'whole'}, 'lightness', main, bounds=bounds)
    own = [f for f in facts if f['attribute'] == 'lightness' and f['scope']['type'] == 'whole' and f['origin'] == 'program']
    seen = (own[0].get('visible') if own else lightness['visible'])
    if abs(exposure) >= EXPOSURE_MISSING and lightness['measurable'] and not seen:
        integrity.append('missing_effect')                 # LD 2.6's example: half a stop with no measurable effect
    if any(f['origin'] == 'program' and f['program_status'] == 'stated' and f['program_tier'] == 'strong'
           and f['status'] == 'not_visible' for f in facts):
        integrity.append('strong_setting_not_visible')     # this file's wider reading; the program tiers are placeholders

    for fact in facts:
        fact['tier_worded'] = fact['tier_measured']
        if amounts == 'net' and fact['wordable'] and fact.get('net') is not None:
            fact['tier_worded'] = fact.get('net_shift_tier') or fact['net'].get('tier') or fact['tier_measured']
        fact['weight_measured'] = _weight(fact)
    sheet.update(facts=facts, monochrome_confirmed=mono_confirmed, integrity=integrity,
                 wordable=[f['id'] for f in facts if f['wordable']],
                 visible=[f['id'] for f in facts if f.get('visible')],
                 unresolved=unresolved, unclaimed=unclaimed,
                 blocked=bool(unresolved) or bool(unclaimed) or not base['complete'],
                 side_effects=[f['id'] for f in facts if f['origin'] == 'side_effect'],
                 whole={k: whole.get(k) for k in ('dL', 'da', 'db', 'chroma_rel', 'contrast_rel', 'delta_e')},
                 outside_regions=main.get('outside_regions'))
    return sheet


# --------------------------------------------------------------------------
# Requests v1
# --------------------------------------------------------------------------
def _wording_fact(fact):
    """The fact as the fs-prog-v0 phrase code reads it, with measured direction, tier and words."""
    out = {'id': fact['id'], 'scope': fact['scope'], 'attribute': fact['attribute'],
           'direction': fact['direction_measured'], 'tier': fact['tier_worded'], 'weight': fact['weight_measured'],
           'sources': fact['sources']}
    if fact['attribute'] == 'monochrome':
        out.update(direction=1, tier=None)
    if 'colour_worded' in fact:
        out['colour'] = fact['colour_worded']
    if 'toward_worded' in fact:
        out['toward'] = fact['toward_worded']
    return out


def _numeric_plan(calls, sheet):
    """(named values, facts still to word, anything left unsaid) or None."""
    counts, values = Counter(), {}
    for call in calls:
        if call['params'].get('target') is not None:
            continue
        for param, value in call['params'].items():
            if (call['op'], param) in fs.NUMERIC_KEYS and fs._is_number(value) and value != 0:
                counts[(call['op'], param)] += 1
                values[(call['op'], param)] = float(value)
    if not values or any(n > 1 for n in counts.values()) or not sheet['complete']:
        return None
    is_named = lambda s: (s['op'], s.get('param')) in fs.NUMERIC_KEYS and 'target' not in s
    remainder, silent = [], False
    for fact in sheet['facts']:
        if fact['origin'] == 'side_effect':
            continue
        if not all(is_named(s) for s in fact.get('negligible_sources', ())):
            return None
        named = [s for s in fact['sources'] if is_named(s)]
        if named and len(named) == len(fact['sources']):
            if not fact.get('visible'):
                return None                              # a number would be named for a change nobody can see
            continue
        if named:
            return None
        if fact['wordable']:
            remainder.append(fact)
        elif fact['id'] in sheet['unresolved']:
            return None
        elif fact['origin'] == 'program':
            silent = True
    named_values = [(label, values[(op, param)], op == 'exposure') for op, param, label in fs.NUMERIC if (op, param) in values]
    return named_values, remainder, silent


def _open_ok(sheet, wordable):
    if not wordable or sheet['blocked'] or sheet['monochrome_confirmed']:
        return False
    for fact in wordable:
        if fact['attribute'] in ('tint_colour', 'grain', 'black_point'):
            return False
        if fact['attribute'] in ('warmth', 'tint') and fact['tier_worded'] == 'strong':
            return False
    return True


def build_label_v1(program, record, *, seed, mix=None, bounds=None, general_max=fs.GENERAL_MAX_FACTS, amounts='own'):
    """The whole record for one request from the measured sheet. Same draws as fs.build_label."""
    calls = fs._calls(program)
    key = fs.program_key(program)
    sheet = build_measured_sheet(program, record, bounds=bounds, amounts=amounts)
    regions = {r['name']: r for r in sheet['regions']}
    wordable = [f for f in sheet['facts'] if f['wordable']]
    facts = {f['id']: _wording_fact(f) for f in wordable}
    stated = sorted(facts.values(), key=fs._salience)
    blocked = sheet['blocked']
    role_drawn = fs._draw(fs.DEFAULT_MIX if mix is None else tuple(mix), seed, key, 'role')
    register = fs._draw(fs.REGISTER_SHARE, seed, key, 'register')

    plans, eligible = {}, []
    numeric = _numeric_plan(calls, sheet) if sheet['render']['ok'] else None
    if stated:
        count = min(len(stated), 1 + fs._hash(seed, key, 'general_count') % max(1, int(general_max)))
        plans['general'] = fs._requirements(stated[:count], 'general', seed, key)
        if not blocked:
            requirements = fs._requirements(stated, 'specific', seed, key)
            few = len(fs._group(requirements, facts)) <= fs.MAX_SPECIFIC_CLAUSES
            if few:
                plans['specific'] = requirements
            outside = (sheet.get('outside_regions') or {}).get('delta_e')
            others = [f for f in sheet['facts'] if f['scope']['type'] != 'region' and f.get('visible')
                      and f['origin'] != 'side_effect']       # the outside-of-regions check below covers side effects
            if few and all(f['scope']['type'] == 'region' for f in stated) and not others \
                    and outside is not None and outside < DELTA_E_BOUND:
                plans['selective'] = fs._requirements(stated, 'selective', seed, key)
        if _open_ok(sheet, wordable):
            plans['open'] = []
    if numeric is not None:
        remainder = fs._requirements(sorted((facts[f['id']] for f in numeric[1]), key=fs._salience), 'numeric', seed, key)
        if len(fs._group(remainder, facts)) <= fs.MAX_NUMERIC_REMAINDER:
            plans['numeric'] = remainder

    role = next((r for r in (role_drawn, 'specific', 'general', 'numeric') if r in plans), None)
    label = {'label_version': VERSIONS[amounts][1], 'template_version': fs.TEMPLATE_VERSION, 'mix_version': fs.MIX_VERSION,
             'fact_sheet_version': VERSIONS[amounts][0], 'bounds_version': BOUNDS_VERSION,
             'pair_id': sheet['pair_id'], 'key': key, 'seed': seed, 'language': 'en',
             'role_drawn': role_drawn, 'register': register, 'fidelity_applicable': False, 'pinning': None,
             'pinning_version': 'pin-v0-placeholder', 'reference_form': False, 'fallback': False,
             'eligible': sorted(plans), 'requirements': [], 'exact': [], 'fact_sheet': sheet}

    def mark(requirements):
        for requirement in requirements:
            requirement['basis'] = 'measured'
        return requirements

    if role is None:
        empty = not calls
        label.update(role='none' if empty else 'open', register='casual', fallback=not empty,
                     text_source='no_edit' if empty else 'generic_fallback',
                     text=fs._pick(fs.NO_EDIT_BANK if empty else fs.OPEN_BANK, seed, key, 'bank'))
        return label
    if role == 'open':
        label.update(role=role, register='casual', text_source='bank', text=fs._pick(fs.OPEN_BANK, seed, key, 'bank'))
        return label

    requirements = mark(plans[role])
    groups = fs._group(requirements, facts)
    if role == 'numeric':
        named, _, silent = numeric
        items = ['%s %s' % (name, fs._number(value, exposure)) for name, value, exposure in named]
        text = fs._join(items)
        if fs._unit(seed, key, 'numeric_form') < 0.5:
            text = 'Set ' + fs._join(['%s to %s' % (name, fs._number(value, exposure)) for name, value, exposure in named])
        if groups:
            clauses = fs._clauses(groups, facts, regions, 'photographer', seed, key, numeric=True)
            tail = fs._sentences(clauses)
            text += '. ' + fs._pick(fs.NUMERIC_BRIDGES, seed, key, 'bridge') + tail[0] + '.'
            text += ''.join(' ' + fs._capital(s) + '.' for s in tail[1:])
        elif silent:
            text += '.'                                  # other settings exist but none is visible: no "nothing else"
        else:
            text += fs._pick(fs.NUMERIC_CLOSERS, seed, key, 'closer') + '.'
        label.update(role=role, register='numeric', text_source='template', text=text, requirements=requirements,
                     exact=[{'parameter': name, 'value': value, 'mode': 'exact', 'authority': 'program',
                             'critical': True} for name, value, _ in named])
        return label

    clauses = fs._clauses(groups, facts, regions, register, seed, key)
    closer = None
    if role == 'selective':
        closer = fs._pick(fs.SELECTIVE_CLOSERS['terse' if register == 'terse' else 'full'], seed, key, 'closer')
    label.update(role=role, text_source='template', text=fs._compose(clauses, register, seed, key, closer),
                 requirements=requirements)
    if role == 'specific':
        weight = sum(r['weight'] for r in requirements)
        label.update(fidelity_applicable=True,
                     pinning=round(sum(r['weight'] * fs.TIGHTNESS[r['mode']] for r in requirements) / weight, 4))
    return label


def template_request_v1(program, record, *, seed, mix=None, general_max=fs.GENERAL_MAX_FACTS):
    return build_label_v1(program, record, seed=seed, mix=mix, general_max=general_max)['text']


def format_label(label):
    """A v1 label and its measured sheet as a few plain lines, for reading."""
    sheet = label['fact_sheet']
    used = {r['fact']: r for r in label['requirements']}
    lines = ['pair      %s' % (label['pair_id'] or label['key']),
             'request   %s' % label['text'],
             'role      %s (drawn %s; eligible %s), register %s, source %s' % (
                 label['role'], label['role_drawn'], ' '.join(label['eligible']) or '-', label['register'], label['text_source']),
             'render    %s%s' % ('ok' if sheet['render']['ok'] else 'FAILED %s' % sheet['render']['error'],
                                '' if not sheet['integrity'] else ', flags: ' + ' '.join(sheet['integrity']))]
    for item in label['exact']:
        lines.append('  exact   %s %s' % (item['parameter'], fs._number(item['value'], item['parameter'] == 'Exposure')))
    for fact in sheet['facts']:
        scope = fact['scope']
        where = scope['type'] + ''.join(':' + scope[k] for k in ('ref', 'zone') if k in scope)
        block = fact.get('measured') or {}
        value = '' if block.get('value') is None else '%s=%+.3g' % (block['key'], block['value'])
        program = '' if fact['origin'] != 'program' else 'program %s%s %s' % (
            {1: '+', -1: '-', 0: '?'}[fact['program_direction']], fact['program_tier'] or '', fact['program_status'])
        said = '  -> said' if fact['id'] in used else ''
        lines.append('  %-4s %-22s %-16s %-24s measured %s%-9s %-22s %s%s' % (
            fact['id'], where, fact['attribute'], value, {1: '+', -1: '-', 0: ' '}[fact['direction_measured']],
            fact['tier_measured'] or '', fact['status'], program or fact['origin'], said))
    return '\n'.join(lines)


# --------------------------------------------------------------------------
# Census
# --------------------------------------------------------------------------
def _control(source):
    name = '%s.%s' % (source['op'], source.get('param'))
    return ('local:' if 'target' in source else '') + name


def _outcome(fact):
    """One word for what the measurement did to a program fact."""
    status = fact['status']
    if status in ('not_visible', 'resolved_not_visible'):
        return 'not_visible'
    if status in ('not_measurable', 'unverified'):
        return status
    if status == 'unresolved':
        return 'unresolved'
    if status == 'resolved_visible':
        return 'visible'
    if fact['direction_agrees'] is False:
        return 'wrong_direction'
    return 'visible'


def eligible_v0(program, v0):
    """Roles fs-prog-v0 can give this pair (recomputed with a forced mix for each role)."""
    return [role for role in ('general', 'specific', 'selective', 'open', 'numeric')
            if role == v0['role'] or fs.build_label(program, seed=v0['seed'], mix=((role, 1.0),))['role'] == role]


def _circular(angles):
    """Count, circular mean and spread (degrees) of a list of angles."""
    x = sum(math.cos(math.radians(a)) for a in angles) / len(angles)
    y = sum(math.sin(math.radians(a)) for a in angles) / len(angles)
    mean = math.degrees(math.atan2(y, x)) % 360.0
    within = sum(1 for a in angles if math.cos(math.radians(a - mean)) >= math.cos(math.radians(30.0)))
    return {'n': len(angles), 'mean': round(mean, 1), 'resultant': round(math.hypot(x, y), 3),
            'share_within_30_degrees': round(within / len(angles), 3)}


class Census:
    """Running tables over (v0 label, v1 label) pairs."""

    def __init__(self):
        self.n = 0
        self.version = SHEET_VERSION
        self.stated_by_control = {}
        self.stated_by_attribute = {}
        self.needs_by_reason = {}
        self.needs_wordable = Counter()
        self.pairs = Counter()
        self.roles = {'v0': Counter(), 'v1': Counter()}
        self.eligible = {'v0': Counter(), 'v1': Counter()}
        self.integrity = Counter()
        self.render_errors = Counter()
        self.ablation = Counter()
        self.values = {}
        self.text = {'v0': [], 'v1': []}
        self.sources = {'v0': Counter(), 'v1': Counter()}
        self.unresolved_reasons = Counter()
        self.statuses = Counter()
        self.same_text = 0
        self.spaces = Counter()
        self.basis = Counter()
        self.masked = Counter()
        self.side = Counter()
        self.colours = {}
        self.isolation_errors = Counter()
        self.identity = []

    def add(self, v0, v1, eligible_v0=()):
        self.n += 1
        for name in eligible_v0:
            self.eligible['v0'][name] += 1
        sheet0, sheet = v0['fact_sheet'], v1['fact_sheet']
        self.version = sheet['fact_sheet_version']
        self.roles['v0'][v0['role']] += 1
        self.roles['v1'][v1['role']] += 1
        self.sources['v0'][v0['text_source']] += 1
        self.sources['v1'][v1['text_source']] += 1
        for name in v1['eligible']:
            self.eligible['v1'][name] += 1
        self.text['v0'].append(v0['text'])
        self.text['v1'].append(v1['text'])
        self.same_text += v0['text'] == v1['text']
        for flag in sheet['integrity']:
            self.integrity[flag] += 1
        render = sheet['render']
        self.spaces[str(render.get('space'))] += 1
        if not render['ok']:
            self.render_errors[(render.get('error') or 'no measurement record')[:120]] += 1
        for kind, error in (render.get('ablation_errors') or {}).items():
            self.ablation['failed:' + kind] += 1
        if render.get('identity'):
            self.identity.append(render['identity'].get('max_abs', 0.0))
        had_needs = bool(sheet0['needs_render'])
        self.pairs['needs_render_before'] += had_needs
        self.pairs['blocked_before'] += bool(sheet0['needs_render']) or not sheet0['complete']
        self.pairs['blocked_after'] += bool(sheet['blocked'])
        needs_ids = {f['id'] for f in sheet['facts'] if f['origin'] == 'program' and f['program_status'] == 'needs_render'}
        still = bool(needs_ids & set(sheet['unresolved']))
        self.pairs['needs_render_still_unresolved'] += still
        self.pairs['needs_render_all_resolved'] += had_needs and not still
        self.pairs['render_ok'] += render['ok']
        self.pairs['any_wordable_fact'] += bool(sheet['wordable'])
        self.pairs['monochrome_confirmed'] += bool(sheet['monochrome_confirmed'])
        self.pairs['blocked_by_unclaimed_change'] += bool(sheet.get('unclaimed'))
        self.pairs['blocked_by_unclaimed_change_only'] += bool(sheet.get('unclaimed')) and not sheet['unresolved']
        self.pairs['program_monochrome'] += bool(sheet0['monochrome'])
        for fact in sheet['facts']:
            self.statuses[(fact['origin'], fact['status'])] += 1
            if fact['status'] == 'masked':
                self.masked[fact['status_reason']] += 1
            if fact['origin'] == 'side_effect':
                self.side[(fact['attribute'], fact['tier_measured'])] += 1
            block_ = fact.get('measured') or {}
            if fact['attribute'] == 'tint_colour' and fact['origin'] == 'program' and fact.get('colour') \
                    and fact.get('basis') == 'isolated' and block_.get('visible'):
                self.colours.setdefault(fact['colour'], []).append(block_['angle'])
            if fact.get('isolation_error'):
                self.isolation_errors[fact['isolation_error'][:100]] += 1
            if fact['id'] in sheet['unresolved']:
                self.unresolved_reasons[(fact['attribute'], fact.get('status_reason') or fact['status'])] += 1
            if fact['origin'] != 'program':
                continue
            outcome = _outcome(fact)
            block = fact.get('measured') or {}
            self.basis[fact.get('basis', 'none')] += 1
            if fact['program_status'] == 'stated':
                for control in sorted({_control(s) for s in fact['sources']}):
                    self.stated_by_control.setdefault(control, Counter())[outcome] += 1
                    if fact['status'] == 'masked':
                        self.stated_by_control[control]['masked'] += 1
                    if fact['wordable']:
                        self.stated_by_control[control]['worded_ok'] += 1
                    if fact['program_tier'] == 'strong':
                        self.stated_by_control[control]['strong:' + outcome] += 1
                    if len(fact['sources']) == 1:
                        self.stated_by_control[control]['single:' + outcome] += 1
                row = self.stated_by_attribute.setdefault(fact['scope']['type'] + ':' + fact['attribute'], Counter())
                row[outcome] += 1
                row['masked'] += fact['status'] == 'masked'
                row['worded_ok'] += fact['wordable']
            elif fact['program_status'] == 'needs_render':
                self.needs_by_reason.setdefault(fact['program_reason'], Counter())[outcome] += 1
                self.needs_by_reason[fact['program_reason']]['masked'] += fact['status'] == 'masked'
                self.needs_by_reason[fact['program_reason']]['worded_ok'] += fact['wordable']
                self.needs_wordable[fact['program_reason']] += fact['wordable'] or fact['status'] == 'resolved_visible'
            if block.get('measurable') and block.get('value') is not None and block.get('kind'):
                self.values.setdefault(block['kind'] + ':' + ('region' if fact['scope']['type'] == 'region' else 'frame'),
                                       []).append(abs(block['value']))

    def result(self):
        n = max(self.n, 1)
        share = lambda c: {k: [v, round(v / n, 4)] for k, v in sorted(c.items(), key=lambda kv: -kv[1])}
        rows = lambda table: {k: dict(v) for k, v in sorted(table.items(), key=lambda kv: -sum(
            x for name, x in kv[1].items() if ':' not in name and name not in ('masked', 'worded_ok')))}

        def text_stats(texts):
            return {'words': fs._quantiles([len(t.split()) for t in texts]), 'distinct': len(set(texts)),
                    'distinct_share': round(len(set(texts)) / n, 4), 'empty': sum(1 for t in texts if not t.strip())}

        scale = {}
        for key, values in sorted(self.values.items()):
            kind = key.split(':')[0]
            values = sorted(values)
            floor = BOUNDS[kind][0]
            above = [v for v in values if v >= floor]
            at = lambda data, p: round(data[min(len(data) - 1, int(p * len(data)))], 4) if data else None
            scale[key] = {'n': len(values), 'placeholder_bounds': list(BOUNDS[kind]),
                          'share_at_or_above_floor': round(len(above) / len(values), 4),
                          'percentiles_all': {p: at(values, p / 100.0) for p in (10, 25, 50, 75, 90, 99)},
                          'draft_from_terciles_above_floor': [floor, at(above, 1 / 3.0), at(above, 2 / 3.0)]}
        identity = sorted(self.identity)
        return {
            'pairs': self.n, 'sheet_version': self.version, 'bounds_version': BOUNDS_VERSION, 'bounds': BOUNDS,
            'a_stated_facts_by_control': rows(self.stated_by_control),
            'a_stated_facts_by_scope_and_attribute': rows(self.stated_by_attribute),
            'b_needs_render_facts_by_reason': rows(self.needs_by_reason),
            'b_needs_render_facts_now_wordable_or_resolved_visible': dict(self.needs_wordable),
            'c_pairs': share(self.pairs),
            'd_roles_final': {k: share(v) for k, v in self.roles.items()},
            'd_roles_eligible': {k: share(v) for k, v in self.eligible.items()},
            'd_text_source': {k: share(v) for k, v in self.sources.items()},
            'd_text': {k: text_stats(v) for k, v in self.text.items()},
            'd_same_string_v0_v1': [self.same_text, round(self.same_text / n, 4)],
            'e_integrity_flags': share(self.integrity),
            'f_render_errors': dict(self.render_errors.most_common()),
            'f_ablation': dict(self.ablation),
            'f_space': dict(self.spaces),
            'f_fact_measurement_basis': dict(self.basis),
            'f_isolation_errors': dict(self.isolation_errors.most_common(20)),
            'f_empty_render_vs_source_max_abs': {'n': len(identity), 'median': identity[len(identity) // 2] if identity else None,
                                                 'max': identity[-1] if identity else None},
            'g_draft_scale': scale,
            'masked_reasons': dict(self.masked),
            'side_effects_by_attribute_and_tier': {'%s:%s' % k: v for k, v in sorted(self.side.items(), key=lambda kv: -kv[1])},
            'named_tint_measured_lab_angle': {name: _circular(angles) for name, angles in sorted(self.colours.items())},
            'fact_statuses': {'%s:%s' % k: v for k, v in sorted(self.statuses.items(), key=lambda kv: -kv[1])},
            'unresolved_reasons': {'%s:%s' % k: v for k, v in self.unresolved_reasons.most_common()},
        }


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def load_measurements(paths):
    records = {}
    for path in paths:
        with fs._open(path) as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    records[record['pair_id']] = record
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build', help='manifests + measurements -> sheets, requests v1, census')
    build.add_argument('manifest', nargs='+')
    build.add_argument('--measurements', nargs='+', required=True)
    build.add_argument('--out-dir', required=True)
    build.add_argument('--seed', default='0')
    build.add_argument('--limit', type=int)
    build.add_argument('--amounts', choices=sorted(VERSIONS), default='own',
                       help="'own': fs-meas-v1 (amount words from the isolated effect); 'net': fs-meas-v2 (from the net change)")
    build.add_argument('--no-v0-eligibility', action='store_true', help='skip the fs-prog-v0 role supply (slower part)')
    show = sub.add_parser('examples', help='print a few v1 requests with their measured sheets')
    show.add_argument('manifest')
    show.add_argument('--measurements', nargs='+', required=True)
    show.add_argument('-n', type=int, default=5)
    show.add_argument('--seed', default='0')
    show.add_argument('--pairs', help='comma-separated pair ids')
    args = parser.parse_args(argv)
    records = load_measurements(args.measurements)

    if args.command == 'examples':
        wanted = set(args.pairs.split(',')) if args.pairs else None
        shown = 0
        for row in fs.read_manifest(args.manifest):
            if wanted is not None and row['pair_id'] not in wanted:
                continue
            if row['pair_id'] not in records:
                continue
            print(format_label(build_label_v1(row, records[row['pair_id']], seed=args.seed)))
            print('-' * 78)
            shown += 1
            if shown >= args.n:
                break
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    tag = VERSIONS[args.amounts][2]
    census, combined = Census(), []
    for manifest in args.manifest:
        stem = os.path.basename(manifest).split('.')[0]
        part = Census()
        with fs._open(os.path.join(args.out_dir, 'requests_%s_%s_seed%s.jsonl.gz' % (tag, stem, args.seed)), 'wt') as requests, \
                fs._open(os.path.join(args.out_dir, 'sheets_%s_%s.jsonl.gz' % (tag, stem)), 'wt') as sheets:
            for row in fs.read_manifest(manifest, args.limit):
                v0 = fs.build_label(row, seed=args.seed)
                v1 = build_label_v1(row, records.get(row['pair_id']), seed=args.seed, amounts=args.amounts)
                before = () if args.no_v0_eligibility else eligible_v0(row, v0)
                for table in (census, part):
                    table.add(v0, v1, before)
                line = json.dumps({'pair_id': v1['pair_id'] or v1['key'], 'request': v1['text'], 'role': v1['role'],
                                   'register': v1['register'], 'text_source': v1['text_source']}, ensure_ascii=False)
                requests.write(line + '\n')
                combined.append(line)
                sheet = v1.pop('fact_sheet')
                sheets.write(json.dumps({'pair_id': sheet['pair_id'], 'sheet': sheet, 'label': v1}, ensure_ascii=False) + '\n')
        with open(os.path.join(args.out_dir, 'CENSUS_%s.json' % stem), 'w', encoding='utf-8') as handle:
            handle.write(json.dumps(part.result(), indent=1, ensure_ascii=False) + '\n')
    with fs._open(os.path.join(args.out_dir, 'requests_%s_%d_seed%s.jsonl.gz' % (tag, len(combined), args.seed)), 'wt') as handle:
        handle.write('\n'.join(combined) + '\n')
    result = census.result()
    result.update(manifests=args.manifest, seed=args.seed, measurement_records=len(records))
    with open(os.path.join(args.out_dir, 'CENSUS_all.json'), 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: result[k] for k in ('pairs', 'c_pairs', 'd_roles_final', 'e_integrity_flags', 'f_render_errors')},
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
