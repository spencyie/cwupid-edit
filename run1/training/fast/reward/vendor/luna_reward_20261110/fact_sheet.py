#!/usr/bin/env python3
"""Program fact sheet, request contract and template wording for one training pair.

One file, standard library only. It reads an edit PROGRAM (the manifest row's
``original_program``: ``{"calls": [{"op": ..., "params": {...}}, ...]}``) and
nothing else: no photo, no render, no model.

    from fact_sheet import template_request, build_label, build_fact_sheet
    text = template_request(row["original_program"], seed=0)     # or the manifest row itself

    python3 fact_sheet.py requests MANIFEST.jsonl.gz [MORE ...] --out requests.jsonl.gz --summary S.json --seed 0
    python3 fact_sheet.py examples MANIFEST.jsonl.gz -n 5
    python3 fact_sheet.py calibrate MANIFEST.jsonl.gz

The same pair id and seed always give the same string (choices are SHA-256 draws, not
Python's hash). A different seed redraws the role, the register and the wording, so a
trainer can pass the pass number to get one text per presentation (LD 4.7) and keep one
fixed seed for held-out measurement.

Specification: LUNA_LABELING_DESIGN_20261110.md ("LD") sections 3.1, 4, 5 and
7.4, rollout phases 0-1. STATUS: a build for the owner-approved overnight work
of 11 November 2026. The labeling design itself is still a proposal, and every
number here marked PLACEHOLDER is unreviewed.

What this build is, and is not
------------------------------
LD's fact sheet is MEASURED on a render. This file has no render, so its sheet
is PROGRAM-DERIVED (``fact_sheet_version = fs-prog-v0``):

* A fact is "stated" when its direction and rough size follow from the
  program's own slider values (exposure up, shadows lifted, greens muted, a
  dark vignette, a darkened area near the top, ...).
* A fact is "needs_render" when the visible change cannot be told from the
  program: creative looks other than black-and-white ones, calibration,
  per-channel curves, opposing settings on one attribute, white balance on a
  monochrome image, a local hue rotation, any op or parameter this file does
  not know. Such facts are never worded.
* Nothing here checks that a stated change is VISIBLE in the photo ("mute the
  greens" on a photo with no green). That check needs the render and is LD's
  job; ``visibility_checked`` is false on every sheet.

So every clause of a template request is true of the program (the editor did
move that control that way). It is not yet a measured claim about pixels.

Sign conventions are Lightroom's, which is where the programs come from
(the manifest's provenance says values are copied from the original actions):
Temp + is warmer, Tint + is magenta, Dehaze + removes haze, vignette amount -
darkens the edges, HSL hue - moves a colour toward its lower neighbour on the
wheel. They were not re-verified against the executor in this build.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter

FACT_SHEET_VERSION = 'fs-prog-v0'
SCALES_VERSION = 'scales-prog-v0-placeholder'
TEMPLATE_VERSION = 'tmpl-v0'
MIX_VERSION = 'mix-sft-v0-placeholder'

__all__ = ['template_request', 'build_label', 'build_fact_sheet', 'format_label', 'load_requests',
           'DEFAULT_MIX', 'MODE_SHARE', 'REGISTER_SHARE', 'KNOWN_OPS']

# --------------------------------------------------------------------------
# Request-detail mix (LD 4.7 SFT column, 4.2, 4.6). PLACEHOLDER until the
# owner reviews it. A role that a pair cannot support is refilled from
# specific, then general (LD 4.7: "shortfalls refill from specific").
# --------------------------------------------------------------------------
DEFAULT_MIX = (('general', 0.35), ('specific', 0.35), ('selective', 0.10), ('open', 0.10), ('numeric', 0.10))
# Share of requirements stated with an amount word; the rest state direction only (LD 4.2).
MODE_SHARE = {'specific': 0.60, 'general': 0.25, 'selective': 0.50}
# LD 4.6 has terse 35 / casual 30 / photographer 25 / imperfect 10. Typos are
# not generated here, so the imperfect share is folded into casual. English only:
# LD's 10% Chinese needs its own clause table and is not built.
REGISTER_SHARE = (('terse', 0.35), ('casual', 0.40), ('photographer', 0.25))
GENERAL_MAX_FACTS = 3           # LD 4.1: a general request states the one to three dominant changes
MAX_SPECIFIC_CLAUSES = 12       # PLACEHOLDER: beyond this a pair's request is general, not specific
MAX_NUMERIC_REMAINDER = 6       # PLACEHOLDER: clauses allowed after the numbers in a numeric request
TIER_WEIGHT = {'slight': 1, 'moderate': 2, 'strong': 3}          # LD 5 salience scale (PLACEHOLDER)
TIGHTNESS = {'direction': 0.0, 'word': 2.0 / 3.0}                 # LD 5.1

# --------------------------------------------------------------------------
# Draft size scale. (floor, t1, t2) on |value| in program units: below floor
# the setting is treated as negligible and makes no fact; below t1 slight;
# below t2 moderate; otherwise strong. PLACEHOLDER: floor is the 10th
# percentile and t1/t2 the terciles of the values at or above it, over the
# 20,000 rows of train_subset.jsonl.gz (the held-out rows were not used).
# LD's real tiers are calibrated on rendered measurements, not slider units.
# Produced by `fact_sheet.py calibrate`; a key that is missing here makes its
# fact direction-only (no amount word).
# --------------------------------------------------------------------------
SCALES = {
    'blacks.Blacks2012': (8.0, 18.0, 34.0),    # n=15256
    'bw.GrayMixerAqua': (10.0, 16.0, 19.0),    # n=231
    'bw.GrayMixerBlue': (5.0, 9.0, 16.0),    # n=272
    'bw.GrayMixerGreen': (16.0, 25.0, 28.0),    # n=265
    'bw.GrayMixerMagenta': (3.0, 4.0, 10.0),    # n=242
    'bw.GrayMixerOrange': (5.0, 14.0, 20.0),    # n=268
    'bw.GrayMixerPurple': (6.0, 14.0, 19.0),    # n=245
    'bw.GrayMixerRed': (5.0, 10.0, 20.0),    # n=270
    'bw.GrayMixerYellow': (10.0, 20.0, 25.0),    # n=255
    'clarity.amount': (0.06, 0.18, 0.34),    # n=11079
    'contrast.Contrast2012': (6.0, 13.0, 33.0),    # n=16213
    'curve.black_crush': (4.0, 4.0, 7.0),    # n=612
    'curve.black_lift': (5.0, 15.0, 27.0),    # n=3137
    'curve.contrast': (0.0114, 0.0559, 0.1227),    # n=6287
    'curve.mid': (0.6854, 3.4651, 8.2634),    # n=6290
    'curve.white_clip': (3.0, 8.0, 13.0),    # n=267
    'curve.white_cut': (5.0, 12.0, 23.0),    # n=1965
    'curves.ParametricDarks': (3.0, 10.0, 21.0),    # n=1138
    'curves.ParametricHighlights': (5.0, 13.0, 28.0),    # n=836
    'curves.ParametricLights': (3.0, 11.0, 20.0),    # n=1078
    'curves.ParametricShadows': (5.0, 14.0, 28.0),    # n=939
    'dehaze.amount': (0.05, 0.16, 0.33),    # n=8957
    'exposure.Exposure2012': (0.08, 0.31, 0.67),    # n=15506
    'grade.ColorGradeGlobalLum': (6.0, 20.0, 41.0),    # n=361
    'grade.ColorGradeGlobalSat': (4.0, 10.0, 23.0),    # n=792
    'grade.ColorGradeHighlightLum': (6.0, 21.0, 43.0),    # n=1291
    'grade.ColorGradeMidtoneLum': (8.0, 21.0, 42.0),    # n=1267
    'grade.ColorGradeMidtoneSat': (4.0, 14.0, 28.0),    # n=2481
    'grade.ColorGradeShadowLum': (6.0, 19.0, 36.0),    # n=1556
    'grade.SplitToningHighlightSaturation': (4.0, 10.0, 21.0),    # n=4185
    'grade.SplitToningShadowSaturation': (5.0, 11.0, 22.0),    # n=4710
    'grain.GrainAmount': (5.0, 15.0, 30.0),    # n=2703
    'highlights.Highlights2012': (7.0, 29.0, 61.0),    # n=15679
    'hsl.HueAdjustmentAqua': (4.0, 20.0, 60.0),    # n=4274
    'hsl.HueAdjustmentBlue': (4.0, 14.0, 29.0),    # n=4966
    'hsl.HueAdjustmentGreen': (7.0, 24.0, 62.0),    # n=6024
    'hsl.HueAdjustmentMagenta': (3.0, 19.0, 39.0),    # n=2315
    'hsl.HueAdjustmentOrange': (3.0, 10.0, 20.0),    # n=5464
    'hsl.HueAdjustmentPurple': (3.0, 16.0, 45.0),    # n=2551
    'hsl.HueAdjustmentRed': (4.0, 11.0, 28.0),    # n=4863
    'hsl.HueAdjustmentYellow': (5.0, 25.0, 53.0),    # n=6460
    'hsl.LuminanceAdjustmentAqua': (5.0, 15.0, 39.0),    # n=3079
    'hsl.LuminanceAdjustmentBlue': (6.0, 15.0, 29.0),    # n=5112
    'hsl.LuminanceAdjustmentGreen': (5.0, 18.0, 40.0),    # n=5057
    'hsl.LuminanceAdjustmentMagenta': (3.0, 13.0, 30.0),    # n=1811
    'hsl.LuminanceAdjustmentOrange': (4.0, 11.0, 22.0),    # n=5986
    'hsl.LuminanceAdjustmentPurple': (3.0, 13.0, 32.0),    # n=2011
    'hsl.LuminanceAdjustmentRed': (4.0, 13.0, 27.0),    # n=4617
    'hsl.LuminanceAdjustmentYellow': (5.0, 15.0, 30.0),    # n=5076
    'hsl.SaturationAdjustmentAqua': (8.0, 33.0, 81.0),    # n=5169
    'hsl.SaturationAdjustmentBlue': (9.0, 25.0, 56.0),    # n=6452
    'hsl.SaturationAdjustmentGreen': (11.0, 34.0, 72.0),    # n=6645
    'hsl.SaturationAdjustmentMagenta': (8.0, 28.0, 84.0),    # n=3813
    'hsl.SaturationAdjustmentOrange': (5.0, 15.0, 28.0),    # n=7051
    'hsl.SaturationAdjustmentPurple': (8.0, 31.0, 86.0),    # n=4108
    'hsl.SaturationAdjustmentRed': (5.0, 16.0, 32.0),    # n=6016
    'hsl.SaturationAdjustmentYellow': (7.0, 24.0, 50.0),    # n=7207
    'local:blacks.Blacks2012': (3.0, 9.0, 20.737),    # n=655
    'local:clarity.amount': (0.08, 0.21, 0.43),    # n=646
    'local:contrast.Contrast2012': (6.0, 20.0, 42.0),    # n=1038
    'local:dehaze.amount': (0.041, 0.15, 0.3112),    # n=577
    'local:exposure.Exposure2012': (0.1727, 0.55, 1.0534),    # n=2167
    'local:highlights.Highlights2012': (8.0645, 22.5613, 45.0),    # n=1027
    'local:local_toning.LocalToningSaturation': (0.0875, 0.35, 0.7167),    # n=115
    'local:nr_luminance.LuminanceSmoothing': (7.3034, 28.0, 48.0),    # n=64
    'local:shadows.Shadows2012': (6.0, 19.0505, 40.0),    # n=946
    'local:sharpen.Sharpness': (10.2039, 27.8278, 55.1773),    # n=174
    'local:texture.Texture': (7.0, 23.0, 55.6497),    # n=490
    'local:vibsat.Saturation': (4.0, 15.0, 37.0),    # n=501
    'local:wb.IncrementalTemperature': (3.7, 13.0, 29.5699),    # n=730
    'local:wb.IncrementalTint': (3.0, 11.0, 33.0),    # n=347
    'local:whites.Whites2012': (5.0, 16.0, 35.0),    # n=737
    'nr_colour.ColorNoiseReduction': (11.0, 25.0, 32.0),    # n=3590
    'nr_luminance.LuminanceSmoothing': (8.0, 18.0, 33.0),    # n=3989
    'shadows.Shadows2012': (12.0, 28.0, 50.0),    # n=15459
    'sharpen.Sharpness': (13.0, 38.0, 64.0),    # n=7342
    'texture.Texture': (5.0, 16.0, 35.0),    # n=9464
    'vibsat.Saturation': (1.0, 4.0, 15.0),    # n=11376
    'vibsat.Vibrance': (7.0, 13.0, 23.0),    # n=13152
    'vignette.PostCropVignetteAmount': (6.0, 18.0, 33.0),    # n=7389
    'wb.IncrementalTemperature': (2.0, 7.0, 14.0),    # n=9262
    'wb.IncrementalTint': (1.0, 6.0, 15.0),    # n=7458
    'whites.Whites2012': (6.0, 17.0, 39.0),    # n=15223
}

# --------------------------------------------------------------------------
# Program vocabulary
# --------------------------------------------------------------------------
COLOURS = ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')
# HSL hue slider: (toward when negative, toward when positive), Lightroom's panel.
HUE_TOWARD = {'Red': ('magenta', 'orange'), 'Orange': ('red', 'yellow'), 'Yellow': ('orange', 'green'),
              'Green': ('yellow', 'aqua'), 'Aqua': ('green', 'blue'), 'Blue': ('aqua', 'purple'),
              'Purple': ('blue', 'magenta'), 'Magenta': ('purple', 'red')}
# (op, param) -> (attribute, tone zone or None). Positive value = positive direction.
SIMPLE = {
    ('exposure', 'Exposure2012'): ('lightness', None),
    ('contrast', 'Contrast2012'): ('contrast', None),
    ('highlights', 'Highlights2012'): ('lightness', 'highlights'),
    ('shadows', 'Shadows2012'): ('lightness', 'shadows'),
    ('whites', 'Whites2012'): ('lightness', 'whites'),
    ('blacks', 'Blacks2012'): ('lightness', 'blacks'),
    ('texture', 'Texture'): ('texture', None),
    ('clarity', 'amount'): ('clarity', None),
    ('dehaze', 'amount'): ('dehaze', None),
    ('vibsat', 'Vibrance'): ('chroma', None),
    ('vibsat', 'Saturation'): ('chroma', None),
    ('wb', 'IncrementalTemperature'): ('warmth', None),
    ('wb', 'IncrementalTint'): ('tint', None),
    ('curves', 'ParametricShadows'): ('lightness', 'shadows'),
    ('curves', 'ParametricDarks'): ('lightness', 'darks'),
    ('curves', 'ParametricLights'): ('lightness', 'lights'),
    ('curves', 'ParametricHighlights'): ('lightness', 'highlights'),
    ('sharpen', 'Sharpness'): ('sharpness', None),
    ('vignette', 'PostCropVignetteAmount'): ('vignette', None),
    ('grade', 'ColorGradeShadowLum'): ('lightness', 'shadows'),
    ('grade', 'ColorGradeHighlightLum'): ('lightness', 'highlights'),
    ('grade', 'ColorGradeMidtoneLum'): ('lightness', 'midtones'),
    ('grade', 'ColorGradeGlobalLum'): ('lightness', None),
    ('nr_luminance', 'LuminanceSmoothing'): ('noise', None),
    ('nr_colour', 'ColorNoiseReduction'): ('colour_noise', None),
    ('grain', 'GrainAmount'): ('grain', None),
}
# (op, hue param, saturation param, tone zone): a colour tint.
TINTS = (('grade', 'SplitToningShadowHue', 'SplitToningShadowSaturation', 'shadows'),
         ('grade', 'SplitToningHighlightHue', 'SplitToningHighlightSaturation', 'highlights'),
         ('grade', 'ColorGradeMidtoneHue', 'ColorGradeMidtoneSat', 'midtones'),
         ('grade', 'ColorGradeGlobalHue', 'ColorGradeGlobalSat', None),
         ('local_toning', 'LocalToningHue', 'LocalToningSaturation', None))
# Parameters that shape an effect another parameter already states. They make no fact, and one
# that appears without its main parameter (a vignette midpoint with no vignette amount) is
# treated as inert: it does not stop a numeric request from saying "nothing else".
QUALIFIERS = {
    'dehaze': {'color'},
    'curves': {'ParametricShadowSplit', 'ParametricMidtoneSplit', 'ParametricHighlightSplit'},
    'sharpen': {'SharpenEdgeMasking', 'SharpenDetail', 'SharpenRadius'},
    'vignette': {'PostCropVignetteMidpoint', 'PostCropVignetteFeather', 'PostCropVignetteRoundness',
                 'PostCropVignetteHighlightContrast'},
    'grade': {'ColorGradeBlending', 'SplitToningBalance'},
    'nr_luminance': {'LuminanceNoiseReductionContrast', 'LuminanceNoiseReductionDetail'},
    'nr_colour': {'ColorNoiseReductionSmoothness', 'ColorNoiseReductionDetail'},
    'grain': {'GrainSize', 'GrainFrequency'},
    'look': {'OverrideLookVignette'},
    'local_hue': {'CorrectionAmount'},
    'local_toning': {'CorrectionAmount'},
}
CURVE_CHANNELS = ('ToneCurvePV2012Red', 'ToneCurvePV2012Green', 'ToneCurvePV2012Blue')
KNOWN_OPS = ('exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'texture', 'clarity',
             'dehaze', 'vibsat', 'wb', 'hsl', 'curves', 'sharpen', 'vignette', 'grade', 'nr_luminance',
             'nr_colour', 'grain', 'look', 'mask', 'calibration', 'bw', 'local_hue', 'local_toning')
# The ten sliders a numeric request may name (LD 7.4), in panel order.
NUMERIC = (('wb', 'IncrementalTemperature', 'Temp'), ('wb', 'IncrementalTint', 'Tint'),
           ('exposure', 'Exposure2012', 'Exposure'), ('contrast', 'Contrast2012', 'Contrast'),
           ('highlights', 'Highlights2012', 'Highlights'), ('shadows', 'Shadows2012', 'Shadows'),
           ('whites', 'Whites2012', 'Whites'), ('blacks', 'Blacks2012', 'Blacks'),
           ('vibsat', 'Vibrance', 'Vibrance'), ('vibsat', 'Saturation', 'Saturation'))
NUMERIC_KEYS = {(op, param) for op, param, _ in NUMERIC}
# Attributes that are rarely the gist of an edit: weight 1 whatever their size (PLACEHOLDER).
MINOR_ATTRIBUTES = {'sharpness', 'noise', 'colour_noise'}
# Attributes that only make sense as "more" (a negative value is not worded).
POSITIVE_ONLY = {'noise', 'colour_noise', 'grain'}
# Order used to break ties in salience and to number facts (PLACEHOLDER).
ATTRIBUTE_ORDER = ('monochrome', 'lightness', 'contrast', 'warmth', 'chroma', 'tint_colour', 'black_point',
                   'dehaze', 'clarity', 'band_saturation', 'band_luminance', 'band_hue', 'vignette', 'tint',
                   'texture', 'grain', 'white_point', 'sharpness', 'noise', 'colour_noise',
                   'look', 'calibration', 'channel_curves', 'hue_rotation', 'unknown')
SCOPE_ORDER = ('whole', 'zone', 'band', 'region')
ZONE_ORDER = ('highlights', 'lights', 'midtones', 'darks', 'shadows', 'whites', 'blacks')

_HSL = re.compile(r'^(Hue|Saturation|Luminance)Adjustment(%s)$' % '|'.join(COLOURS))
_GRAY = re.compile(r'^GrayMixer(%s)$' % '|'.join(COLOURS))


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _calls(program):
    """Accept a manifest row, its ``original_program``, or a bare list of calls."""
    if isinstance(program, dict) and 'original_program' in program:
        program = program['original_program']
    calls = program.get('calls') if isinstance(program, dict) else program
    if not isinstance(calls, (list, tuple)):
        raise ValueError('program has no list of calls')
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get('op'), str) or not isinstance(call.get('params'), dict):
            raise ValueError('each call needs an "op" string and a "params" object')
    return list(calls)


def program_key(program):
    """Stable identity used for every seeded choice: the pair id when the program carries one."""
    if isinstance(program, dict) and 'original_program' in program:
        program = program['original_program']
    if isinstance(program, dict):
        for name in ('pair_id', 'program_sha256'):
            if isinstance(program.get(name), str) and program[name]:
                return program[name]
    blob = json.dumps(_calls(program), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


# --------------------------------------------------------------------------
# Regions: where a mask is, in words, from its geometry alone
# --------------------------------------------------------------------------
_GRID = {(1, 1): 'in the centre', (0, 1): 'on the left', (2, 1): 'on the right', (1, 0): 'near the top',
         (1, 2): 'near the bottom', (0, 0): 'in the upper left', (2, 0): 'in the upper right',
         (0, 2): 'in the lower left', (2, 2): 'in the lower right'}
_GENERIC_REGION = ('a selected area', 'in a selected area')


def _grid_phrase(x, y):
    x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
    column = 0 if x < 1 / 3 else (2 if x > 2 / 3 else 1)
    row = 0 if y < 1 / 3 else (2 if y > 2 / 3 else 1)
    return _GRID[(column, row)]


def _point(value):
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_number(v) for v in value):
        return float(value[0]), float(value[1])
    raise ValueError('not a point')


def describe_region(spec):
    """(kind, noun phrase, place phrase, coverage) for a mask spec; coordinates are x right, y down in [0, 1].

    coverage is 'part', 'all' or 'none' and is decided for linear gradients only (the frame is
    taken as square, PLACEHOLDER: the program does not carry the image's aspect ratio).
    """
    try:
        kind = spec.get('kind')
        invert = bool(spec.get('invert', False))
        if kind == 'linear':
            (zx, zy), (fx, fy) = _point(spec['zero']), _point(spec['full'])
            dx, dy = fx - zx, fy - zy
            norm = dx * dx + dy * dy
            if norm < 1e-12:
                return kind, _GENERIC_REGION[0], _GENERIC_REGION[1], 'part'
            samples = [min(max(((x - zx) * dx + (y - zy) * dy) / norm, 0.0), 1.0)
                       for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0)]
            if invert:
                samples, dx, dy = [1.0 - t for t in samples], -dx, -dy
            if min(samples) >= 0.95:
                return kind, 'the whole frame', 'across the whole frame', 'all'
            if max(samples) <= 0.05:
                return kind, _GENERIC_REGION[0], _GENERIC_REGION[1], 'none'
            vertical = 'upper' if dy < 0 else 'lower'
            horizontal = 'left' if dx < 0 else 'right'
            if abs(dy) >= 2 * abs(dx):
                noun = 'the %s part of the frame' % vertical
                return kind, noun, 'in ' + noun, 'part'
            if abs(dx) >= 2 * abs(dy):
                noun = 'the %s side of the frame' % horizontal
                return kind, noun, 'on ' + noun, 'part'
            noun = 'the %s %s of the frame' % (vertical, horizontal)
            return kind, noun, 'in ' + noun, 'part'
        if kind == 'radial':
            where = _grid_phrase(*_point(spec['center']))
            if invert:
                return kind, 'everything outside a round area ' + where, 'outside a round area ' + where, 'part'
            return kind, 'a round area ' + where, 'in a round area ' + where, 'part'
        if kind == 'brush':
            dabs = [d for d in spec['dabs'] if not d.get('erase', False)]
            points = [_point(d['point']) for d in dabs]
            weights = [max(float(d.get('radius', 0.05)), 1e-4) ** 2 * float(d.get('opacity', 1.0)) or 1e-8 for d in dabs]
            if not points:
                return kind, _GENERIC_REGION[0], _GENERIC_REGION[1], 'part'
            total = sum(weights)
            cx = sum(w * p[0] for w, p in zip(weights, points)) / total
            cy = sum(w * p[1] for w, p in zip(weights, points)) / total
            wide = max(p[0] for p in points) - min(p[0] for p in points) > 0.6
            tall = max(p[1] for p in points) - min(p[1] for p in points) > 0.6
            if invert:
                where = _grid_phrase(cx, cy)
                return kind, 'everything outside a brushed area ' + where, 'outside a brushed area ' + where, 'part'
            if wide and tall:
                return kind, 'brushed areas across the frame', 'in brushed areas across the frame', 'part'
            where = _grid_phrase(cx, cy)
            return kind, 'a brushed area ' + where, 'in a brushed area ' + where, 'part'
        if kind == 'polygon':
            points = [_point(p) for p in spec['points']]
            where = _grid_phrase(sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
            if invert:
                return kind, 'everything outside a selected area ' + where, 'outside a selected area ' + where, 'part'
            return kind, 'a selected area ' + where, 'in a selected area ' + where, 'part'
        if kind == 'combine':
            parts = [describe_region(c['spec']) for c in spec['components']]
            same = {p[1:3] for p in parts}
            if not invert and len(same) == 1 and all(c.get('mode') == 'add' for c in spec['components']):
                return kind, parts[0][1], parts[0][2], parts[0][3]
            return kind, _GENERIC_REGION[0], _GENERIC_REGION[1], 'part'
        return str(kind), _GENERIC_REGION[0], _GENERIC_REGION[1], 'part'
    except (KeyError, TypeError, ValueError, AttributeError, ZeroDivisionError):
        return 'unreadable', _GENERIC_REGION[0], _GENERIC_REGION[1], 'part'


# --------------------------------------------------------------------------
# Curves and hues
# --------------------------------------------------------------------------
def hue_name(degrees):
    """Colour word for a hue angle on the 0=red, 120=green, 240=blue wheel (boundaries PLACEHOLDER)."""
    d = float(degrees) % 360.0
    for upper, name in ((15, 'red'), (45, 'orange'), (75, 'yellow'), (160, 'green'), (205, 'teal'),
                        (255, 'blue'), (285, 'purple'), (345, 'magenta')):
        if d < upper:
            return name
    return 'red'


def _curve_points(points):
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        return None
    try:
        return sorted(_point(p) for p in points)
    except ValueError:
        return None


def _curve_at(points, x):
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def curve_is_identity(points):
    return all(abs(y - x) <= 1.0 for x, y in points)


def curve_features(points):
    """Signed features of a master tone curve on a 0-255 scale, by straight-line interpolation.

    mid: mean output shift over the midtones; contrast: relative slope change between inputs 64
    and 192; black: + lifted black level (fade), - inputs crushed to black; white: - lowered white
    level, + inputs clipped to white. The executor's own spline may differ slightly in size.
    """
    if curve_is_identity(points):
        return {}
    out = {'curve.mid': sum(_curve_at(points, x) for x in (64, 96, 128, 160, 192)) / 5.0 - 128.0,
           'curve.contrast': (_curve_at(points, 192) - _curve_at(points, 64)) / 128.0 - 1.0}
    low, high = _curve_at(points, 0), _curve_at(points, 255)
    if low > 0:
        out['curve.black_lift'] = low
    else:
        crushed = [x for x, y in points if y <= 0 and x > 0]
        if crushed:
            out['curve.black_crush'] = -max(crushed)
    if high < 255:
        out['curve.white_cut'] = -(255.0 - high)
    else:
        clipped = [x for x, y in points if y >= 255 and x < 255]
        if clipped:
            out['curve.white_clip'] = 255.0 - min(clipped)
    return {k: v for k, v in out.items() if v != 0}


# --------------------------------------------------------------------------
# Fact sheet
# --------------------------------------------------------------------------
def _scale_key(op, param, local):
    return ('local:' if local else '') + '%s.%s' % (op, param)


def _tier(key, magnitude, scales):
    """(tier or None, negligible?). A missing scale gives no tier: the fact is direction-only."""
    entry = scales.get(key)
    if entry is None and key.startswith('local:'):
        entry = scales.get(key[len('local:'):])
    if entry is None:
        return None, False
    floor, t1, t2 = entry
    if magnitude < floor:
        return None, True
    return ('slight' if magnitude < t1 else 'moderate' if magnitude < t2 else 'strong'), False


def _scope(target, zone=None, band=None):
    if target is not None:
        scope = {'type': 'region', 'ref': target}
        if zone:
            scope['zone'] = zone
        return scope
    if band:
        return {'type': 'band', 'ref': band}
    if zone:
        return {'type': 'zone', 'ref': zone}
    return {'type': 'whole'}


def _scope_key(scope):
    return scope['type'], scope.get('ref', ''), scope.get('zone', '')


def _contributions(calls):
    """Walk the calls once. Returns (contributions, needs, regions, flags, families).

    A contribution is one program setting that pushes one (scope, attribute) one way:
    {'scope', 'attribute', 'value' (signed), 'key' (scale key), 'source', and optionally
    'colour' or 'toward'}. `needs` are effects whose visible result needs the render.
    """
    numbers, others, regions, flags, families = {}, [], {}, [], []
    for call in calls:
        op, params = call['op'], call['params']
        if op not in families:
            families.append(op)
        if op not in KNOWN_OPS:
            flags.append('unknown_op:' + op)
            others.append((op, None, None, params.get('target') if isinstance(params.get('target'), str) else None))
            continue
        if op == 'mask':
            name, spec = params.get('name'), params.get('spec')
            if isinstance(name, str) and isinstance(spec, dict):
                kind, noun, place, coverage = describe_region(spec)
                regions[name] = {'name': name, 'kind': kind, 'noun': noun, 'place': place, 'coverage': coverage,
                                 'invert': bool(spec.get('invert', False)), 'used': False}
            else:
                flags.append('unreadable_mask')
            continue
        target = params.get('target')
        if target is not None and not isinstance(target, str):
            flags.append('unreadable_target:' + op)
            target = None
        for param in sorted(params):
            value = params[param]
            if param == 'target' or param in QUALIFIERS.get(op, ()):
                continue
            if _is_number(value):
                numbers[(op, param, target)] = numbers.get((op, param, target), 0.0) + float(value)
            else:
                others.append((op, param, value, target))

    contributions, needs = [], []

    def add(op, param, target, value, attribute, zone=None, band=None, key=None, recorded=None, **extra):
        item = {'scope': _scope(target, zone, band), 'attribute': attribute, 'value': value,
                'key': key or _scale_key(op, param, target is not None),
                'source': {'op': op, 'param': param, 'value': value if recorded is None else recorded}}
        if target is not None:
            item['source']['target'] = target
        item.update(extra)
        contributions.append(item)

    def need(kind, op, target, detail=None):
        needs.append({'kind': kind, 'op': op, 'target': target, 'detail': detail})

    used = set()
    for (op, param, target), value in sorted(numbers.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or '')):
        used.add((op, param, target))
        if value == 0:
            continue
        if (op, param) in SIMPLE:
            attribute, zone = SIMPLE[(op, param)]
            if op == 'vibsat' and param == 'Saturation' and value <= -100 and target is None:
                add(op, param, target, 1.0, 'monochrome', key='vibsat.monochrome', recorded=value)
            else:
                add(op, param, target, value, attribute, zone=zone)
            continue
        hsl = _HSL.match(param) if op == 'hsl' else None
        if target is not None and (hsl or (op == 'bw' and _GRAY.match(param))):
            flags.append('unmapped_param:%s.%s@region' % (op, param))     # a colour band inside a region: not seen
            need('unknown', op, target, param)
            continue
        if hsl:
            what, colour = hsl.group(1), hsl.group(2)
            attribute = {'Hue': 'band_hue', 'Saturation': 'band_saturation', 'Luminance': 'band_luminance'}[what]
            extra = {'toward': HUE_TOWARD[colour][0 if value < 0 else 1]} if what == 'Hue' else {}
            add(op, param, target, value, attribute, band=colour.lower(), **extra)
            continue
        if op == 'bw' and _GRAY.match(param):
            add(op, param, target, value, 'band_luminance', band=_GRAY.match(param).group(1).lower())
            continue
        if any(op == t[0] and param in (t[1], t[2]) for t in TINTS):
            continue                                        # handled as hue/saturation pairs below
        if op == 'look' and param == 'amount':
            continue                                        # handled with the look's name below
        if op == 'calibration':
            need('calibration', op, target, param)
            continue
        if op == 'local_hue' and param == 'LocalHue':
            need('hue_rotation', op, target, param)
            continue
        flags.append('unmapped_param:%s.%s' % (op, param))
        need('unknown', op, target, param)

    for op, hue_param, sat_param, zone in TINTS:
        for target in sorted({k[2] for k in numbers if k[0] == op and k[1] == sat_param}, key=lambda t: t or ''):
            saturation = numbers[(op, sat_param, target)]
            if saturation <= 0:
                continue
            hue = numbers.get((op, hue_param, target), 0.0)
            add(op, sat_param, target, saturation, 'tint_colour', zone=zone, colour=hue_name(hue), hue=hue)

    for op, param, value, target in others:
        if param is None:                                   # unknown op
            need('unknown', op, target)
        elif op == 'look' and param == 'name':
            amount = numbers.get(('look', 'amount', target), 1.0)
            if amount == 0:
                continue
            if isinstance(value, str) and value.upper().startswith('B&W'):
                add(op, param, target, 1.0, 'monochrome', key='look.monochrome', recorded=value)
            else:
                need('look', op, target, value if isinstance(value, str) else None)
        elif op == 'bw' and param == 'ConvertToGrayscale':
            if value is True or str(value).lower() == 'true':
                add(op, param, target, 1.0, 'monochrome', key='bw.monochrome', recorded=True)
        elif op == 'curves' and param == 'curves':
            if not isinstance(value, dict):
                flags.append('unreadable_curve')
                need('unknown', op, target, param)
                continue
            for name in sorted(value):
                points = _curve_points(value[name])
                if points is None:
                    flags.append('unreadable_curve')
                    need('unknown', op, target, name)
                elif name == 'ToneCurvePV2012':
                    for key, v in sorted(curve_features(points).items()):
                        attribute = {'curve.mid': 'lightness', 'curve.contrast': 'contrast'}.get(
                            key, 'black_point' if 'black' in key else 'white_point')
                        add(op, name, target, v, attribute, key=key)
                elif name in CURVE_CHANNELS:
                    if not curve_is_identity(points):
                        need('channel_curves', op, target, name)
                else:
                    flags.append('unmapped_param:curves.' + name)
                    need('unknown', op, target, name)
        else:
            flags.append('unmapped_param:%s.%s' % (op, param))
            need('unknown', op, target, param)
    return contributions, needs, regions, flags, families


def build_fact_sheet(program, *, scales=None):
    """The program-derived fact sheet (a JSON-serialisable dict). No pixels are read."""
    scales = SCALES if scales is None else scales
    calls = _calls(program)
    contributions, needs, regions, flags, families = _contributions(calls)

    groups = {}
    for item in contributions:
        key = _scope_key(item['scope']) + (item['attribute'],)
        groups.setdefault(key, []).append(item)

    facts = []
    for key in groups:
        items = groups[key]
        scope, attribute = items[0]['scope'], items[0]['attribute']
        fact = {'scope': scope, 'attribute': attribute, 'direction': 0, 'tier': None, 'status': 'stated',
                'reason': None, 'sources': [i['source'] for i in items]}
        kept = []
        for item in items:
            tier, negligible = _tier(item['key'], abs(item['value']), scales)
            if not negligible:
                kept.append((item, tier))
        if not kept:
            fact.update(status='negligible', reason='below_floor')
        else:
            if len(kept) < len(items):                      # settings too small to count stay on the record
                fact['negligible_sources'] = [i['source'] for i in items if all(i is not k for k, _ in kept)]
                fact['sources'] = [k['source'] for k, _ in kept]
            signs = {1 if item['value'] > 0 else -1 for item, _ in kept}
            if len(signs) > 1:
                fact.update(status='needs_render', reason='opposing_settings')
            else:
                fact['direction'] = signs.pop()
                tiers = [t for _, t in kept]
                fact['tier'] = None if None in tiers else max(tiers, key=lambda t: TIER_WEIGHT[t])
                top = max(kept, key=lambda pair: abs(pair[0]['value']))[0]
                for name in ('colour', 'toward'):
                    if name in top:
                        fact[name] = top[name]
                if attribute in POSITIVE_ONLY and fact['direction'] < 0:
                    fact.update(status='needs_render', reason='unusual_value')
        if attribute == 'monochrome':
            fact.update(direction=1, tier=None)
        if scope['type'] == 'region':
            region = regions.get(scope['ref'])
            if region is None:
                if fact['status'] == 'stated':
                    fact.update(status='needs_render', reason='unknown_region')
            else:
                region['used'] = True
                if region['coverage'] == 'none' and fact['status'] == 'stated':
                    fact.update(status='negligible', reason='empty_region')
        facts.append(fact)

    for item in needs:
        scope = _scope(item['target'])
        if item['target'] is not None and item['target'] in regions:
            regions[item['target']]['used'] = True
        facts.append({'scope': scope, 'attribute': item['kind'], 'direction': 0, 'tier': None,
                      'status': 'needs_render', 'reason': item['kind'],
                      'sources': [{'op': item['op'], 'param': item['detail']}]})

    monochrome = any(f['attribute'] == 'monochrome' and f['status'] == 'stated' for f in facts)
    if monochrome:
        for fact in facts:
            if fact['status'] != 'stated' or fact['scope']['type'] == 'region':
                continue
            if fact['attribute'] in ('chroma', 'band_saturation', 'band_hue'):
                fact.update(status='suppressed', reason='monochrome')        # no visible effect on a monochrome image
            elif fact['attribute'] in ('warmth', 'tint'):
                fact.update(status='needs_render', reason='monochrome')      # changes the tones, not the warmth
            elif fact['attribute'] == 'band_luminance' and any(s['op'] == 'hsl' for s in fact['sources']):
                fact.update(status='needs_render', reason='monochrome')

    def order(fact):
        scope = fact['scope']
        attribute = fact['attribute'] if fact['attribute'] in ATTRIBUTE_ORDER else 'unknown'
        return (SCOPE_ORDER.index(scope['type']), ATTRIBUTE_ORDER.index(attribute), scope.get('ref', ''),
                scope.get('zone', ''), json.dumps(fact['sources'], sort_keys=True))
    facts.sort(key=order)
    for index, fact in enumerate(facts):
        fact['id'] = 'F%d' % (index + 1)
        tier = fact['tier']
        fact['weight'] = 1 if (tier is None or fact['attribute'] in MINOR_ATTRIBUTES) else TIER_WEIGHT[tier]
        if fact['attribute'] == 'monochrome':
            fact['weight'] = TIER_WEIGHT['strong']          # a conversion is always a dominant change
    if not calls:
        flags.append('empty_program')
    program_dict = program.get('original_program', program) if isinstance(program, dict) else {}
    return {
        'fact_sheet_version': FACT_SHEET_VERSION, 'scales_version': SCALES_VERSION, 'source': 'program',
        'visibility_checked': False,
        'pair_id': program_dict.get('pair_id') if isinstance(program_dict, dict) else None,
        'program_sha256': program_dict.get('program_sha256') if isinstance(program_dict, dict) else None,
        'n_calls': len(calls), 'families': families,
        'geometry': 'no crop or rotation call exists in this program vocabulary',
        'monochrome': monochrome,
        'regions': [regions[name] for name in sorted(regions)],
        'facts': facts,
        'stated': [f['id'] for f in facts if f['status'] == 'stated'],
        'needs_render': [f['id'] for f in facts if f['status'] == 'needs_render'],
        'complete': not any(f.startswith(('unknown_op', 'unmapped_param', 'unreadable')) for f in flags),
        'flags': sorted(set(flags)),
    }


# --------------------------------------------------------------------------
# Seeded choices (SHA-256, so the same pair and seed give the same string on any machine)
# --------------------------------------------------------------------------
def _hash(seed, key, *slots):
    text = '\x1f'.join([TEMPLATE_VERSION, str(seed), key] + [str(s) for s in slots])
    return int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'big')


def _unit(seed, key, *slots):
    return _hash(seed, key, *slots) / float(1 << 64)


def _pick(options, seed, key, *slots):
    return options[_hash(seed, key, *slots) % len(options)]


def _draw(shares, seed, key, *slots):
    u, total = _unit(seed, key, *slots), sum(share for _, share in shares)
    running = 0.0
    for name, share in shares:
        running += share / total
        if u < running:
            return name
    return shares[-1][0]


# --------------------------------------------------------------------------
# Wording. Slots: {obj} what is edited ("it", or a region's noun phrase);
# {loc} " in <place>" for a region, else empty; {zone}/{zone0} a tone zone with
# and without its article; {band}/{band0} colour bands; {toward}; {colour};
# and exactly one optional amount slot: {a} adverbial after the verb phrase,
# {m} modifier before a comparative, {n} modifier before "<comparative> <noun>",
# {q} quantity before a mass noun.
# --------------------------------------------------------------------------
AMOUNT_AFTER = {'slight': ('a touch', 'slightly', 'a little', 'just a bit'),
                'moderate': ('a fair bit', 'noticeably', 'moderately', 'a decent amount'),
                'strong': ('a lot', 'strongly', 'heavily', 'significantly')}
AMOUNT_BEFORE = {'slight': ('a touch ', 'slightly ', 'a little ', 'a bit '),
                 'moderate': ('noticeably ', 'clearly ', 'a fair bit ', 'moderately '),
                 'strong': ('much ', 'a lot ', 'far ', 'way ')}
AMOUNT_ADJECTIVE = {'slight': ('slightly ', 'subtly '),
                    'moderate': ('noticeably ', 'clearly ', 'moderately '),
                    'strong': ('much ', 'far ', 'way ')}
AMOUNT_QUANTITY = {'slight': ('a little ', 'a touch of ', 'a bit of ', 'a hint of '),
                   'moderate': ('a fair amount of ', 'a moderate amount of ', 'a decent amount of '),
                   'strong': ('a lot of ', 'plenty of ', 'lots of ')}
AMOUNT_SLOTS = ('{a}', '{m}', '{n}', '{q}')
ZONE_WORDS = {'highlights': 'highlights', 'shadows': 'shadows', 'whites': 'whites', 'blacks': 'blacks',
              'darks': 'darks', 'lights': 'lights', 'midtones': 'midtones'}       # "darks"/"lights": the parametric curve's own region names
BAND_WORDS = {c.lower(): c.lower() + 's' for c in COLOURS}

PHRASES = {
    ('lightness', 1): {'full': ('brighten {obj}{a}', 'lighten {obj}{a}', 'make {obj} {m}brighter'),
                       'terse': ('{m}brighter{loc}', 'brighten{a}{loc}')},
    ('lightness', -1): {'full': ('darken {obj}{a}', 'make {obj} {m}darker', 'dim {obj}{a}'),
                        'terse': ('{m}darker{loc}', 'darken{a}{loc}')},
    ('zone_lightness', 1): {'full': ('lift {zone}{a}{loc}', 'brighten {zone}{a}{loc}', 'raise {zone}{a}{loc}',
                                     'bring {zone} up{a}{loc}'),
                            'terse': ('lift {zone0}{a}{loc}', '{n}brighter {zone0}{loc}')},
    ('zone_lightness', -1): {'full': ('pull {zone} down{a}{loc}', 'darken {zone}{a}{loc}',
                                      'bring {zone} down{a}{loc}', 'lower {zone}{a}{loc}'),
                             'terse': ('lower {zone0}{a}{loc}', '{n}darker {zone0}{loc}')},
    ('contrast', 1): {'full': ('add {q}contrast{loc}', 'increase the contrast{a}{loc}', 'give {obj} {m}more contrast'),
                      'terse': ('{m}more contrast{loc}',)},
    ('contrast', -1): {'full': ('soften the contrast{a}{loc}', 'reduce the contrast{a}{loc}',
                                'lower the contrast{a}{loc}', 'give {obj} {m}less contrast'),
                       'terse': ('{m}less contrast{loc}',)},
    ('warmth', 1): {'full': ('warm {obj} up{a}', 'make {obj} {m}warmer', 'add {q}warmth{loc}'),
                    'terse': ('{m}warmer{loc}',)},
    ('warmth', -1): {'full': ('cool {obj} down{a}', 'make {obj} {m}cooler'),
                     'terse': ('{m}cooler{loc}',)},
    ('tint', 1): {'full': ('add {q}magenta{loc}', 'push {obj}{a} toward magenta'),
                  'terse': ('{m}more magenta{loc}',)},
    ('tint', -1): {'full': ('add {q}green{loc}', 'push {obj}{a} toward green'),
                   'terse': ('{m}more green{loc}',)},
    ('chroma', 1): {'full': ('boost the colours{a}{loc}', 'make the colours{loc} {m}more vivid',
                             'add {q}saturation{loc}'),
                    'terse': ('{m}more saturation{loc}', '{n}more vivid colours{loc}')},
    ('chroma', -1): {'full': ('mute the colours{a}{loc}', 'tone the colours down{a}{loc}',
                              'make the colours{loc} {m}less saturated'),
                     'terse': ('{m}less saturation{loc}', '{n}more muted colours{loc}')},
    ('band_saturation', 1): {'full': ('boost {band}{a}', 'saturate {band}{a}', 'make {band} {m}more vivid'),
                             'terse': ('boost {band0}{a}', '{n}more vivid {band0}')},
    ('band_saturation', -1): {'full': ('mute {band}{a}', 'desaturate {band}{a}', 'tone {band} down{a}'),
                              'terse': ('mute {band0}{a}', '{n}less saturated {band0}')},
    ('band_luminance', 1): {'full': ('brighten {band}{a}', 'lighten {band}{a}', 'make {band} {m}brighter'),
                            'terse': ('{n}brighter {band0}', 'lighten {band0}{a}')},
    ('band_luminance', -1): {'full': ('darken {band}{a}', 'deepen {band}{a}', 'make {band} {m}darker'),
                             'terse': ('{n}darker {band0}', 'darken {band0}{a}')},
    ('band_hue', 1): {'full': ('shift {band}{a} toward {toward}', 'push {band}{a} toward {toward}',
                               'move {band}{a} toward {toward}'),
                      'terse': ('{band0}{a} toward {toward}', 'shift {band0}{a} toward {toward}')},
    ('clarity', 1): {'full': ('add {q}punch to the midtones{loc}', 'add {q}local contrast{loc}',
                              'make the details{loc} pop{a}'),
                     'terse': ('{m}more punch{loc}', '{m}more local contrast{loc}')},
    ('clarity', -1): {'full': ('soften the midtone contrast{a}{loc}', 'reduce the local contrast{a}{loc}',
                               'make {obj} look {m}softer'),
                      'terse': ('{n}softer look{loc}', '{m}less local contrast{loc}')},
    ('texture', 1): {'full': ('bring out the fine detail{a}{loc}', 'enhance the fine texture{a}{loc}',
                              'make the fine detail{loc} {m}crisper'),
                     'terse': ('{m}more fine detail{loc}', '{n}crisper texture{loc}')},
    ('texture', -1): {'full': ('smooth the fine detail{a}{loc}', 'soften the fine texture{a}{loc}',
                               'make the fine detail{loc} {m}smoother'),
                      'terse': ('{n}smoother texture{loc}', '{m}less fine detail{loc}')},
    ('dehaze', 1): {'full': ('cut through the haze{a}{loc}', 'clear the haze{a}{loc}', 'reduce the haze{a}{loc}'),
                    'terse': ('{m}less haze{loc}', 'clear haze{a}{loc}')},
    ('dehaze', -1): {'full': ('add {q}haze{loc}', 'make {obj} {m}hazier'),
                     'terse': ('{m}more haze{loc}', '{m}hazier{loc}')},
    ('black_point', 1): {'full': ('fade the blacks{a}{loc}', 'raise the black level{a}{loc}',
                                  'give the blacks{loc} a faded look'),
                         'terse': ('faded blacks{loc}', 'fade blacks{a}{loc}')},
    ('black_point', -1): {'full': ('crush the blacks{a}{loc}', 'clip the deepest blacks{a}{loc}'),
                          'terse': ('crushed blacks{loc}', 'crush blacks{a}{loc}')},
    ('white_point', 1): {'full': ('push the brightest whites up{a}{loc}', 'brighten the brightest whites{a}{loc}'),
                         'terse': ('{n}brighter top whites{loc}',)},
    ('white_point', -1): {'full': ('dim the brightest whites{a}{loc}', 'pull the brightest whites down{a}{loc}',
                                   'flatten the brightest highlights{a}{loc}'),
                          'terse': ('{n}dimmer top whites{loc}',)},
    ('tint_whole', 1): {'full': ('add {q}{colour} across the image', 'push the overall tone{a} toward {colour}',
                                 'add a {colour} tint'),
                        'terse': ('{colour} tint', '{m}more {colour} overall')},
    ('tint_zone', 1): {'full': ('add {q}{colour} to {zone}{loc}', 'push {zone}{a} toward {colour}{loc}',
                                'tint {zone} {colour}{loc}'),
                       'terse': ('{colour} tint in {zone0}{loc}', '{m}more {colour} in {zone0}{loc}')},
    ('tint_region', 1): {'full': ('add {q}{colour} to {obj}', 'push {obj}{a} toward {colour}', 'tint {obj} {colour}'),
                         'terse': ('{colour} tint{loc}', '{m}more {colour}{loc}')},
    ('vignette', -1): {'full': ('darken the edges{a}', 'darken the corners{a}', 'add a dark vignette'),
                       'terse': ('{n}darker edges', 'dark vignette')},
    ('vignette', 1): {'full': ('brighten the edges{a}', 'lighten the corners{a}', 'add a light vignette'),
                      'terse': ('{n}brighter edges', 'light vignette')},
    ('grain', 1): {'full': ('add {q}grain', 'add {q}film grain', 'make {obj} {m}grainier'),
                   'terse': ('{q}grain', '{m}more grain')},
    ('sharpness', 1): {'full': ('sharpen {obj}{a}', 'add {q}sharpening{loc}', 'make the details{loc} {m}sharper'),
                       'terse': ('sharpen{a}{loc}', '{m}sharper{loc}')},
    ('sharpness', -1): {'full': ('soften the details{a}{loc}', 'blur {obj}{a}'),
                        'terse': ('{n}softer details{loc}', 'soften{a}{loc}')},
    ('noise', 1): {'full': ('reduce the noise{a}{loc}', 'clean up the noise{a}{loc}', 'smooth out the noise{a}{loc}'),
                   'terse': ('{m}less noise{loc}', 'denoise{a}{loc}')},
    ('colour_noise', 1): {'full': ('reduce the colour noise{a}{loc}', 'clean up the colour noise{a}{loc}'),
                          'terse': ('{m}less colour noise{loc}',)},
    ('monochrome', 1): {'full': ('convert {obj} to black and white', 'make {obj} black and white',
                                 'turn {obj} black and white'),
                        'terse': ('black and white', 'b&w', 'monochrome')},
}
# Extra verbs that fit one tone zone only.
ZONE_EXTRA = {('shadows', 1): ('open up {zone}{a}{loc}',), ('blacks', -1): ('deepen {zone}{a}{loc}',),
              ('highlights', -1): ('tame {zone}{a}{loc}',)}
WHOLE_OBJECTS = ('it', 'the image', 'the photo', 'this photo')
CASUAL_OPENERS = ('can you ', 'could you ', 'please ', '', "i'd like you to ", 'hey, can you ')
SELECTIVE_CLOSERS = {'full': ('leave the rest as it is', 'keep everything else unchanged', "don't touch anything else"),
                     'terse': ('rest untouched', 'nothing else')}
NUMERIC_CLOSERS = (', nothing else', ' and nothing else', ', no other changes')
NUMERIC_BRIDGES = ('Also ', 'Then ', 'On top of that, ')
# LD 7.4: no phrase states a direction, a look or an object. PLACEHOLDER: the design asks for
# about 150 phrases approved once by the owner; these few come from its illustrations.
OPEN_BANK = ('make this look better', 'can you fix this up', 'auto enhance',
             'edit this for me, whatever you think it needs', 'just make it nicer', 'clean edit please',
             'improve this photo', 'make this photo look its best', 'give this a nice edit', 'enhance this')
# For an empty program. Not in the design: this file's addition, true by construction.
NO_EDIT_BANK = ('leave it as it is', 'no changes needed', 'keep this photo unchanged', "don't change anything")


def _phrase_key(fact):
    scope, attribute = fact['scope'], fact['attribute']
    zoned = scope['type'] == 'zone' or (scope['type'] == 'region' and scope.get('zone'))
    if attribute == 'lightness' and zoned:
        return 'zone_lightness'
    if attribute == 'tint_colour':
        return 'tint_zone' if zoned else ('tint_region' if scope['type'] == 'region' else 'tint_whole')
    return attribute


def _join(parts):
    parts = list(parts)
    if len(parts) <= 1:
        return ''.join(parts)
    return ', '.join(parts[:-1]) + ' and ' + parts[-1]


def _cluster_regions(requirements, facts):
    """Keep salience order, but let each region's requirements follow its first one."""
    out = []
    for requirement in requirements:
        scope = facts[requirement['fact']]['scope']
        position = len(out)
        if scope['type'] == 'region':
            same = [i for i, r in enumerate(out) if facts[r['fact']]['scope'].get('ref') == scope['ref']
                    and facts[r['fact']]['scope']['type'] == 'region']
            if same:
                position = same[-1] + 1
        out.insert(position, requirement)
    return out


def _group(requirements, facts):
    """Merge tone zones or colour bands that share verb, direction and amount into one clause."""
    groups, index = [], {}
    for requirement in _cluster_regions(requirements, facts):
        fact = facts[requirement['fact']]
        scope = fact['scope']
        key = None
        if scope['type'] in ('zone', 'band'):
            key = (scope['type'], _phrase_key(fact), fact['direction'], requirement['mode'],
                   requirement['tier'] if requirement['mode'] == 'word' else None,
                   fact.get('toward'), fact.get('colour'))
        if key is not None and key in index:
            groups[index[key]].append(requirement)
        else:
            if key is not None:
                index[key] = len(groups)
            groups.append([requirement])
    return groups


def _clause(group, facts, regions, register, seed, key, slot, first, after_region=False, same_region=False):
    """Words for one group of requirements. Returns the clause text.

    after_region: an earlier clause named a region, so "it" would be read as that region.
    same_region: the clause just before this one named this same region, so it is "there".
    """
    head = facts[group[0]['fact']]
    scope = head['scope']
    phrase = _phrase_key(head)
    direction = 1 if phrase in ('band_hue', 'tint_whole', 'tint_zone', 'tint_region', 'monochrome') else head['direction']
    style = 'terse' if register == 'terse' else 'full'
    variants = list(PHRASES[(phrase, direction)][style])
    if style == 'full' and phrase == 'zone_lightness' and len(group) == 1:
        zone = scope.get('zone') or scope.get('ref')
        variants += list(ZONE_EXTRA.get((zone, direction), ()))
    amount = group[0]['tier'] if group[0]['mode'] == 'word' else None
    if amount:
        variants = [v for v in variants if any(s in v for s in AMOUNT_SLOTS)]
    template = _pick(variants, seed, key, 'phrase', slot)
    a = m = n = q = ''
    if amount:
        if '{a}' in template:
            a = ' ' + _pick(AMOUNT_AFTER[amount], seed, key, 'amount', slot)
        elif '{m}' in template:
            m = _pick(AMOUNT_BEFORE[amount], seed, key, 'amount', slot)
        elif '{n}' in template:
            n = _pick(AMOUNT_ADJECTIVE[amount], seed, key, 'amount', slot)
        else:
            q = _pick(AMOUNT_QUANTITY[amount], seed, key, 'amount', slot)
    obj, loc = ('it' if not first or style == 'terse' else _pick(WHOLE_OBJECTS, seed, key, 'object')), ''
    if after_region and scope['type'] != 'region':
        obj, loc = 'the whole image', (' overall' if style == 'terse' and '{obj}' not in template else '')
    if scope['type'] == 'region':
        region = regions[scope['ref']]
        obj, loc = ('that area', ' there') if same_region else (region['noun'], ' ' + region['place'])
    zones = [ZONE_WORDS[facts[r['fact']]['scope'].get('zone') or facts[r['fact']]['scope'].get('ref')]
             for r in group if _phrase_key(facts[r['fact']]) in ('zone_lightness', 'tint_zone')]
    bands = [BAND_WORDS[facts[r['fact']]['scope']['ref']] for r in group if facts[r['fact']]['scope']['type'] == 'band']
    text = template.format(a=a, m=m, n=n, q=q, obj=obj, loc=loc, zone='the ' + _join(zones), zone0=_join(zones),
                           band='the ' + _join(bands), band0=_join(bands),
                           toward=head.get('toward', ''), colour=head.get('colour', ''))
    if scope['type'] == 'region' and '{obj}' not in template and '{loc}' not in template:
        text += loc                                         # a region's place is always said
    return text


def _clauses(groups, facts, regions, register, seed, key, numeric=False):
    out, seen_region, last = [], False, None
    for index, group in enumerate(groups):
        scope = facts[group[0]['fact']]['scope']
        region = scope['ref'] if scope['type'] == 'region' else None
        out.append(_clause(group, facts, regions, register, seed, key, index, index == 0 and not numeric,
                           seen_region, region is not None and region == last))
        seen_region = seen_region or region is not None
        last = region if region is not None else last
    return out


def _sentences(clauses, per_sentence=4):
    chunks = [clauses[i:i + per_sentence] for i in range(0, len(clauses), per_sentence)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2:] = [chunks[-2] + chunks[-1]]
    return [_join(chunk) for chunk in chunks]


def _capital(text):
    return text[:1].upper() + text[1:]


def _compose(clauses, register, seed, key, closer=None):
    if register == 'terse':
        return ', '.join(clauses + ([closer] if closer else []))
    sentences = _sentences(clauses)
    if register == 'photographer':
        return ' '.join(_capital(s) + '.' for s in sentences + ([closer] if closer else []))
    opener = _pick(CASUAL_OPENERS, seed, key, 'opener')
    question = opener.endswith('can you ') or opener.startswith('could you')
    body = opener + sentences[0] + ('?' if question and len(sentences) == 1 and not closer else '.')
    rest = [s + '.' for s in sentences[1:] + ([closer] if closer else [])]
    if _unit(seed, key, 'case') < 0.5:
        return ' '.join([body] + rest)
    return ' '.join([_capital(body)] + [_capital(s) for s in rest])


def _number(value, exposure=False):
    if exposure:
        return '%+.2f' % value
    return '%+d' % int(round(value)) if abs(value - round(value)) < 1e-9 else '%+.1f' % value


# --------------------------------------------------------------------------
# Contract and label
# --------------------------------------------------------------------------
def _salience(fact):
    scope = fact['scope']
    return (-fact['weight'], ATTRIBUTE_ORDER.index(fact['attribute']), SCOPE_ORDER.index(scope['type']),
            scope.get('ref', ''), scope.get('zone', ''))


def _requirements(facts, role, seed, key):
    out = []
    for fact in facts:
        wants_word = _unit(seed, key, 'mode', role, fact['id']) < MODE_SHARE.get(role, 0.0)
        mode = 'word' if wants_word and fact['tier'] and fact['attribute'] != 'monochrome' else 'direction'
        out.append({'rid': 'R%d' % (len(out) + 1), 'fact': fact['id'], 'kind': 'effect', 'scope': fact['scope'],
                    'attribute': fact['attribute'], 'direction': fact['direction'], 'mode': mode,
                    'tier': fact['tier'], 'critical': fact['tier'] in ('moderate', 'strong') or fact['attribute'] == 'monochrome',
                    'weight': fact['weight'], 'basis': 'program', 'interval': None})
    return out


def _numeric_plan(calls, sheet):
    """(named values, remaining stated facts) if a numeric request is possible, else None."""
    counts, values = Counter(), {}
    for call in calls:
        if call['params'].get('target') is not None:
            continue
        for param, value in call['params'].items():
            if (call['op'], param) in NUMERIC_KEYS and _is_number(value) and value != 0:
                counts[(call['op'], param)] += 1
                values[(call['op'], param)] = float(value)
    if not values or any(n > 1 for n in counts.values()) or not sheet['complete']:
        return None
    remainder = []
    is_named = lambda s: (s['op'], s.get('param')) in NUMERIC_KEYS and 'target' not in s
    for fact in sheet['facts']:
        if not all(is_named(s) for s in fact.get('negligible_sources', ())):
            return None                                     # a small setting neither named nor stated
        named = [s for s in fact['sources'] if is_named(s)]
        if named and len(named) == len(fact['sources']):
            continue                                        # the numbers state it exactly
        if named or fact['status'] != 'stated':
            return None                                     # part named and part not, or a setting no clause states
        remainder.append(fact)
    return [(label, values[(op, param)], op == 'exposure') for op, param, label in NUMERIC if (op, param) in values], remainder


def _open_ok(sheet):
    """LD 4.5, approximated from the program: a corrective edit with no look, tint or strong cast."""
    if not sheet['stated'] or sheet['needs_render'] or sheet['monochrome']:
        return False
    for fact in sheet['facts']:
        if fact['status'] != 'stated':
            continue
        if fact['attribute'] in ('tint_colour', 'grain', 'black_point'):
            return False
        if fact['attribute'] in ('warmth', 'tint') and fact['tier'] == 'strong':
            return False
    return True


def build_label(program, *, seed, mix=None, scales=None, general_max=GENERAL_MAX_FACTS):
    """The whole record for one request: fact sheet, contract and text.

    The same program (its pair id) and seed always give the same record. A different seed
    redraws the role, the register and the wording, so a trainer can pass the pass number.
    general_max: how many dominant facts a general request may state (the design says three;
    a larger value gives a more informative request that is still open-ended and still true).
    """
    calls = _calls(program)
    key = program_key(program)
    sheet = build_fact_sheet(program, scales=scales)
    facts = {f['id']: f for f in sheet['facts']}
    regions = {r['name']: r for r in sheet['regions']}
    stated = sorted((facts[i] for i in sheet['stated']), key=_salience)
    blocked = bool(sheet['needs_render']) or not sheet['complete']
    role_drawn = _draw(DEFAULT_MIX if mix is None else tuple(mix), seed, key, 'role')
    register = _draw(REGISTER_SHARE, seed, key, 'register')

    numeric = _numeric_plan(calls, sheet)
    plans = {}
    if stated:
        count = min(len(stated), 1 + _hash(seed, key, 'general_count') % max(1, int(general_max)))
        plans['general'] = _requirements(stated[:count], 'general', seed, key)
        if not blocked:
            requirements = _requirements(stated, 'specific', seed, key)
            if len(_group(requirements, facts)) <= MAX_SPECIFIC_CLAUSES:
                plans['specific'] = requirements
            if all(f['scope']['type'] == 'region' for f in sheet['facts']):
                requirements = _requirements(stated, 'selective', seed, key)
                if len(_group(requirements, facts)) <= MAX_SPECIFIC_CLAUSES:
                    plans['selective'] = requirements
        if _open_ok(sheet):
            plans['open'] = []
    if numeric is not None:
        remainder = _requirements(sorted(numeric[1], key=_salience), 'numeric', seed, key)
        if len(_group(remainder, facts)) <= MAX_NUMERIC_REMAINDER:
            plans['numeric'] = remainder

    role = next((r for r in (role_drawn, 'specific', 'general', 'numeric') if r in plans), None)
    label = {'label_version': 'lab-tmpl-v0', 'template_version': TEMPLATE_VERSION, 'mix_version': MIX_VERSION,
             'fact_sheet_version': FACT_SHEET_VERSION, 'scales_version': SCALES_VERSION,
             'pair_id': sheet['pair_id'], 'key': key, 'seed': seed, 'language': 'en',
             'role_drawn': role_drawn, 'register': register, 'fidelity_applicable': False, 'pinning': None,
             'pinning_version': 'pin-v0-placeholder', 'reference_form': False, 'fallback': False,
             'requirements': [], 'exact': [], 'fact_sheet': sheet}

    if role is None:
        empty = not calls
        label.update(role='none' if empty else 'open', register='casual', fallback=not empty,
                     text_source='no_edit' if empty else 'generic_fallback',
                     text=_pick(NO_EDIT_BANK if empty else OPEN_BANK, seed, key, 'bank'))
        return label
    if role == 'open':
        label.update(role=role, register='casual', text_source='bank', text=_pick(OPEN_BANK, seed, key, 'bank'))
        return label

    requirements = plans[role]
    groups = _group(requirements, facts)
    if role == 'numeric':
        named = numeric[0]
        items = ['%s %s' % (name, _number(value, exposure)) for name, value, exposure in named]
        text = _join(items)
        if _unit(seed, key, 'numeric_form') < 0.5:
            text = 'Set ' + _join(['%s to %s' % (name, _number(value, exposure)) for name, value, exposure in named])
        if groups:
            clauses = _clauses(groups, facts, regions, 'photographer', seed, key, numeric=True)
            tail = _sentences(clauses)
            text += '. ' + _pick(NUMERIC_BRIDGES, seed, key, 'bridge') + tail[0] + '.'
            text += ''.join(' ' + _capital(s) + '.' for s in tail[1:])
        else:
            text += _pick(NUMERIC_CLOSERS, seed, key, 'closer') + '.'
        label.update(role=role, register='numeric', text_source='template', text=text, requirements=requirements,
                     exact=[{'parameter': name, 'value': value, 'mode': 'exact', 'authority': 'program',
                             'critical': True} for name, value, _ in named])
        return label

    clauses = _clauses(groups, facts, regions, register, seed, key)
    closer = None
    if role == 'selective':
        closer = _pick(SELECTIVE_CLOSERS['terse' if register == 'terse' else 'full'], seed, key, 'closer')
    label.update(role=role, text_source='template', text=_compose(clauses, register, seed, key, closer),
                 requirements=requirements)
    if role == 'specific':
        weight = sum(r['weight'] for r in requirements)
        label.update(fidelity_applicable=True,
                     pinning=round(sum(r['weight'] * TIGHTNESS[r['mode']] for r in requirements) / weight, 4))
    return label


def template_request(program, *, seed, mix=None, general_max=GENERAL_MAX_FACTS):
    """The request string for one pair. Deterministic in (pair id, seed); never empty."""
    return build_label(program, seed=seed, mix=mix, general_max=general_max)['text']


def format_label(label):
    """A label and its fact sheet as a few plain lines, for reading."""
    sheet = label['fact_sheet']
    used = {r['fact']: r for r in label['requirements']}
    lines = ['pair      %s' % (label['pair_id'] or label['key']),
             'request   %s' % label['text'],
             'role      %s (drawn %s), register %s, source %s%s' % (
                 label['role'], label['role_drawn'], label['register'], label['text_source'],
                 '' if label['pinning'] is None else ', pinning %.2f' % label['pinning']),
             'program   %d calls: %s' % (sheet['n_calls'], ' '.join(sheet['families']))]
    for item in label['exact']:
        lines.append('  exact   %s %s' % (item['parameter'], _number(item['value'], item['parameter'] == 'Exposure')))
    for region in sheet['regions']:
        lines.append('  region  %s: %s, %s' % (region['name'], region['kind'], region['noun']))
    for fact in sheet['facts']:
        scope = fact['scope']
        where = scope['type'] + ''.join(':' + scope[k] for k in ('ref', 'zone') if k in scope)
        what = fact['attribute'] + ''.join(' ' + fact[k] for k in ('colour', 'toward') if k in fact)
        source = ', '.join('%s.%s=%s' % (s['op'], s.get('param'), ('%+g' % s['value']) if _is_number(s.get('value')) else s.get('value'))
                           for s in fact['sources'])
        state = fact['status'] if fact['status'] == 'stated' else '%s (%s)' % (fact['status'], fact['reason'])
        said = ''
        if fact['id'] in used:
            said = '  -> said, %s' % ('amount word' if used[fact['id']]['mode'] == 'word' else 'direction only')
        lines.append('  %-4s %-22s %-28s %s %-9s %s [%s]%s' % (
            fact['id'], where, what, {1: '+', -1: '-', 0: ' '}[fact['direction']], fact['tier'] or '', state, source, said))
    return '\n'.join(lines)


# --------------------------------------------------------------------------
# Manifests, summary and command line
# --------------------------------------------------------------------------
def _open(path, mode='rt'):
    path = str(path)
    return gzip.open(path, mode, encoding='utf-8') if path.endswith('.gz') else open(path, mode, encoding='utf-8')


def read_manifest(path, limit=None):
    with _open(path) as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                return
            if line.strip():
                yield json.loads(line)


def load_requests(path):
    """{pair_id: request} from a file written by the `requests` command."""
    with _open(path) as handle:
        return {row['pair_id']: row['request'] for row in map(json.loads, filter(str.strip, handle))}


def _quantiles(values):
    values = sorted(values)
    if not values:
        return {}
    at = lambda p: values[min(len(values) - 1, int(p * len(values)))]
    return {'min': values[0], 'p10': at(0.10), 'p25': at(0.25), 'median': at(0.50), 'p75': at(0.75),
            'p90': at(0.90), 'p99': at(0.99), 'max': values[-1], 'mean': round(sum(values) / len(values), 2)}


def summarize(labels):
    n = len(labels)
    share = lambda counter: {k: round(v / n, 4) for k, v in sorted(counter.items(), key=lambda kv: -kv[1])}
    texts = Counter(l['text'] for l in labels)
    flags = Counter(f for l in labels for f in l['fact_sheet']['flags'])
    reasons = Counter(f['reason'] for l in labels for f in l['fact_sheet']['facts'] if f['status'] == 'needs_render')
    return {
        'pairs': n, 'template_version': TEMPLATE_VERSION, 'scales_version': SCALES_VERSION,
        'fact_sheet_version': FACT_SHEET_VERSION, 'mix_version': MIX_VERSION,
        'words': _quantiles([len(l['text'].split()) for l in labels]),
        'characters': _quantiles([len(l['text']) for l in labels]),
        'distinct_strings': len(texts), 'distinct_share': round(len(texts) / n, 4) if n else 0.0,
        'empty_strings': sum(1 for l in labels if not l['text'].strip()),
        'role_drawn': share(Counter(l['role_drawn'] for l in labels)),
        'role': share(Counter(l['role'] for l in labels)),
        'register': share(Counter(l['register'] for l in labels)),
        'text_source': share(Counter(l['text_source'] for l in labels)),
        'generic_fallback_share': round(sum(1 for l in labels if l['fallback']) / n, 4) if n else 0.0,
        'no_edit_share': round(sum(1 for l in labels if l['role'] == 'none') / n, 4) if n else 0.0,
        'pairs_with_needs_render_fact': round(sum(1 for l in labels if l['fact_sheet']['needs_render']) / n, 4) if n else 0.0,
        'needs_render_reasons': dict(reasons.most_common()),
        'pairs_with_region_requirement': round(sum(1 for l in labels if any(
            r['scope']['type'] == 'region' for r in l['requirements'])) / n, 4) if n else 0.0,
        'requirements_per_request': _quantiles([len(l['requirements']) + len(l['exact']) for l in labels]),
        'stated_facts_per_pair': _quantiles([len(l['fact_sheet']['stated']) for l in labels]),
        'families': dict(Counter(op for l in labels for op in l['fact_sheet']['families']).most_common()),
        'flags': dict(flags.most_common()),
        'most_common_strings': [[text, count] for text, count in texts.most_common(10)],
    }


def calibrate(rows):
    """Draft scale table from programs: floor = 10th percentile of |value|, then terciles above it."""
    values = {}
    for row in rows:
        for item in _contributions(_calls(row))[0]:
            if item['attribute'] != 'monochrome':
                values.setdefault(item['key'], []).append(abs(item['value']))
    table = {}
    for key in sorted(values):
        data = sorted(values[key])
        if len(data) < 30:
            continue
        floor = data[int(0.10 * len(data))]
        kept = [v for v in data if v >= floor]
        table[key] = (round(floor, 4), round(kept[int(len(kept) / 3)], 4), round(kept[int(2 * len(kept) / 3)], 4))
    return table, {key: len(v) for key, v in values.items()}


def _parse_mix(text):
    if not text:
        return None
    return tuple((name, float(share)) for name, share in (part.split('=') for part in text.split(',')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    req = sub.add_parser('requests', help='manifest -> one line per pair: pair_id, request, role, register')
    req.add_argument('manifest', nargs='+')
    req.add_argument('--out', required=True, help='.jsonl or .jsonl.gz')
    req.add_argument('--summary', help='write the summary JSON here as well as printing it')
    req.add_argument('--seed', default='0')
    req.add_argument('--limit', type=int)
    req.add_argument('--mix', help='e.g. general=0.5,specific=0.5 (default: the design mix)')
    req.add_argument('--general-max', type=int, default=GENERAL_MAX_FACTS,
                     help='facts a general request may state (design: 3)')
    exa = sub.add_parser('examples', help='print a few requests with their fact sheets')
    exa.add_argument('manifest')
    exa.add_argument('-n', type=int, default=5)
    exa.add_argument('--seed', default='0')
    exa.add_argument('--roles', default='specific,general,numeric,selective,open')
    exa.add_argument('--mix', help='as for requests')
    exa.add_argument('--json', action='store_true', help='full JSON instead of the compact lines')
    cal = sub.add_parser('calibrate', help='print a draft SCALES table from a manifest')
    cal.add_argument('manifest')
    args = parser.parse_args(argv)

    if args.command == 'calibrate':
        table, counts = calibrate(read_manifest(args.manifest))
        print('SCALES = {')
        for key in table:
            print('    %r: %r,    # n=%d' % (key, table[key], counts[key]))
        print('}')
        skipped = {k: n for k, n in counts.items() if k not in table}
        print('# fewer than 30 values, left uncalibrated: %s' % json.dumps(skipped, sort_keys=True))
        return 0

    if args.command == 'examples':
        wanted = [r for r in args.roles.split(',') if r]
        found = {role: [] for role in wanted}
        mix = _parse_mix(args.mix)
        for row in read_manifest(args.manifest):
            label = build_label(row, seed=args.seed, mix=mix)
            if label['role'] in found and len(found[label['role']]) < args.n:
                found[label['role']].append((label, _calls(row)))
            if all(found.values()) and sum(map(len, found.values())) >= args.n:
                break
        shown, depth = [], 0
        while len(shown) < args.n and any(len(v) > depth for v in found.values()):
            shown += [found[role][depth] for role in wanted if len(found[role]) > depth]
            depth += 1
        shown = shown[:args.n]
        for label, calls in shown:
            if args.json:
                sheet = label.pop('fact_sheet')
                print(json.dumps({'request': label['text'], 'label': label, 'fact_sheet': sheet,
                                  'program_calls': calls}, indent=1, ensure_ascii=False))
            else:
                print(format_label(label))
            print('-' * 78)
        return 0

    mix = _parse_mix(args.mix)
    labels, counts = [], {}
    with _open(args.out, 'wt') as out:
        for manifest in args.manifest:
            for row in read_manifest(manifest, args.limit):
                label = build_label(row, seed=args.seed, mix=mix, general_max=args.general_max)
                labels.append(label)
                counts[manifest] = counts.get(manifest, 0) + 1
                out.write(json.dumps({'pair_id': label['pair_id'] or label['key'], 'request': label['text'],
                                      'role': label['role'], 'register': label['register'],
                                      'text_source': label['text_source']}, ensure_ascii=False) + '\n')
    summary = summarize(labels)
    summary.update(manifests=counts, seed=args.seed, mix=dict(mix or DEFAULT_MIX), general_max=args.general_max)
    text = json.dumps(summary, indent=1, ensure_ascii=False)
    if args.summary:
        with open(args.summary, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
