"""Thin real adapters behind the interfaces of ``interfaces.py``.

Nothing here is imported by the reward arithmetic. Heavy libraries are imported
only when an adapter is built, so the package itself imports on a bare CPU box.

What was and was not run when this was written (25 Nov 2026, on a Mac, CPU only):

    Ciede2000         run in the unit tests; numpy only, checked against scikit-image and Sharma's test pairs
    Lpips             NOT run: the ``lpips`` package is not installed here
    Flip              NOT run: the ``flip_evaluator`` package is not installed here
    PairMeasureMeter  run in the unit tests with stand-in functions, and once by hand
                      against the labeling code's own measure.py (numpy only)
    CwupidQuality     the combining arithmetic is run in the unit tests; no Cwupid model
                      is loaded here, the caller supplies the function that runs it
    CallableJudge     a pass-through; no judge model is loaded here

The LPIPS and FLIP calls are the ones this repository already used in
``whole_recipe_check.py`` (AlexNet LPIPS 0.1; ``flip_evaluator.evaluate(reference,
test, 'LDR')``). Images are float arrays, height x width x 3, sRGB pixel values 0
to 1, the two images of a comparison the same size. ``p3_to_srgb`` brings Display
P3 pixel values (what the corpus JPEGs hold, and so what our renders hold) to sRGB.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from .labels import Change
from .settings import Settings


# sRGB and Display P3 primaries to CIE XYZ (both D65), as the project's colour code has them
# (open_items/icc_srgb.py, luna_reward_20261110/measure.py). Colour science constants, not reward settings.
_SRGB_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
_P3_TO_XYZ = ((0.4865709, 0.2656677, 0.1982173), (0.2289746, 0.6917385, 0.0792869), (0.0, 0.0451134, 1.0439444))
_WHITE_D65 = (0.95047, 1.0, 1.08883)


def srgb_decode(encoded):
    """sRGB transfer curve: encoded 0..1 values to linear light."""
    import numpy as np
    u = np.clip(np.asarray(encoded, np.float64), 0.0, 1.0)
    return np.where(u > 0.04045, ((u + 0.055) / 1.055) ** 2.4, u / 12.92)


def srgb_encode(linear):
    import numpy as np
    lin = np.clip(np.asarray(linear, np.float64), 0.0, 1.0)
    return np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)


def p3_to_srgb(encoded):
    """Display P3 pixel values (sRGB transfer curve) as sRGB pixel values, colours outside sRGB clipped.

    The same conversion as open_items/icc_srgb.open_rgb, on float arrays.
    """
    import numpy as np
    matrix = np.linalg.inv(np.array(_SRGB_TO_XYZ)) @ np.array(_P3_TO_XYZ)
    return srgb_encode(srgb_decode(encoded) @ matrix.T)


def srgb_to_lab(encoded):
    """CIELAB (D65) of sRGB pixel values 0..1, shape (..., 3)."""
    import numpy as np
    xyz = srgb_decode(np.asarray(encoded)[..., :3]) @ np.array(_SRGB_TO_XYZ).T / np.array(_WHITE_D65)
    f = np.where(xyz > 216.0 / 24389.0, np.cbrt(xyz), (24389.0 / 27.0 * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def lab_to_srgb(lab):
    """sRGB pixel values 0..1 of CIELAB (D65) values, shape (..., 3): the inverse of ``srgb_to_lab``.
    Colours outside sRGB are clipped to the displayable range."""
    import numpy as np
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0], -1)
    edge = 6.0 / 29.0
    xyz = np.where(f > edge, f ** 3, (116.0 * f - 16.0) * 27.0 / 24389.0) * np.array(_WHITE_D65)
    return srgb_encode(xyz @ np.linalg.inv(np.array(_SRGB_TO_XYZ)).T)


def blend_lab(start, end, factor):
    """sRGB pixel values ``factor`` of the way from ``start`` to ``end`` in CIELAB (both sRGB, same size).
    0 is ``start``, 1 is ``end``; above 1 it extrapolates. The result is clipped to the displayable range."""
    import numpy as np
    a, b = srgb_to_lab(start), srgb_to_lab(end)
    return np.asarray(lab_to_srgb(a + factor * (b - a)), np.float32)


def delta_e_2000(lab1, lab2):
    """CIEDE2000 colour difference per pixel (Sharma, Wu and Dalal 2005), numpy only."""
    import numpy as np
    lab1, lab2 = np.asarray(lab1, np.float64), np.asarray(lab2, np.float64)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    c_bar = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(c_bar ** 7 / (c_bar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    two_pi = 2 * np.pi
    h1p, h2p = np.arctan2(b1, a1p) % two_pi, np.arctan2(b2, a2p) % two_pi
    grey = (c1p * c2p) == 0
    dh = h2p - h1p
    dh = np.where(dh > np.pi, dh - two_pi, np.where(dh < -np.pi, dh + two_pi, dh))
    dh = np.where(grey, 0.0, dh)
    d_l, d_c = l2 - l1, c2p - c1p
    d_h = 2 * np.sqrt(c1p * c2p) * np.sin(dh / 2)
    l_bar, c_barp = (l1 + l2) / 2, (c1p + c2p) / 2
    h_sum, h_gap = h1p + h2p, np.abs(h1p - h2p)
    h_bar = np.where(grey, h_sum, np.where(h_gap <= np.pi, h_sum / 2,
                                           np.where(h_sum < two_pi, (h_sum + two_pi) / 2, (h_sum - two_pi) / 2)))
    t = (1 - 0.17 * np.cos(h_bar - np.radians(30)) + 0.24 * np.cos(2 * h_bar)
         + 0.32 * np.cos(3 * h_bar + np.radians(6)) - 0.20 * np.cos(4 * h_bar - np.radians(63)))
    d_theta = np.radians(30) * np.exp(-((np.degrees(h_bar) - 275) / 25) ** 2)
    r_c = 2 * np.sqrt(c_barp ** 7 / (c_barp ** 7 + 25.0 ** 7))
    s_l = 1 + 0.015 * (l_bar - 50) ** 2 / np.sqrt(20 + (l_bar - 50) ** 2)
    s_c = 1 + 0.045 * c_barp
    s_h = 1 + 0.015 * c_barp * t
    r_t = -np.sin(2 * d_theta) * r_c
    return np.sqrt((d_l / s_l) ** 2 + (d_c / s_c) ** 2 + (d_h / s_h) ** 2 + r_t * (d_c / s_c) * (d_h / s_h))


class Ciede2000:
    """Mean CIEDE2000 colour difference between two sRGB images (lower is closer). numpy only."""

    def __call__(self, image, reference) -> float:
        return float(delta_e_2000(srgb_to_lab(image), srgb_to_lab(reference)).mean())


class Lpips:
    """LPIPS perceptual distance (AlexNet, version 0.1). Not run when this was written."""

    def __init__(self, device: str = 'cpu'):
        import lpips
        import torch
        self._torch, self._device = torch, device
        self._net = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval()

    def __call__(self, image, reference) -> float:
        torch = self._torch

        def tensor(x):
            # LPIPS takes channel-first images scaled from 0..1 to -1..1.
            return torch.as_tensor(x, dtype=torch.float32, device=self._device).permute(2, 0, 1)[None] * 2 - 1
        with torch.no_grad():
            return float(self._net(tensor(image), tensor(reference)).item())


class Flip:
    """Mean FLIP error (NVIDIA's flip_evaluator, low dynamic range). Not run when this was written."""

    def __init__(self):
        import flip_evaluator
        import numpy
        self._evaluate, self._numpy = flip_evaluator.evaluate, numpy

    def __call__(self, image, reference) -> float:
        as_float = self._numpy.float32
        return float(self._evaluate(self._numpy.asarray(reference, as_float), self._numpy.asarray(image, as_float),
                                    'LDR')[1])


class CombinedMetrics:
    """An ImageMetrics made of one function per metric. A metric left out is reported as not measured."""

    def __init__(self, *, ciede2000: Optional[Callable] = None, flip: Optional[Callable] = None,
                 lpips: Optional[Callable] = None):
        self._functions = {'ciede2000': ciede2000, 'flip': flip, 'lpips': lpips}

    def distances(self, image, reference) -> Mapping[str, Optional[float]]:
        return {name: (None if function is None else float(function(image, reference)))
                for name, function in self._functions.items()}


class PairMeasureMeter:
    """An EffectMeter built on the labeling code's own pixel measurement.

    The labels were written from ``measure.measure_pair`` and
    ``measured_sheet.measure_fact`` (branch claude/editor-labels-20261115,
    research/jarvisevo_successor/luna_reward_20261110/). A check must read the
    same measure the label was written from, so this adapter calls those two
    functions; they are passed in because that code is not on this branch.

    measure_pair(before, after, space) -> the per-cell measurement
    measure_fact(scope, attribute, measurement) -> a block with 'measurable' and
        a signed 'value' (positive = the attribute went up)
    """

    def __init__(self, measure_pair: Callable, measure_fact: Callable, *, space: str = 'srgb'):
        self._measure_pair, self._measure_fact, self._space = measure_pair, measure_fact, space

    def _measurement(self, untouched, result):
        return self._measure_pair(untouched, result, self._space)

    def measure(self, untouched, result, changes: Sequence[Change]) -> Mapping[str, Optional[float]]:
        measurement = self._measurement(untouched, result)
        out = {}
        for change in changes:
            block = self._measure_fact(dict(change.scope), change.attribute, measurement)
            value = block.get('value') if block.get('measurable') else None
            # Signed so that positive means "the way the person's edit went".
            out[change.id] = None if value is None else change.direction * float(value)
        return out

    def whole_change(self, untouched, result) -> Mapping[str, Optional[float]]:
        whole = self._measurement(untouched, result).get('whole') or {}

        def size(*keys):
            values = [abs(whole[key]) for key in keys if whole.get(key) is not None]
            return max(values) if values else None
        # A cast shows on either colour axis, so the larger of the two shifts is its size.
        return {'dL': size('dL'), 'cast': size('da', 'db'), 'chroma': size('chroma_rel'),
                'contrast': size('contrast_rel')}


class CwupidQuality:
    """A QualityScorer that combines frozen Cwupid's outputs into the adopted quality parts.

    reward.quality_score (DECIDED "for now", 18 Nov): the quality gain is the
    plain mean of two parts, each the plain mean of its own Cwupid outputs after
    standardizing: the Aesthetic Appeal composite (AVA, PARA aesthetic, TAD66K,
    z-scored against the photography reference) and PARA look (PARA aesthetic,
    colour, light and quality, each divided by its spread over the SFT originals).
    Which outputs make each part is read from the settings file.

    outputs(image) -> {output name: raw Cwupid score}. The caller supplies it;
        no Cwupid model is loaded here.
    standardize: {part: {output: (centre, spread)}}; a part's score is the mean of
        (raw - centre) / spread. The constants are the caller's (the photography
        reference, and SCALES.json of the 18 Nov scoring); none is written here.
    """

    def __init__(self, outputs: Callable[[Any], Mapping[str, float]],
                 standardize: Mapping[str, Mapping[str, Sequence[float]]], settings: Settings):
        self._outputs, self._standardize = outputs, standardize
        self._part_outputs = settings.get('quality.part_outputs')
        for part, names in self._part_outputs.items():
            missing = [name for name in names if name not in (standardize.get(part) or {})]
            if missing:
                raise ValueError('no standardizing constants for %s in quality part %s' % (', '.join(missing), part))

    def parts(self, image) -> Mapping[str, Optional[float]]:
        raw = self._outputs(image)
        out = {}
        for part, names in self._part_outputs.items():
            if any(raw.get(name) is None for name in names):
                out[part] = None
                continue
            scores = [(raw[name] - self._standardize[part][name][0]) / self._standardize[part][name][1]
                      for name in names]
            out[part] = sum(scores) / len(scores)
        return out


class CallableJudge:
    """A Judge that calls a function (untouched, result, request) -> level 1 to 5, or None.

    The function is the caller's: H1b is not loaded here. It must be given the
    untouched photo, the result and the request only (plan section 1).
    """

    def __init__(self, function: Callable[[Any, Any, str], Optional[float]]):
        self._function = function

    def grade(self, untouched, result, request: str) -> Optional[float]:
        value = self._function(untouched, result, request)
        return None if value is None else float(value)
