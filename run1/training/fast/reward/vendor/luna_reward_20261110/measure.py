"""measure.py - pixel measurements for the render-measured fact sheet (fs-meas-v1). numpy only.

Proposal-stage build (LUNA_LABELING_DESIGN_20261110.md section 3.1 step 3; measures from
LUNA_FACT_SHEET_QUALIFICATION_DESIGN_20261017.md section 2.2). Nothing here is adopted.

Input: two float images of the same size, values 0..1 in the encoding of the source JPEG (the
renderer does no colour management, so its output keeps the source's primaries and the sRGB
transfer curve). `space` names the primaries: 'display_p3' or 'srgb'. Both are converted to
CIELAB with a D65 white. No photo is read or written here; the caller supplies arrays.

Output: plain numbers per cell (whole image, tone zone, hue band, region). No threshold is
applied here except the ones that define a cell (chromatic pixels, flat and edge pixels, zone
percentiles, hue-band limits, ring geometry); every such constant is a PLACEHOLDER and is
listed in CONSTANTS. Visibility bounds and tiers live in measured_sheet.py.
"""
from __future__ import annotations

import numpy as np

MEASURE_VERSION = 'meas-v1'

# PLACEHOLDER constants. LD = fact-sheet design 2.2 where it gives a value; the rest are this file's.
CHROMA_MIN = 10.0          # LD 2.2: chromatic pixels have before C* > 10
HUE_AFTER_MIN = 2.0        # a hue is read only where the after pixel still has C* above this
BLUR_SIGMA = 1.0           # LD 2.2: sigma = 1 px blur before measuring
FINE_SIGMAS = (1.0, 2.0)   # LD 2.2: fine local contrast, band between sigma 1 and 2 px
MEDIUM_SIGMAS = (8.0, 16.0)  # LD 2.2: medium local contrast, band between sigma 8 and 16 px
MEDIUM_FACTOR = 4          # the medium band is computed on a 4x box-reduced lightness (sigma 2 and 4 there)
FLAT_PERCENTILE = 30.0     # flat pixels: before gradient at or below this percentile
EDGE_PERCENTILE = 80.0     # edge pixels: before gradient at or above this percentile
LOCAL_FLOOR = 0.25         # L* units: floor of the denominator of a relative local-contrast change
CHROMA_REL_FLOOR = 2.0     # C* units: below this mean chroma a relative chroma change is not read
RANGE_FLOOR = 5.0          # L* units: floor of the p95 - p5 range in a relative contrast change
RING_OUTER, RING_CENTRE = 0.75, 0.35   # vignette: normalised radius of the outer ring and of the centre
REGION_HARD = 0.5          # a region's percentiles use pixels whose mask is above this
# Tone zones as percentile ranges of the before L* (LD 2.2 has three: <p25, p25-p75, >p75).
ZONES = {'blacks': (0, 10), 'shadows': (0, 25), 'darks': (25, 50), 'midtones': (25, 75),
         'lights': (50, 75), 'highlights': (75, 100), 'whites': (90, 100)}
# Hue bands: lower limit (degrees, 0 = red, 120 = green, 240 = blue) of each of Lightroom's eight colours.
BANDS = (('red', 330.0), ('orange', 15.0), ('yellow', 45.0), ('green', 90.0), ('aqua', 150.0),
         ('blue', 210.0), ('purple', 255.0), ('magenta', 285.0))
BAND_MIN_SHARE = 0.005     # a band below this share of the frame is not measured at all
CONSTANTS = {k: v for k, v in list(globals().items()) if k.isupper() and k != 'CONSTANTS'}

_SRGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]])
_P3_2XYZ = np.array([[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869],
                     [0.0, 0.0451134, 1.0439444]])
_TO_XYZ = {'srgb': _SRGB2XYZ, 'display_p3': _P3_2XYZ}
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])


def to_lab(rgb, space='srgb'):
    """CIELAB (D65) of an encoded RGB array (..., 3) with the sRGB transfer curve."""
    if space not in _TO_XYZ:
        raise ValueError('unknown space ' + repr(space))
    u = np.clip(np.asarray(rgb, np.float64)[..., :3], 0.0, 1.0)
    linear = np.where(u > 0.04045, ((u + 0.055) / 1.055) ** 2.4, u / 12.92)
    xyz = linear @ _TO_XYZ[space].T / _WHITE_D65
    f = np.where(xyz > 216.0 / 24389.0, np.cbrt(xyz), (24389.0 / 27.0 * xyz + 16.0) / 116.0)
    lab = np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)
    return lab.astype(np.float32)


def _blur_axis(x, sigma, axis):
    radius = max(1, int(np.ceil(3.0 * sigma)))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps = (taps / taps.sum()).astype(np.float32)
    pad = [(0, 0)] * x.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(x, pad, mode='reflect' if x.shape[axis] > radius else 'edge')
    out = np.zeros_like(x, dtype=np.float32)
    n = x.shape[axis]
    for i, weight in enumerate(taps):
        index = [slice(None)] * x.ndim
        index[axis] = slice(i, i + n)
        out += weight * padded[tuple(index)]
    return out


def blur(x, sigma):
    """Gaussian blur over the first two axes (reflecting edges)."""
    x = np.asarray(x, np.float32)
    return _blur_axis(_blur_axis(x, sigma, 0), sigma, 1)


def _medium_band(lightness):
    h, w = lightness.shape
    f = MEDIUM_FACTOR
    hh, ww = -(-h // f) * f, -(-w // f) * f
    padded = np.pad(lightness, ((0, hh - h), (0, ww - w)), mode='edge')
    small = padded.reshape(hh // f, f, ww // f, f).mean(axis=(1, 3))
    band = np.abs(blur(small, MEDIUM_SIGMAS[0] / f) - blur(small, MEDIUM_SIGMAS[1] / f))
    return np.repeat(np.repeat(band, f, axis=0), f, axis=1)[:h, :w]


class Prepared:
    """One image's planes: blurred L*, a*, b*, chroma, hue, and the local-contrast amplitude maps."""

    def __init__(self, rgb, space):
        raw = to_lab(rgb, space)
        lab = blur(raw, BLUR_SIGMA)
        self.shape = raw.shape[:2]
        self.L, self.a, self.b = lab[..., 0], lab[..., 1], lab[..., 2]
        self.C = np.hypot(self.a, self.b)
        self._raw = raw

    def __getattr__(self, name):                        # local-contrast maps, made only when a cell asks for them
        raw = self.__dict__.get('_raw')
        if raw is None or name not in ('fine', 'medium', 'hf', 'chf'):
            raise AttributeError(name)
        if name == 'fine':
            value = np.abs(self.L - blur(raw[..., 0], FINE_SIGMAS[1]))
        elif name == 'medium':
            value = _medium_band(raw[..., 0])
        elif name == 'hf':
            value = np.abs(raw[..., 0] - self.L)
        else:
            value = np.hypot(raw[..., 1] - self.a, raw[..., 2] - self.b)
        setattr(self, name, value)
        return value


def hsv_hue(rgb):
    """Hue in degrees (0 = red, 120 = green, 240 = blue) of an encoded RGB array."""
    rgb = np.asarray(rgb, np.float32)[..., :3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = np.where(mx > mn, mx - mn, 1.0)
    hue = np.where(mx == r, ((g - b) / d) % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0))
    return (60.0 * hue) % 360.0


def band_index(hue):
    """Index into BANDS for each hue (degrees)."""
    limits = np.array([lower for _, lower in BANDS[1:]], np.float32)       # orange .. magenta lower limits
    index = np.searchsorted(limits, hue, side='right')                    # 0 = below orange's limit = red
    return np.where(hue >= BANDS[0][1], 0, index)


def _r(value):
    return None if value is None else round(float(value), 4)


class Session:
    """One pair's measurement frame. Masks of every kind (tone zones, hue bands, chromatic, flat and
    edge pixels) come from the reference image, the true before, so that a second measurement
    against a different starting image (an ablation: the program without some of its settings)
    reads the same pixels."""

    def __init__(self, reference, after, space='srgb', masks=None, after_space=None):
        # after_space: the after image's own primaries when they differ from the reference's (a human
        # final exported as sRGB beside a Display P3 original). Each image is read in its own space.
        reference, after = np.asarray(reference), np.asarray(after)
        self.space = space
        self.size_mismatch = reference.shape[:2] != after.shape[:2]
        self.shapes = [int(v) for v in reference.shape[:2]], [int(v) for v in after.shape[:2]]
        if self.size_mismatch:
            return
        self.R, self.A = Prepared(reference, space), Prepared(after, after_space or space)
        R = self.R
        h, w = R.shape
        self.n = R.L.size
        self.chromatic = (R.C > CHROMA_MIN).ravel().astype(np.float32)
        gy, gx = np.gradient(R.L)
        gradient = np.hypot(gx, gy).ravel()
        self.flat = (gradient <= np.percentile(gradient, FLAT_PERCENTILE)).astype(np.float32)
        self.edge = (gradient >= np.percentile(gradient, EDGE_PERCENTILE)).astype(np.float32)
        self.lightness = R.L.ravel()
        self.cuts = {q: float(np.percentile(self.lightness, q)) for q in (10, 25, 50, 75, 90)}
        self.cuts[0], self.cuts[100] = -np.inf, np.inf
        self.band = band_index(hsv_hue(reference).ravel())
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        self.xx, self.yy = xx.ravel() + 0.5, yy.ravel() + 0.5
        radius = np.hypot((xx + 0.5 - w / 2.0) / (w / 2.0), (yy + 0.5 - h / 2.0) / (h / 2.0)).ravel() / np.sqrt(2.0)
        self.outer, self.centre = radius >= RING_OUTER, radius <= RING_CENTRE
        self.masks, self.mask_errors = {}, {}
        for name in sorted(masks or {}):
            m = np.clip(np.asarray(masks[name], np.float32), 0.0, 1.0)
            if m.shape != (h, w):
                self.mask_errors[name] = 'mask shape %s differs from image %s' % (m.shape, (h, w))
            else:
                self.masks[name] = m.ravel()

    def zone_mask(self, name):
        low, high = ZONES[name]
        return ((self.lightness > self.cuts[low]) & (self.lightness <= self.cuts[high])).astype(np.float32)

    def measure(self, before=None, region_zones=(), scopes=('whole', 'zones', 'bands', 'regions'), only=None):
        """Measure the after image against `before` (default: the reference). JSON-serialisable.

        only: optional {'zones': [...], 'bands': [...], 'regions': [...]} to measure just those cells.
        """
        out = {'measure_version': MEASURE_VERSION, 'space': self.space, 'shape': self.shapes[0],
               'size_mismatch': self.size_mismatch}
        if self.size_mismatch:
            out['after_shape'] = self.shapes[1]
            return out
        if before is None:
            B = self.R
        else:
            before = np.asarray(before)
            if before.shape[:2] != self.R.shape:
                out.update(size_mismatch=True, after_shape=[int(v) for v in before.shape[:2]])
                return out
            B = Prepared(before, self.space)
        p = _Pair(self, B)
        only = only or {}
        wanted = lambda scope, name: scope not in only or name in only[scope]
        if 'whole' in scopes:
            whole = p.cell(None, full=True)
            whole['vignette'] = _r(float(p.dL[self.outer].mean()) - float(p.dL[self.centre].mean()))
            out['whole'] = whole
        if 'zones' in scopes:
            out['zones'] = {}
            for name in ZONES:
                if wanted('zones', name):
                    mask = self.zone_mask(name)
                    out['zones'][name] = {'in': p.cell(mask), 'rest': p.cell(1.0 - mask)}
        if 'bands' in scopes:
            out['bands'] = {}
            for i, (name, _) in enumerate(BANDS):
                if not wanted('bands', name):
                    continue
                mask = (self.band == i).astype(np.float32) * self.chromatic
                share = float(mask.sum()) / self.n
                entry = {'share': _r(share)}
                if share >= BAND_MIN_SHARE:
                    entry.update({'in': p.cell(mask), 'rest': p.cell(1.0 - mask)})
                out['bands'][name] = entry
        if 'regions' in scopes and (self.masks or self.mask_errors):
            out['regions'] = {name: {'error': error} for name, error in self.mask_errors.items()}
            outside_all = np.ones(self.n, np.float32)
            h, w = self.R.shape
            for name, m in self.masks.items():
                outside_all *= 1.0 - m
                if not wanted('regions', name):
                    continue
                area = float(m.mean())
                entry = {'area': _r(area)}
                if area > 0:
                    entry['centroid'] = [_r(float(np.dot(self.xx, m)) / (area * self.n) / w),
                                         _r(float(np.dot(self.yy, m)) / (area * self.n) / h)]
                entry['in'], entry['out'] = p.cell(m, full=True), p.cell(1.0 - m, full=True)
                zones = sorted({z for r, z in region_zones if r == name and z in ZONES})
                if zones:
                    entry['zones'] = {z: {'in': p.cell(m * self.zone_mask(z)), 'out': p.cell((1.0 - m) * self.zone_mask(z))}
                                      for z in zones}
                out['regions'][name] = entry
            if not only:
                rest = p.cell(outside_all)
                out['outside_regions'] = {'share': rest.get('share'), 'delta_e': rest.get('delta_e'),
                                          'dL': rest.get('dL'), 'da': rest.get('da'), 'db': rest.get('db')}
        return out


class _Planes:
    """prepared['L'] and so on, flattened; a local-contrast map is computed on first use."""

    def __init__(self, prepared):
        self.prepared = prepared

    def __getitem__(self, name):
        return getattr(self.prepared, name).ravel()


class _Pair:
    """Differences between one starting image and the session's after image."""

    def __init__(self, session, B):
        self.s = session
        A = session.A
        self.n = session.n
        self.dL, self.da, self.db = (A.L - B.L).ravel(), (A.a - B.a).ravel(), (A.b - B.b).ravel()
        self.dE = np.sqrt(self.dL ** 2 + self.da ** 2 + self.db ** 2)
        dh = (np.arctan2(A.b, A.a) - np.arctan2(B.b, B.a)).ravel()
        self.hue_weight = session.chromatic * B.C.ravel() * (A.C.ravel() > HUE_AFTER_MIN)
        self.sin_dh, self.cos_dh = np.sin(dh), np.cos(dh)
        self.B = B

    def cell(self, weight=None, full=False):
        """Numbers for one weighted set of pixels. weight: None (all), or a flat float array 0..1."""
        s = self.s
        w = np.ones(self.n, np.float32) if weight is None else np.asarray(weight, np.float32).ravel()
        total = float(w.sum())
        out = {'share': _r(total / self.n)}
        if total < 1.0:
            return out
        mean = lambda x: float(np.dot(x, w)) / total
        before, after = _Planes(self.B), _Planes(s.A)
        out.update(dL=_r(mean(self.dL)), da=_r(mean(self.da)), db=_r(mean(self.db)), delta_e=_r(mean(self.dE)),
                   chroma_before_mean=_r(mean(before['C'])), chroma_after_mean=_r(mean(after['C'])),
                   a_after=_r(mean(after['a'])), b_after=_r(mean(after['b'])))
        wc = w * s.chromatic
        tc = float(wc.sum())
        out['chroma_share'] = _r(tc / self.n)
        if tc >= 1.0:
            start = float(np.dot(before['C'], wc)) / tc
            if start >= CHROMA_REL_FLOOR:
                out['chroma_rel'] = _r((float(np.dot(after['C'], wc)) / tc - start) / start)
        wh = w * self.hue_weight
        if float(wh.sum()) > 0:
            out['dh'] = _r(np.degrees(np.arctan2(float(np.dot(self.sin_dh, wh)), float(np.dot(self.cos_dh, wh)))))
        if not full:
            return out
        hard = w > REGION_HARD
        if int(hard.sum()) >= 100:
            pb = np.percentile(before['L'][hard], (1, 5, 95, 99))
            pa = np.percentile(after['L'][hard], (1, 5, 95, 99))
            spread = max(float(pb[2] - pb[1]), RANGE_FLOOR)
            out.update(contrast_rel=_r((float(pa[2] - pa[1]) - float(pb[2] - pb[1])) / spread),
                       range_before=_r(pb[2] - pb[1]), black_dL=_r(pa[0] - pb[0]), white_dL=_r(pa[3] - pb[3]))
        for name, plane, mask in (('fine', 'fine', None), ('medium', 'medium', None), ('hf_edge', 'hf', s.edge),
                                  ('hf_flat', 'hf', s.flat), ('chf_flat', 'chf', s.flat)):
            ww = w if mask is None else w * mask
            t = float(ww.sum())
            if t < 1.0:
                continue
            start = float(np.dot(before[plane], ww)) / t
            end = float(np.dot(after[plane], ww)) / t
            out[name + '_before'] = _r(start)
            out[name + '_rel'] = _r((end - start) / max(start, LOCAL_FLOOR))
        return out


def measure_pair(before, after, space='srgb', masks=None, region_zones=(), scopes=('whole', 'zones', 'bands', 'regions')):
    """Measure after against before (one pair, no ablations). Returns a JSON-serialisable dict.

    masks: {region name: float array 0..1 of the image's height and width} (optional).
    region_zones: (region name, zone name) pairs whose intersection is also wanted.
    """
    return Session(before, after, space, masks).measure(None, region_zones, scopes)
