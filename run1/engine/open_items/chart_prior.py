"""Chart prior for the pointwise colour tools: Lightroom's JPEG-path colour map for any slider setting, built from the
single-setting chart LUTs of charts.py (XC batch).

delta(setting) = sum over sliders of the measured change at that slider value (linear interpolation between the
measured levels -100/-50/0/50/100, or -100..100 in 25-steps for Vibrance/Saturation), as a 25^3 sRGB delta LUT relative
to the no-op chart. Grading wheels interpolate around the measured hue circle (30-degree steps) and in saturation
(0/50/100); WB interpolates bilinearly on the (dmired, dtint) grid. Grading balance/blending and slider interactions
are left to the learned correction (fit_point_ops.py).
"""
import math
import numpy as np

COLOURS = ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')
HSL_KEYS = [f'{p}Adjustment{c}' for p in ('Hue', 'Saturation', 'Luminance') for c in COLOURS]
WHEELS = {'Shadow': ('SplitToningShadowHue', 'SplitToningShadowSaturation'), 'Midtone': ('ColorGradeMidtoneHue', 'ColorGradeMidtoneSat'),
          'Highlight': ('SplitToningHighlightHue', 'SplitToningHighlightSaturation'), 'Global': ('ColorGradeGlobalHue', 'ColorGradeGlobalSat')}
CALIB = ['ShadowTint', 'RedHue', 'RedSaturation', 'GreenHue', 'GreenSaturation', 'BlueHue', 'BlueSaturation']
MIXER = [f'GrayMixer{c}' for c in COLOURS]


class ChartPrior:
    def __init__(self, luts):
        self.L = luts; self.noop = luts[('noop', 'noop')]
        self.D = {k: v - self.noop for k, v in luts.items()}

    def _slider(self, fam, name, v, levels=(-100, -50, 50, 100), base=None):
        """Delta of one slider at value v, linear between measured levels and 0 (no change)."""
        if not v: return 0
        D = (lambda k: self.L[(fam, k)] - base) if base is not None else (lambda k: self.D[(fam, k)])
        lv = sorted(set(levels) | {0}); v = float(np.clip(v, lv[0], lv[-1]))
        i = max(j for j in range(len(lv) - 1) if lv[j] <= v); a, b = lv[i], lv[i + 1]; t = (v - a) / (b - a)
        da = 0 if a == 0 else D(f'{name}={a}'); db = 0 if b == 0 else D(f'{name}={b}')
        return (1 - t) * da + t * db

    def delta(self, fam, s):
        g = lambda k, d=0.0: float(s.get(k) or d)
        if fam in ('vibsat', 'vibrance', 'saturation'):
            lv = (-100, -75, -50, -25, 25, 50, 75, 100)
            return self._slider('vibrance', 'Vibrance', g('Vibrance'), lv) + self._slider('saturation', 'Saturation', g('Saturation'), lv) + 0 * self.noop
        if fam == 'hsl':
            return sum(self._slider('hsl', k, g(k)) for k in HSL_KEYS) + 0 * self.noop
        if fam == 'calib':
            return sum(self._slider('calib', k, g(k)) for k in CALIB) + 0 * self.noop
        if fam == 'bw':
            base = self.L[('bw', 'base')]
            return (base - self.noop) + sum(self._slider('bw', k, g(k), base=base) for k in MIXER)
        if fam == 'grade':
            out = 0 * self.noop
            for w, (hk, sk) in WHEELS.items():
                sat = g(sk)
                if sat > 0:
                    h = g(hk) % 360; i0 = int(h // 30) % 12; i1 = (i0 + 1) % 12; t = (h - 30 * (h // 30)) / 30
                    at = lambda sv: (1 - t) * self.D[('grade', f'{w}:{i0 * 30}:{sv}')] + t * self.D[('grade', f'{w}:{i1 * 30}:{sv}')]
                    out = out + (at(50) * min(sat, 50) / 50 if sat <= 50 else at(50) + (at(100) - at(50)) * (min(sat, 100) - 50) / 50)
                out = out + self._slider('grade', f'ColorGrade{w}Lum', g(f'ColorGrade{w}Lum'))
            return out
        if fam == 'wb':
            dm, dt = float(np.clip(g('dmired'), -60, 60)), float(np.clip(g('dtint'), -20, 20))
            base = self.L[('wb', '0:0')]
            ms, ts = [-60, -30, 0, 30, 60], [-20, 0, 20]
            def at(m, t):
                return (self.L[('wb', f'{m}:{t}')] - base) if (m, t) != (0, 0) else 0 * base
            i = min(max(j for j in range(4) if ms[j] <= dm), 3); a = (dm - ms[i]) / 30
            k = min(max(j for j in range(2) if ts[j] <= dt), 1); b = (dt - ts[k]) / 20
            return ((1 - a) * (1 - b) * at(ms[i], ts[k]) + a * (1 - b) * at(ms[i + 1], ts[k]) +
                    (1 - a) * b * at(ms[i], ts[k + 1]) + a * b * at(ms[i + 1], ts[k + 1]))
        raise KeyError(fam)


def apply_delta(rgb01, dlut):
    """Trilinear lookup of a 25^3 delta LUT at float sRGB colours (N, 3) in [0, 1]."""
    n = dlut.shape[0]; f = np.clip(rgb01, 0, 1) * (n - 1); i0 = np.clip(np.floor(f).astype(int), 0, n - 2); t = f - i0
    out = np.zeros_like(rgb01, dtype=np.float64)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (t[:, 0] if dr else 1 - t[:, 0]) * (t[:, 1] if dg else 1 - t[:, 1]) * (t[:, 2] if db else 1 - t[:, 2])
                out += w[:, None] * dlut[i0[:, 0] + dr, i0[:, 1] + dg, i0[:, 2] + db]
    return out


def setting_from_params(fam, p):
    """Inverse of fit_point_ops.params for the prior (normalised slider vector -> setting dict)."""
    p = [float(v) for v in p]
    if fam == 'vibsat': return {'Vibrance': p[0] * 100, 'Saturation': p[1] * 100}
    if fam == 'hsl': return {k: v * 100 for k, v in zip(HSL_KEYS, p)}
    if fam == 'calib': return {k: v * 100 for k, v in zip(CALIB, p)}
    if fam == 'bw': return {k: v * 100 for k, v in zip(MIXER, p)}
    if fam == 'wb': return {'dmired': p[0] * 50, 'dtint': p[1] * 25}
    if fam == 'grade':
        s = {}
        for i, (w, (hk, sk)) in enumerate(WHEELS.items()):
            c, d = p[2 * i], p[2 * i + 1]; s[sk] = math.hypot(c, d) * 100; s[hk] = math.degrees(math.atan2(d, c)) % 360
        for i, w in enumerate(WHEELS): s[f'ColorGrade{w}Lum'] = p[8 + i] * 100
        s['SplitToningBalance'] = p[12] * 100; s['ColorGradeBlending'] = p[13] * 100
        return s
    raise KeyError(fam)
