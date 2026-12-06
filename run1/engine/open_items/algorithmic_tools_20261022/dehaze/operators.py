"""Deterministic physical haze operators with versioned, non-Lightroom semantics.

Independent implementations of the scattering/DCP/guided-filter equations,
plus a simplified haze-line prior. No third-party implementation is vendored.
Sources: He/Sun/Tang CVPR2009, ECCV2010; Berman/Treibitz/Avidan CVPR2016.
The latter trial omits the paper's airlight estimator and sparse regularizer.
See ALGORITHMIC_TOOL_DIRECTION_20261022.md items 1–4 for purpose and limits.
"""
from dataclasses import dataclass
import cv2
import numpy as np

VERSION = 'physical-haze/20261022-v1'
YW = np.float32([.2126, .7152, .0722])  # Linear-sRGB luminance coefficients.
# PLACEHOLDER engineering choices for functional trials, not Lightroom constants.
# Spatial fractions scale with image size; transmission/visibility limits bound
# noise amplification. The trial manifest records each candidate explicitly.
VARIANTS = {
    'linear_dcp': dict(linear=True, protected=False, multiscale=False, nonlocal_mix=0.),
    'encoded_dcp': dict(linear=False, protected=False, multiscale=False, nonlocal_mix=0.),
    'linear_protected': dict(linear=True, protected=True, multiscale=False, nonlocal_mix=0.),
    'linear_multiscale': dict(linear=True, protected=True, multiscale=True, nonlocal_mix=0.),
    'haze_lines': dict(linear=True, protected=True, multiscale=False, nonlocal_mix=1.),
    'hybrid': dict(linear=True, protected=True, multiscale=True, nonlocal_mix=.35),
}


def _input(rgb):
    x = np.asarray(rgb)
    if x.ndim != 3 or x.shape[-1] != 3 or min(x.shape[:2]) < 1:
        raise ValueError('Expected a nonempty HxWx3 RGB image')
    if not np.isfinite(x).all() or np.min(x) < 0 or np.max(x) > 1:
        raise ValueError('Expected finite RGB in [0,1]')
    return x


def decode(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def encode(x):
    x = np.maximum(np.asarray(x, np.float32), 0)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def guided(guide, signal, radius, eps):
    """Scalar guided filter from local linear regression, with reflected edges."""
    guide = np.asarray(guide, np.float32); signal = np.asarray(signal, np.float32)
    box = lambda x: cv2.boxFilter(x, -1, (2 * radius + 1,) * 2, borderType=cv2.BORDER_REFLECT_101)
    mi, mp = box(guide), box(signal)
    a = (box(guide * signal) - mi * mp) / (box(guide * guide) - mi * mi + eps)
    return box(a) * guide + box(mp - a * mi)


def airlight(image, dark):
    """Continuous soft weighting avoids a hard top-N membership switch."""
    weight = np.exp((dark.astype(np.float64) - float(dark.max())) * 48.)
    A = np.sum(image * weight[..., None], axis=(0, 1)) / weight.sum()
    return np.maximum(A, .02).astype(np.float32)


def _haze_line_transmission(image, A, fallback):
    """Simplified non-local radius prior; not the complete published method."""
    from scipy.spatial import cKDTree
    n = 256; k = np.arange(n); z = 1 - 2 * (k + .5) / n
    theta = k * (np.pi * (3 - np.sqrt(5)))
    sphere = np.column_stack([np.sqrt(1-z*z)*np.cos(theta), np.sqrt(1-z*z)*np.sin(theta), z])
    vec = image.reshape(-1, 3) - A; radius = np.linalg.norm(vec, axis=1)
    direction = vec / np.maximum(radius[:, None], 1e-6)
    _, groups = cKDTree(sphere).query(direction, workers=1)
    raw = np.ones(len(radius), np.float32); confidence = np.zeros(len(radius), np.float32)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group); rs = radius[idx]
        if len(idx) < 8: continue
        far = max(float(np.percentile(rs, 98)), .02)
        raw[idx] = np.clip(rs / far, .08, 1)
        confidence[idx] = len(idx) / (len(idx) + 20.)
    raw = raw.reshape(fallback.shape); confidence = confidence.reshape(fallback.shape)
    return confidence * raw + (1 - confidence) * fallback


@dataclass
class Analysis:
    rgb: np.ndarray
    image: np.ndarray
    A: np.ndarray
    transmission: np.ndarray
    linear: bool
    protected: bool
    variant: str

    def apply(self, strength, mask=None):
        strength = float(strength)
        if not np.isfinite(strength) or not -100 <= strength <= 100:
            raise ValueError('strength must be finite and within [-100,100]')
        if mask is not None:
            mask = np.asarray(mask, np.float32)
            if mask.shape != self.rgb.shape[:2] or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
                raise ValueError('mask must match HxW and be finite in [0,1]')
        if strength == 0: return self.rgb.copy()
        u = abs(strength) / 100; I, A = self.image, self.A
        if strength > 0:
            t = 1 - .98 * u * (1 - self.transmission)
            t = np.maximum(t, .08)
            if self.protected:
                # Content visibility constraint, independent of the slider:
                # recovered channels remain >=3% of their input radiance.
                bound = np.where(I < A, (A-I) / np.maximum(A-.03*I, 1e-6), 0).max(-1)
                t = np.maximum(t, bound)
            J = (I-A) / t[..., None] + A
        else:
            depth = .25 + .75 * (1-self.transmission)
            t = 1 - .72 * u * depth
            fog = .7*A + .3
            J = I * t[..., None] + fog * (1-t[..., None])
        out = np.clip(encode(J) if self.linear else J, 0, 1).astype(np.float32)
        if mask is not None: out = self.rgb + mask[..., None] * (out-self.rgb)
        return out.astype(np.float32)


def analyze(rgb, variant='linear_protected'):
    original = _input(rgb); x = np.asarray(original, np.float32)
    if variant not in VARIANTS: raise ValueError(f'Unknown variant {variant!r}')
    p = VARIANTS[variant]; I = decode(x) if p['linear'] else x
    h, w = I.shape[:2]; scale = min(1., 256 / max(h, w))
    small = cv2.resize(I, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else I
    r = max(1, round(.015625 * max(small.shape[:2])))
    erode = lambda a, radius: cv2.erode(a, np.ones((2*radius+1,)*2, np.uint8), borderType=cv2.BORDER_REFLECT_101)
    dark = erode(small.min(-1), r); A = airlight(small, dark)
    raw = 1 - erode((small/A).min(-1), r)
    if p['multiscale']: raw = .5*raw + .5*(1-erode((small/A).min(-1), 3*r))
    raw = np.clip(raw, .08, 1)
    if p['nonlocal_mix']:
        other = _haze_line_transmission(small, A, raw)
        raw = (1-p['nonlocal_mix'])*raw + p['nonlocal_mix']*other
    t = guided(small @ YW, raw, max(2, round(.04*max(small.shape[:2]))), 1e-3)
    if scale < 1: t = cv2.resize(t, (w,h), interpolation=cv2.INTER_LINEAR)
    t = np.clip(guided(I @ YW, t, max(1, round(.0078125*max(h,w))), 1e-4), .08, 1)
    return Analysis(original.copy(), I, A, t, p['linear'], p['protected'], variant)


def apply(rgb, strength, variant='linear_protected', mask=None):
    """Physical haze action; positive removes haze, negative adds atmosphere."""
    _input(rgb)
    if not np.isfinite(strength) or not -100 <= strength <= 100:
        raise ValueError('strength must be finite and within [-100,100]')
    if float(strength) == 0 and mask is None: return np.array(rgb, copy=True)
    return analyze(rgb, variant).apply(strength, mask)
