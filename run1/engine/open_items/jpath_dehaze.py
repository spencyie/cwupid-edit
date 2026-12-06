"""A structured JPEG-path Dehaze for positive values (JPATH_PROBE_FINDINGS_20261019.md: Dehaze sections). Exploratory.

What the probes and photos showed:
  - on haze charts, Lightroom follows the dark-channel model J = (I - A) / t + A (t = 1 - w * dark), with the
    bright region as airlight and strength w ~ 0.29 / 0.55 / 0.90 at +25 / +50 / +100;
  - on ordinary photos (dark channel near 0) it still removes a veil whose size tracks the photo's dark floor
    (5th percentile of the min channel, r = 0.98 with a per-photo fitted veil), with a saturation gain about luminance.
Model, in linear sRGB:
  veil   V = k_v * p5(min channel)                 (global; k_v smooth in the slider)
  local  t = 1 - w_v * guided(window-min(Y) / A)   (dark channel on luminance, window 1% of the width)
  J = ((I - V) / (1 - V) - A) / t + A, then chroma about luminance scaled by s_v
Free constants per slider level (k, w, s) are fitted on training photos by `fit`; the 1-D slider interpolation is
linear between fitted levels and 0.
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
YW = np.array([0.2126, 0.7152, 0.0722], np.float32)


def guided(I, p, r, eps):
    import cv2
    m = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1)); mI, mp = m(I), m(p)
    a = (m(I * p) - mI * mp) / (m(I * I) - mI * mI + eps); b = mp - a * mI; return m(a) * I + m(b)


def apply(img01, k, w, s, win=0.01):
    """Float sRGB (H, W, 3) -> dehazed float sRGB with constants (k, w, s)."""
    import cv2
    import recipe_renderer as rr
    I = rr.srgb_dec(np.clip(img01, 0, 1)).astype(np.float32); Wd = I.shape[1]; r = max(1, int(win * Wd))
    V = float(np.clip(k * np.percentile(I.min(-1), 5), 0, 0.5)); J = np.clip((I - V) / (1 - V), 0, None)
    Y = J @ YW; ker = np.ones((2 * r + 1, 2 * r + 1), np.uint8); dk = cv2.erode(Y, ker)
    n = max(1, dk.size // 1000); A = float(np.mean(np.sort(dk.ravel())[-n:])) or 1.0
    dark = guided(Y, cv2.erode(Y / A, ker), r, 1e-3); t = np.maximum(1 - w * dark, 0.05)[..., None]
    J = (J - A) / t + A; Yj = (J @ YW)[..., None]; J = Yj + s * (J - Yj)
    return rr.srgb_enc(np.clip(J, 0, 1)).astype(np.float32)


def fit(pairs, init=(0.5, 0.3, 1.1)):
    """Constants (k, w, s) minimising the mean |error| over [(noop float sRGB, Lightroom float sRGB)] (subsampled)."""
    from scipy.optimize import minimize
    f = lambda q: float(np.mean([np.abs(apply(n, *q) - R).mean() for n, R in pairs]))
    r = minimize(f, init, method='Nelder-Mead', options={'xatol': 0.005, 'fatol': 1e-5, 'maxiter': 120}); return r.x, r.fun * 255
