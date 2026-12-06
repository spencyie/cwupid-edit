"""Versioned, deterministic haze removal with neutral atmospheric scattering.

Independent DCP/guided-filter math (He/Sun/Tang 2009/2010). No learned image
synthesis, vendor code, or vendor slider calibration. See SOURCES.md.
apply(rgb_float01, strength, mask=None): positive removes, negative adds haze.
"""
import cv2
import numpy as np
from .operators import decode, encode, guided, _input

VERSION = 'algorithmic-dehaze/20261022-neutral-scattering-v1'
# PLACEHOLDER engineering choices under ALGORITHMIC_TOOL_DIRECTION_20261022
# items 1–4; selected on the first 12 development photos, never Adobe constants.
# Neutral airlight deliberately avoids the false cyan/magenta casts observed in
# the automatic colored-airlight trials. Colored haze is not fully corrected.
AIRLIGHT = (1., 1., 1.)


def apply(rgb_float01, strength, mask=None):
    original = _input(rgb_float01)
    strength = float(strength)
    if not np.isfinite(strength) or not -100 <= strength <= 100:
        raise ValueError('strength must be finite and within [-100,100]')
    if mask is not None:
        mask = np.asarray(mask, np.float32)
        if mask.shape != original.shape[:2] or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
            raise ValueError('mask must match HxW and be finite in [0,1]')
    if strength == 0 or (mask is not None and not mask.any()):
        return original.copy()
    image = decode(original)
    h,w = image.shape[:2]
    scale = min(1., 256/max(h,w))
    small = cv2.resize(image, (max(1,round(w*scale)),max(1,round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else image
    radius = max(1,round(.015625*max(small.shape[:2])))
    dark = cv2.erode(small.min(-1), np.ones((2*radius+1,)*2,np.uint8), borderType=cv2.BORDER_REFLECT_101)
    guide = small @ np.float32([.2126,.7152,.0722])
    transmission = guided(guide, np.clip(1-dark,.08,1), max(2,round(.04*max(small.shape[:2]))), 1e-3)
    if scale < 1:
        transmission = cv2.resize(transmission,(w,h),interpolation=cv2.INTER_LINEAR)
    transmission = np.clip(guided(image @ np.float32([.2126,.7152,.0722]), transmission, max(1,round(.0078125*max(h,w))), 1e-4),.08,1)
    if strength > 0:
        # Smooth scene confidence keeps a spatially constant patch unchanged,
        # rather than interpreting an unidentifiable gray patch as dense fog.
        low = cv2.GaussianBlur(guide,(0,0),max(1.,.02*max(guide.shape)),borderType=cv2.BORDER_REFLECT_101)
        variance = float(np.var(low,dtype=np.float64))
        confidence = variance/(variance+.01**2)
        u = (1-(1-strength/100)**1.5)*confidence
        t = np.maximum(1-.98*u*(1-transmission),.08)
        bound = ((1-image)/np.maximum(1-.03*image,1e-6)).max(-1)
        t = np.maximum(t,bound)
        recovered = (image-1)/t[...,None]+1
    else:
        u = -strength/100
        t = 1-.72*u*(.25+.75*(1-transmission))
        recovered = image*t[...,None]+(1-t[...,None])
    out = np.clip(encode(recovered),0,1).astype(np.float32)
    if strength > 0 and np.ptp(original,axis=(0,1)).max() == 0:
        out = original.copy()
    if mask is not None:
        m = mask[...,None]
        blended = original + m*(out-original)
        out = np.where(m == 0,original,np.where(m == 1,out,blended))
    return out
