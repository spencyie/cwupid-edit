"""Inverse ACR3 base tone in linear ProPhoto, preserving the relative middle channel.

Curve data: Adobe DNG SDK, copyright 2006-2023 Adobe Systems Incorporated,
used under vendor/LICENSE.source_code. This vectorized implementation is original.
The transform is independently checked with identity-normalization Lightroom probes.
"""
import json
from pathlib import Path
import numpy as np
_TABLE=np.array(json.loads((Path(__file__).parent/'vendor/acr3_curve.json').read_text())['values'])
_GRID=np.linspace(0,1,len(_TABLE))

def inverse_tone(rgb):
    x=np.clip(np.asarray(rgb,dtype=np.float64),0,1)
    lo=x.min(axis=-1);hi=x.max(axis=-1)
    low=np.interp(lo,_TABLE,_GRID);high=np.interp(hi,_TABLE,_GRID)
    scale=np.divide(high-low,hi-lo,out=np.zeros_like(hi),where=(hi-lo)>1e-12)
    return low[...,None]+(x-lo[...,None])*scale[...,None]
