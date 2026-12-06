"""Bounded headroom-normalized area projection, two explicit upsamplers.

At aligned integer area factors, nearest-cell correction changes a cell mean
in one step when unmasked and feasible. Noninteger overlap, masks and bilinear
mapping retain a fixed iteration cap; actual residual error is always reported.
"""
import hashlib
from pathlib import Path
import cv2
import numpy as np

VERSION='bounded-headroom-area-projection/20261022-v2'
MAX_ITERATIONS=16
TOLERANCE_RGB=1e-5


def project(base,initial,canonical_before,canonical_edited,mask=None,interpolation='nearest'):
    can_shape=canonical_before.shape[:2];shape=base.shape[:2]
    reduce=lambda value:cv2.resize(value,(can_shape[1],can_shape[0]),interpolation=cv2.INTER_AREA)
    method={'nearest':cv2.INTER_NEAREST,'linear':cv2.INTER_LINEAR}[interpolation]
    enlarge=lambda value:cv2.resize(value,(shape[1],shape[0]),interpolation=method)
    weight=None if mask is None else np.asarray(mask,np.float32)
    coverage=None if weight is None else reduce(weight)
    target=canonical_edited if weight is None else canonical_before+coverage[...,None]*(canonical_edited-canonical_before)
    output=initial.copy();trace=[]
    for iteration in range(MAX_ITERATIONS+1):
        current=reduce(output);error=target-current;maximum=float(np.abs(error).max())
        trace.append({'iteration':iteration,'mean_error_codes':float(np.abs(error).mean()*255),'max_error_codes':maximum*255})
        if maximum<=TOLERANCE_RGB or iteration==MAX_ITERATIONS:break
        negative=current if weight is None else reduce(output*weight[...,None])
        positive=1-current if weight is None else coverage[...,None]-negative
        headroom=np.where(error>=0,positive,negative)
        ratio=np.clip(error/np.maximum(headroom,1e-8),-1,1)
        lifted=enlarge(ratio)
        correction=np.where(lifted>=0,lifted*(1-output),lifted*output)
        if weight is not None:correction*=weight[...,None]
        output=np.clip(output+correction,0,1)
        if weight is not None:output=np.where((weight==0)[...,None],base,output)
    receipt={'version':VERSION,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'upsampler':interpolation,'iteration_cap':MAX_ITERATIONS,'tolerance_rgb':TOLERANCE_RGB,'iterations':len(trace)-1,'converged':trace[-1]['max_error_codes']<=TOLERANCE_RGB*255,'trace':trace,'unresolved_mean_codes':trace[-1]['mean_error_codes'],'unresolved_max_codes':trace[-1]['max_error_codes'],'mask_constraint':'corrections restricted to target mask; zero pixels exactly protected; target uses area mask coverage'}
    return output.astype(np.float32),receipt
