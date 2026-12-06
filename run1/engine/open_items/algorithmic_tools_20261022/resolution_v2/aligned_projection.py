"""Headroom projection with separate signs and a normalized area-adjoint lift.

The lift uses exact overlap of each native pixel with canonical pixel cells.
It avoids floor-coordinate nearest ambiguity and never mixes signed ratios
before choosing native headroom. Integer aligned cells have the one-step mean
property; noninteger overlap and masks still have explicit bounded residuals.
"""
import hashlib
from pathlib import Path
import cv2
import numpy as np

VERSION='bounded-area-adjoint-headroom/20261022-v2'
MAX_ITERATIONS=16
TOLERANCE_RGB=1e-5


class AreaAdjointLift:
    def __init__(self,canonical_shape,native_shape):
        self.axes=[]
        for canonical,native in zip(canonical_shape,native_shape):
            if native<canonical:raise ValueError('area adjoint requires an equal or larger output grid')
            index=np.arange(native,dtype=np.float64)
            left=np.minimum((index*canonical/native).astype(np.int64),canonical-1)
            right=np.minimum(left+1,canonical-1)
            weight=np.clip(index+1-(left+1)*native/canonical,0,1).astype(np.float32)
            self.axes.append((left,right,weight))

    def __call__(self,values):
        yl,yr,yw=self.axes[0];xl,xr,xw=self.axes[1]
        xweight=xw.reshape((1,len(xw))+(1,)*(values.ndim-2))
        yweight=yw.reshape((len(yw),1)+(1,)*(values.ndim-2))
        horizontal=values[:,xl]*(1-xweight)+values[:,xr]*xweight
        return horizontal[yl]*(1-yweight)+horizontal[yr]*yweight


def project(base,initial,canonical_before,canonical_edited,mask=None,interpolation='aligned'):
    can_shape=canonical_before.shape[:2];shape=base.shape[:2]
    reduce=lambda value:cv2.resize(value,(can_shape[1],can_shape[0]),interpolation=cv2.INTER_AREA)
    if interpolation=='aligned':enlarge=AreaAdjointLift(can_shape,shape)
    elif interpolation=='linear':enlarge=lambda value:cv2.resize(value,(shape[1],shape[0]),interpolation=cv2.INTER_LINEAR)
    else:raise ValueError('unknown projection lift')
    weight=None if mask is None else np.asarray(mask,np.float32)
    coverage=None if weight is None else reduce(weight)
    target=canonical_edited if weight is None else canonical_before+coverage[...,None]*(canonical_edited-canonical_before)
    output=initial.copy();trace=[]
    for iteration in range(MAX_ITERATIONS+1):
        current=reduce(output);error=target-current;maximum=float(np.abs(error).max())
        trace.append({'iteration':iteration,'mean_error_codes':float(np.abs(error).mean()*255),'max_error_codes':maximum*255,'mse':float(np.mean(error.astype(np.float64)**2))})
        if maximum<=TOLERANCE_RGB or iteration==MAX_ITERATIONS:break
        negative=current if weight is None else reduce(output*weight[...,None])
        positive=1-current if weight is None else coverage[...,None]-negative
        pos_ratio=np.clip(np.maximum(error,0)/np.maximum(positive,1e-8),0,1)
        neg_ratio=np.clip(np.maximum(-error,0)/np.maximum(negative,1e-8),0,1)
        correction=enlarge(pos_ratio)*(1-output)-enlarge(neg_ratio)*output
        if weight is not None:correction*=weight[...,None]
        output=np.clip(output+correction,0,1)
        if weight is not None:output=np.where((weight==0)[...,None],base,output)
    receipt={'version':VERSION,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'upsampler':interpolation,'separate_sign_headroom':True,'iteration_cap':MAX_ITERATIONS,'tolerance_rgb':TOLERANCE_RGB,'iterations':len(trace)-1,'converged':trace[-1]['max_error_codes']<=TOLERANCE_RGB*255,'trace':trace,'unresolved_mean_codes':trace[-1]['mean_error_codes'],'unresolved_max_codes':trace[-1]['max_error_codes'],'mse_nonincreasing':all(b['mse']<=a['mse']+1e-12 for a,b in zip(trace,trace[1:])),'mask_constraint':'corrections restricted to target mask; zero pixels exactly protected; target uses area mask coverage'}
    return output.astype(np.float32),receipt
