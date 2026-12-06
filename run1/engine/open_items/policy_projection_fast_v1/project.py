"""Identical operation order; fused float32 C loops, no target/new algorithm."""
import ctypes
from pathlib import Path
import numpy as np,cv2
from algorithmic_tools_20261022.masked_export_v3.layers import errors,MAX_ITERATIONS,TOLERANCE_RGB
from algorithmic_tools_20261022.resolution_v2.aligned_projection import AreaAdjointLift

LIB=None
F=ctypes.POINTER(ctypes.c_float);I=ctypes.POINTER(ctypes.c_int64);N=ctypes.c_int64
def load(library_path):
    global LIB
    LIB=ctypes.CDLL(str(Path(library_path).resolve()))
    LIB.projection_abi_version.argtypes=[];LIB.projection_abi_version.restype=ctypes.c_int
    if LIB.projection_abi_version()!=1:raise ValueError('incompatible precise projection ABI')
    LIB.update.argtypes=[F,F,F,F,F,N,N,N,I,I,F,I,I,F];LIB.update.restype=None
    LIB.blend.argtypes=[F,F,F,F,N];LIB.blend.restype=None
    return project_contribution

def fp(a):return None if a is None else a.ctypes.data_as(F)
def ip(a):return a.ctypes.data_as(I)

def project_contribution(before,initial_candidate,desired_delta,mask,canonical_shape):
    if LIB is None:raise RuntimeError('explicit projection library is not loaded')
    if (before.ndim!=3 or before.shape[-1]!=3 or min(before.shape[:2])<1
            or initial_candidate.shape!=before.shape
            or tuple(desired_delta.shape)!=(*tuple(canonical_shape),3)
            or min(canonical_shape)<1 or any(a>b for a,b in zip(canonical_shape,before.shape[:2]))
            or (mask is not None and mask.shape!=before.shape[:2])):
        raise ValueError('aligned native RGB, canonical delta and mask shapes required')
    if any(a.dtype!=np.float32 or not a.flags.c_contiguous for a in [before,initial_candidate,desired_delta]+([] if mask is None else [mask])):
        raise ValueError('explicit contiguous float32 arrays required')
    reduce=lambda a:cv2.resize(a,(canonical_shape[1],canonical_shape[0]),interpolation=cv2.INTER_AREA)
    weight=np.ones(before.shape[:2],np.float32) if mask is None else mask
    candidate=initial_candidate.copy();before_reduced=reduce(before);target=before_reduced+desired_delta
    lower=reduce(before*(1-weight[...,None]));upper=lower+reduce(weight)[...,None]
    infeasible=target-np.clip(target,lower,upper)
    lift=AreaAdjointLift(canonical_shape,before.shape[:2]);trace=[];output=np.empty_like(before)
    yl,yr,yw=lift.axes[0];xl,xr,xw=lift.axes[1];H,W=before.shape[:2]
    for iteration in range(MAX_ITERATIONS+1):
        LIB.blend(fp(output),fp(before),fp(candidate),fp(mask),H*W)
        current=reduce(output);error=target-current
        trace.append({'iteration':iteration,**errors(error),'mse':float(np.mean(error.astype(np.float64)**2))})
        if trace[-1]['max_codes']<=255*TOLERANCE_RGB or iteration==MAX_ITERATIONS:break
        positive=reduce((1-candidate)*weight[...,None]);negative=reduce(candidate*weight[...,None])
        pos=np.clip(np.maximum(error,0)/np.maximum(positive,1e-8),0,1)
        neg=np.clip(np.maximum(-error,0)/np.maximum(negative,1e-8),0,1)
        LIB.update(fp(candidate),fp(before),fp(mask),fp(pos),fp(neg),H,W,canonical_shape[1],ip(yl),ip(yr),fp(yw),ip(xl),ip(xr),fp(xw))
    return output,{'version':'fused-float32-area-projection/20261023-v1',
        'method':'same area-adjoint sign-separated latent headroom; opacity blended once; fused precise float32 loops',
        'iteration_cap':MAX_ITERATIONS,'tolerance_rgb':TOLERANCE_RGB,'iterations':len(trace)-1,
        'converged':trace[-1]['max_codes']<=255*TOLERANCE_RGB,'trace':trace,
        'unresolved_contribution':{k:trace[-1][k] for k in ('mean_codes','max_codes')},
        'infeasible_target_bound':errors(infeasible),'infeasible_target_fraction':float(np.any(infeasible!=0,axis=-1).mean()),
        'mse_nonincreasing':all(b['mse']<=a['mse']+1e-12 for a,b in zip(trace,trace[1:]))}
