"""Ordered canonical layers with one bounded opacity blend per output layer.

Engineering semantics approved in the overnight owner direction, 23 Oct 2026.
No source image is reanalyzed after exporting it; native detail stays original-
bound. Projection fits a layer's contribution, never inherited export error.
"""
from dataclasses import dataclass,field
import copy
import hashlib,json
from pathlib import Path
import cv2
import numpy as np
from ..resolution_v2.context import rgb_input,mask_input,pixel_sha256,resize_field
from ..resolution_v2.aligned_projection import AreaAdjointLift

VERSION='masked-layer-export/20261023-v3'
MAX_ITERATIONS=16  # PLACEHOLDER bounded export cost; preserve failed trials.
TOLERANCE_RGB=1e-5  # PLACEHOLDER engineering tolerance, not Adobe fidelity.


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def immutable(value):
    value=np.array(value,np.float32,copy=True,order='C');value.setflags(write=False)
    return value


def resize_mask(mask,shape):
    if mask.shape==tuple(shape):return mask.copy()
    method=cv2.INTER_AREA if max(shape)<max(mask.shape) else cv2.INTER_LINEAR
    return np.clip(cv2.resize(mask,(int(shape[1]),int(shape[0])),interpolation=method),0,1).astype(np.float32)


def errors(value):
    return {'mean_codes':float(np.abs(value).mean()*255),'max_codes':float(np.abs(value).max()*255)}


def blend(before,after,mask):
    if mask is None:return after.copy()
    weight=mask[...,None]
    return np.where(weight==0,before,np.where(weight==1,after,before+weight*(after-before))).astype(np.float32)


@dataclass(frozen=True)
class MaskBinding:
    canonical:np.ndarray=field(repr=False)
    native:np.ndarray=field(repr=False)
    source_sha256:str
    canonical_source_sha256:str
    mask_id:str
    provenance:dict

    @classmethod
    def from_native(cls,frame,native_mask,mask_id='target'):
        native=mask_input(native_mask,frame.source_rgb.shape[:2])
        canonical=resize_mask(native,frame.canonical_rgb.shape[:2])
        return cls._make(frame,canonical,native,mask_id,{'origin':'original-native mask; canonical derived once','canonical_rule':'area down; bilinear up; no minimum short side'})

    @classmethod
    def from_canonical(cls,frame,canonical_mask,mask_id='target'):
        canonical=mask_input(canonical_mask,frame.canonical_rgb.shape[:2])
        native=resize_mask(canonical,frame.source_rgb.shape[:2])
        return cls._make(frame,canonical,native,mask_id,{'origin':'canonical-authoritative mask; native derived once','native_rule':'area down; bilinear up; source aspect retained','qualification':'native reconstruction of canonical mask, not a recovered original native raster'})

    @classmethod
    def from_pair(cls,frame,canonical_mask,native_mask,mask_id='target',tolerance=1e-5):
        canonical=mask_input(canonical_mask,frame.canonical_rgb.shape[:2]);native=mask_input(native_mask,frame.source_rgb.shape[:2])
        tolerance=float(tolerance)
        if not np.isfinite(tolerance) or not 0<=tolerance<=1e-3:raise ValueError('mask-pair tolerance must be finite in[0,.001]')
        if np.max(np.abs(resize_mask(native,canonical.shape)-canonical))>tolerance:raise ValueError('canonical/native mask pair is inconsistent with declared resampling')
        return cls._make(frame,canonical,native,mask_id,{'origin':'explicit consistent canonical/native pair','pair_tolerance':tolerance})

    @classmethod
    def _make(cls,frame,canonical,native,mask_id,provenance):
        if not isinstance(mask_id,str) or not mask_id:raise ValueError('nonempty mask_id required')
        provenance={**provenance,'native_to_canonical_roundtrip':errors(resize_mask(native,canonical.shape)-canonical)}
        return cls(immutable(canonical),immutable(native),frame.source_sha256,frame.canonical_sha256,mask_id,provenance)

    def validate(self,frame):
        if self.source_sha256!=frame.source_sha256 or self.canonical_source_sha256!=frame.canonical_sha256:raise ValueError('mask belongs to another source/context')
        mask_input(self.canonical,frame.canonical_rgb.shape[:2]);mask_input(self.native,frame.source_rgb.shape[:2])

    def for_output(self,frame,shape):
        self.validate(frame)
        if tuple(shape)==frame.canonical_rgb.shape[:2]:return self.canonical.copy()
        if tuple(shape)==frame.source_rgb.shape[:2]:return self.native.copy()
        origin=self.canonical if max(shape)<=frame.long_edge else self.native
        return resize_mask(origin,shape)

    def receipt(self,frame,output_shape=None):
        self.validate(frame);shape=frame._shape(output_shape);output=self.for_output(frame,shape)
        return {'version':VERSION,'mask_id':self.mask_id,'source_sha256_float32':self.source_sha256,'canonical_source_sha256_float32':self.canonical_source_sha256,'source_shape':list(frame.source_rgb.shape[:2]),'canonical_shape':list(self.canonical.shape),'output_shape':list(shape),'canonical_mask_sha256_float32':pixel_sha256(self.canonical),'native_mask_sha256_float32':pixel_sha256(self.native),'output_mask_sha256_float32':pixel_sha256(output),'coordinate_mapping':'same full-frame oriented source pixel centers; no independent crop or stretch','provenance':copy.deepcopy(self.provenance)}


def project_contribution(before,initial_candidate,desired_delta,mask,canonical_shape):
    """Project latent unmasked RGB, blending output opacity exactly once.

    The target is AREA(actual native before) + canonical desired contribution.
    Capacity includes opacity. Thus output remains within (1-mask)*before +
    mask*[0,1], even after repeated correction, and mask-zero remains exact.
    """
    reduce=lambda a:cv2.resize(a,(canonical_shape[1],canonical_shape[0]),interpolation=cv2.INTER_AREA)
    weight=np.ones(before.shape[:2],np.float32) if mask is None else mask
    candidate=initial_candidate.copy();before_reduced=reduce(before);target=before_reduced+desired_delta
    lower=reduce(before*(1-weight[...,None]));upper=lower+reduce(weight)[...,None]
    infeasible=target-np.clip(target,lower,upper)
    lift=AreaAdjointLift(canonical_shape,before.shape[:2]);trace=[]
    for iteration in range(MAX_ITERATIONS+1):
        output=blend(before,candidate,mask);current=reduce(output);error=target-current
        trace.append({'iteration':iteration,**errors(error),'mse':float(np.mean(error.astype(np.float64)**2))})
        if trace[-1]['max_codes']<=255*TOLERANCE_RGB or iteration==MAX_ITERATIONS:break
        positive=reduce((1-candidate)*weight[...,None]);negative=reduce(candidate*weight[...,None])
        pos=np.clip(np.maximum(error,0)/np.maximum(positive,1e-8),0,1)
        neg=np.clip(np.maximum(-error,0)/np.maximum(negative,1e-8),0,1)
        candidate=np.clip(candidate+lift(pos)*(1-candidate)-lift(neg)*candidate,0,1)
        candidate=np.where((weight==0)[...,None],before,candidate)
    return output,{'version':VERSION,'method':'area-adjoint sign-separated latent headroom; opacity blended once','iteration_cap':MAX_ITERATIONS,'tolerance_rgb':TOLERANCE_RGB,'iterations':len(trace)-1,'converged':trace[-1]['max_codes']<=255*TOLERANCE_RGB,'trace':trace,'unresolved_contribution':{k:trace[-1][k] for k in ('mean_codes','max_codes')},'infeasible_target_bound':errors(infeasible),'infeasible_target_fraction':float(np.any(infeasible!=0,axis=-1).mean()),'mse_nonincreasing':all(b['mse']<=a['mse']+1e-12 for a,b in zip(trace,trace[1:]))}


class LayeredExport:
    """One ordered replay; replay a whole program from a fresh state for RL.

    Full replay is deterministic/idempotent. Reusing a layer_id within one
    state is refused, rather than accidentally compounding an absolute action.
    The caller runs each operator unmasked on state.canonical and binds its
    before hash. This module blends each mask exactly once at each resolution.
    """
    def __init__(self,frame,legacy_canonical,output_shape=None,reconstruction='projected_headroom_aligned',base_receipt=None,base_reconstruction=None,projector=None):
        before=rgb_input(legacy_canonical)
        if before.shape!=frame.canonical_rgb.shape:raise ValueError('legacy base must match exact canonical source grid')
        if reconstruction not in ('residual','projected_headroom_aligned'):raise ValueError('unsupported v3 reconstruction')
        self.frame=frame;self.shape=frame._shape(output_shape);self.reconstruction=reconstruction;self._projector=projector or project_contribution
        native,receipt=frame.export(before,self.shape,reconstruction=base_reconstruction or reconstruction,return_receipt=True)
        self.canonical=immutable(before);self.native=immutable(native);self.layers=[];self._ids=set()
        self.base_receipt={'role':'legacy pre-new-tool base; caller owns any earlier local-stage semantics','canonical_sha256_float32':pixel_sha256(before),'native_sha256_float32':pixel_sha256(native),'export':receipt,'caller':base_receipt}
        digest(self.base_receipt)

    def apply_layer(self,unmasked_canonical_after,*,layer_id,before_sha256,mask_binding=None,tool_receipt=None):
        if not isinstance(layer_id,str) or not layer_id or layer_id in self._ids:raise ValueError('unique nonempty layer_id required; replay from original to update controls')
        if before_sha256!=pixel_sha256(self.canonical):raise ValueError('stale operator preimage for ordered layer')
        after=rgb_input(unmasked_canonical_after)
        if after.shape!=self.canonical.shape:raise ValueError('operator result must match the canonical grid')
        canonical_mask=None;native_mask=None;mask_receipt=None
        if mask_binding is not None:
            mask_binding.validate(self.frame);canonical_mask=mask_binding.canonical;native_mask=mask_binding.for_output(self.frame,self.shape);mask_receipt=mask_binding.receipt(self.frame,self.shape)
        canonical_before=self.canonical;native_before=self.native
        canonical_after=blend(canonical_before,after,canonical_mask);delta=canonical_after-canonical_before
        reduce=lambda a:cv2.resize(a,(canonical_before.shape[1],canonical_before.shape[0]),interpolation=cv2.INTER_AREA)
        inherited=reduce(native_before)-canonical_before;projection=None
        if np.array_equal(canonical_after,canonical_before):
            native_after=native_before.copy();status='exact zero-effect shortcut; inherited export error left untouched'
        elif tuple(self.shape)==canonical_before.shape[:2]:
            native_after=canonical_after.copy();status='exact canonical grid'
        else:
            candidate=np.clip(native_before+resize_field(after-canonical_before,self.shape),0,1)
            native_after=blend(native_before,candidate,native_mask);status='ordinary residual contribution'
            if self.reconstruction=='projected_headroom_aligned' and all(a>=b for a,b in zip(self.shape,canonical_before.shape[:2])):
                native_after,projection=self._projector(native_before,candidate,delta,native_mask,canonical_before.shape[:2]);status='bounded projected contribution'
        if not np.isfinite(native_after).all() or native_after.min()<0 or native_after.max()>1:raise RuntimeError('invalid native layer output')
        if native_mask is not None:
            zero=native_mask==0
            if not np.array_equal(native_after[zero],native_before[zero]):raise RuntimeError('native zero-mask protection violated')
            lower=native_before*(1-native_mask[...,None]);upper=lower+native_mask[...,None]
            if np.min(native_after-lower)<-2e-7 or np.max(native_after-upper)>2e-7:raise RuntimeError('fractional mask opacity bounds violated')
        returned=reduce(native_after);contribution=(returned-reduce(native_before))-delta
        receipt={'version':VERSION,'index':len(self.layers),'layer_id':layer_id,'before_canonical_sha256_float32':before_sha256,'unmasked_after_canonical_sha256_float32':pixel_sha256(after),'after_canonical_sha256_float32':pixel_sha256(canonical_after),'before_native_sha256_float32':pixel_sha256(native_before),'after_native_sha256_float32':pixel_sha256(native_after),'mask':mask_receipt,'tool':tool_receipt,'reconstruction':self.reconstruction,'status':status,'inherited_native_to_canonical_error':errors(inherited),'layer_contribution_error':errors(contribution),'total_native_to_canonical_error':errors(returned-canonical_after),'error_decomposition_max_codes':float(np.max(np.abs((returned-canonical_after)-(inherited+contribution)))*255),'projection':projection,'mask_zero_exact':True,'fractional_opacity_bound':True}
        digest(receipt)  # Reject nonfinite/non-JSON tool receipts before commit.
        self.canonical=immutable(canonical_after);self.native=immutable(native_after);self.layers.append(copy.deepcopy(receipt));self._ids.add(layer_id)
        return self.native.copy(),receipt

    def output(self):return self.native.copy()

    def receipt(self):
        path=Path(__file__)
        return {'version':VERSION,'code_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'frame':self.frame.receipt(),'output_shape':list(self.shape),'reconstruction':self.reconstruction,'legacy_base':copy.deepcopy(self.base_receipt),'layers':copy.deepcopy(self.layers),'canonical_output_sha256_float32':pixel_sha256(self.canonical),'native_output_sha256_float32':pixel_sha256(self.native),'semantics':'ordered full-context unmasked operators; canonical/native opacity blend exactly once per layer; project only new contribution; preserve earlier native result at each zero-mask pixel'}
