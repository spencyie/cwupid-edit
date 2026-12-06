"""v3 protected layering extended with actual algorithmic native candidates."""
import copy,hashlib
from pathlib import Path
import cv2
import numpy as np
from algorithmic_tools_20261022.masked_export_v3.layers import LayeredExport,blend,immutable,errors,project_contribution,digest
from algorithmic_tools_20261022.resolution_v2.context import rgb_input,pixel_sha256

VERSION='native-detail-layer-export/20261023-v4'

class DetailExport(LayeredExport):
 def apply_detail(self,unmasked_canonical_after,unmasked_native_after,*,layer_id,before_sha256,mask_binding=None,tool_receipt=None):
  if not isinstance(layer_id,str) or not layer_id or layer_id in self._ids:raise ValueError('unique nonempty layer_id required')
  if before_sha256!=pixel_sha256(self.canonical):raise ValueError('stale operator preimage')
  after=rgb_input(unmasked_canonical_after);candidate=rgb_input(unmasked_native_after)
  if after.shape!=self.canonical.shape or candidate.shape!=self.native.shape:raise ValueError('detail candidates must match actual canonical/native grids')
  cm=nm=None;mask_receipt=None
  if mask_binding is not None:
   mask_binding.validate(self.frame);cm=mask_binding.canonical;nm=mask_binding.for_output(self.frame,self.shape);mask_receipt=mask_binding.receipt(self.frame,self.shape)
  cb=self.canonical;nb=self.native;ca=blend(cb,after,cm);delta=ca-cb
  reduce=lambda a:cv2.resize(a,(cb.shape[1],cb.shape[0]),interpolation=cv2.INTER_AREA)
  inherited=reduce(nb)-cb;projection=None
  if tuple(self.shape)==cb.shape[:2]:na=ca.copy();status='exact canonical grid'
  elif np.array_equal(after,cb) and np.array_equal(candidate,nb):na=nb.copy();status='exact zero effect on both grids'
  elif self.reconstruction=='projected_headroom_aligned' and all(a>=b for a,b in zip(self.shape,cb.shape[:2])):
   na,projection=self._projector(nb,candidate,delta,nm,cb.shape[:2]);status='native algorithm then bounded canonical-contribution projection'
  else:na=blend(nb,candidate,nm);status='native algorithm with one opacity blend; unprojected contribution recorded'
  if not np.isfinite(na).all() or na.min()<0 or na.max()>1:raise RuntimeError('invalid native detail layer')
  if nm is not None:
   if not np.array_equal(na[nm==0],nb[nm==0]):raise RuntimeError('native mask-zero protection violated')
   lower=nb*(1-nm[...,None]);upper=lower+nm[...,None]
   if np.min(na-lower)<-2e-7 or np.max(na-upper)>2e-7:raise RuntimeError('fractional opacity bound violated')
  returned=reduce(na);contribution=(returned-reduce(nb))-delta
  receipt={'version':VERSION,'index':len(self.layers),'layer_id':layer_id,'before_canonical_sha256_float32':before_sha256,'unmasked_after_canonical_sha256_float32':pixel_sha256(after),'after_canonical_sha256_float32':pixel_sha256(ca),'before_native_sha256_float32':pixel_sha256(nb),'unmasked_native_algorithm_sha256_float32':pixel_sha256(candidate),'after_native_sha256_float32':pixel_sha256(na),'mask':mask_receipt,'tool':tool_receipt,'reconstruction':self.reconstruction,'status':status,'inherited_native_to_canonical_error':errors(inherited),'layer_contribution_error':errors(contribution),'total_native_to_canonical_error':errors(returned-ca),'projection':projection,'mask_zero_exact':True,'fractional_opacity_bound':True}
  digest(receipt);self.canonical=immutable(ca);self.native=immutable(na);self.layers.append(copy.deepcopy(receipt));self._ids.add(layer_id)
  return self.native.copy(),receipt

 def receipt(self):
  result=super().receipt();result.update(version=VERSION,detail_export_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),native_detail='actual unmasked algorithm on native predecessor, bounded contribution projection, one mask opacity blend')
  return result
