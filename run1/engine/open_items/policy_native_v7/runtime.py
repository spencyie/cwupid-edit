"""Explicit native pixelwise execution; no target or fitted renderer weights.

The existing canonical preview is unchanged. At original native resolution,
pointwise public tools run on actual native pixels and masks blend once. The
preview's reduced pixels are not imposed as a second native correction target.
Other mixed programs retain the explicitly recorded v6 engineering backend.
"""
import copy,hashlib
from pathlib import Path
import numpy as np
from policy_native_v6.runtime import NativePolicyRenderer
from policy_native_v6.runtime import NativeGeometryContext
from action_units_v2 import digest
from policy_masks_v3 import definitions
from algorithmic_tools_20261022.masked_export_v3.layers import blend
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256

VERSION='policy-renderer/20261023-v7-direct-native-pointwise'
CONTRACT='policy-actions/20261023-v7-direct-native-pointwise'
# JOINT_TARGET_FIT_PROTOCOL_20261023 §§2,4,5: actual public source-only
# operators and finite literal masks. Restrict direct execution to existing
# pointwise families; mixed/non-native grids retain the explicit v6 backend.
POINTWISE={'wb','profile','look','calibration','exposure','contrast','whites','blacks','vibsat','curves','hsl','bw','grade'}

class DirectNativeRenderer(NativePolicyRenderer):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.identity.update(executor_version=VERSION,policy_contract=CONTRACT,
   native_pointwise_export={'version':VERSION,'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},'direct_ops':sorted(POINTWISE),'native_algorithm':'existing actual source-only point operators on native pixels; one actual source mask blend per layer','preview':'same canonical policy actions; no constraint that nonlinear native operations commute with source downsampling','fallback':'v6 export explicitly recorded for mixed nonpointwise programs or non-native output grids','target_input':False,'renderer_weight_updates':False})
  self.identity['resolution_policy_sha256']=digest({'prior':self.identity['resolution_policy_sha256'],'direct_native_pointwise':self.identity['native_pointwise_export']})
 def prepare(self,source_rgb,resource_recipe=None,source_id=None):
  import recipe_renderer
  return DirectGeometryContext(self,source_rgb,resource_recipe or recipe_renderer.recipe_from_settings({}),source_id)

class DirectGeometryContext(NativeGeometryContext):
 def render(self,calls,export=False,output_shape=None):
  calls=self.renderer.normalize(calls);specs,body=definitions([c for c in calls if c['op']!='warp'])
  direct=all(c['op'] in POINTWISE for c in body)
  if not export:return super().render(calls,False,output_shape)
  if not direct or (output_shape is not None and tuple(output_shape)!=tuple(self.original.shape[:2])):
   out,receipt=super().render(calls,True,output_shape);receipt['native_pointwise_mode']='explicit inherited v6 mixed/non-native-grid fallback';return out,receipt
  preview,receipt=super().render(calls,False)
  active=self._active;registry=active._registry(specs);globals_=[c for c in body if 'target' not in c['params']];layers=[c for c in body if 'target' in c['params']]
  native,base_receipt=active._legacy(active.frame.source_rgb,globals_);records=[]
  for index,call in enumerate(layers):
   before=native;full,tool=active._legacy(before,[call]);mask=registry.native(call['params']['target']);native=blend(before,full,mask)
   if not np.array_equal(native[mask==0],before[mask==0]):raise RuntimeError('native mask-zero protection violated')
   lower=before*(1-mask[...,None]);upper=lower+mask[...,None]
   if np.min(native-lower)<-2e-7 or np.max(native-upper)>2e-7:raise RuntimeError('native fractional opacity bound violated')
   if not np.isfinite(native).all() or native.min()<0 or native.max()>1:raise RuntimeError('invalid direct native output')
   records.append({'index':index,'call':call,'before_sha256':pixel_sha256(before),'unmasked_after_sha256':pixel_sha256(full),'after_sha256':pixel_sha256(native),'native_mask_sha256':pixel_sha256(mask),'mask_zero_exact':True,'fractional_opacity_bound':True,'tool':tool})
  receipt.update(version=VERSION,contract=CONTRACT,output_sha256=pixel_sha256(native),export={'version':VERSION,'shape':list(native.shape[:2]),'actual_native_global_receipt':base_receipt,'actual_native_layers':records,'canonical_output_sha256':pixel_sha256(preview),'native_output_sha256':pixel_sha256(native),'projection':None,'target_pixels_used':False},native_pointwise_mode='actual native operators with one source-mask blend; no preview constraint')
  digest(receipt);return native,receipt
