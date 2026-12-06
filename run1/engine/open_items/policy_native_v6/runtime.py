"""Optional v6 renderer with an explicit full-native global base hook.

The canonical orchestration below deliberately matches frozen v4. Only its
export-state factory differs. Shared v3/v4/v5 modules are never patched.
"""
import copy,hashlib
from pathlib import Path
import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.masked_export_v3.layers import MaskBinding,blend
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_detail_v4.runtime import DetailContext,ORDER,TOOL_VERSIONS,effective_configuration
from policy_detail_v4 import operators as detail_operators
from policy_geometry_v5.runtime import GeometryPolicyRenderer,GeometryContext
from policy_geometry_v5 import operators as geometry_operators
from policy_masks_v3 import definitions
from .exports import NativeBaseExport,VERSION as EXPORT_VERSION

VERSION='policy-renderer/20261023-v6-native-base'
CONTRACT='policy-actions/20261023-v6-native-base'


class NativePolicyRenderer(GeometryPolicyRenderer):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.identity.update(executor_version=VERSION,policy_contract=CONTRACT,native_base_version=EXPORT_VERSION,
   native_base_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},
   native_base_contract={'canonical':'exact frozen v4/v5 public program semantics',
    'native':'actual full-native legacy global program then bounded source-relative canonical-contribution projection; inherited later layers',
    'projection':'existing masked_export_v3.project_contribution with no mask',
    'fallback':'inherited base for residual mode or output below canonical grid; exact canonical-grid output',
    'adapter_input':'original decoded source canonical preview before all controls including warp',
    'target_pixels_used':False},
   policy_execution='v5 original-source warp; unchanged v4 canonical program; optional v6 full-native global base then protected v4 layers')
  self.identity['resolution_policy_sha256']=digest({'prior':self.identity['resolution_policy_sha256'],'native_base':self.identity['native_base_contract'],'version':EXPORT_VERSION})

 def prepare(self,source_rgb,resource_recipe=None,source_id=None):
  import recipe_renderer
  return NativeGeometryContext(self,source_rgb,resource_recipe or recipe_renderer.recipe_from_settings({}),source_id)


class NativeGeometryContext(GeometryContext):
 def _candidate(self,quad):
  key=digest({'original_source_sha256':self.original_sha256,'quad':quad})
  if key in self._contexts:
   context,receipt=self._contexts[key];return key,context,copy.deepcopy(receipt)
  if len(self._contexts)>=2:self._contexts.popitem(last=False)
  transformed,receipt=geometry_operators.warp_rgb(self.original,quad)
  derived_id=digest({'original_source_id':self.source_id,'geometry':receipt})
  return key,self._detail_context(transformed,derived_id),receipt

 def _detail_context(self,source,source_id):
  return NativeDetailContext(self.renderer,source,self.template,source_id)

 def render(self,calls,export=False,output_shape=None):
  output,receipt=super().render(calls,export,output_shape)
  receipt.update(version=VERSION,contract=CONTRACT,native_base_version=EXPORT_VERSION,
   geometry_export='native export uses transformed source, actual full-native globals, then inherited v4 layers')
  digest(receipt);return output,receipt


class NativeDetailContext(DetailContext):
 def _native_base(self,canonical,globals_,base_receipt,output_shape):
  return NativeBaseExport(self.frame,canonical,output_shape,reconstruction=self.renderer.reconstruction,
   base_receipt=base_receipt,native_base=lambda:self._legacy(self.frame.source_rgb,globals_))

 def render(self,calls,export=False,output_shape=None):
  if effective_configuration(self.renderer.F)!=self.identity['bundle_manifest']['effective_configuration']:raise ValueError('effective renderer configuration changed')
  calls=self.renderer.normalize(calls);specs,body=definitions(calls);registry=self._registry(specs)
  globals_=[c for c in body if c['op'] not in ORDER and c['op'] not in TOOL_VERSIONS and 'target' not in c['params']]
  layers=[c for c in body if c not in globals_];key=digest(globals_)
  if key not in self._bases:
   self._bases[key]=self._legacy(self.frame.canonical_rgb,globals_)
   if len(self._bases)>2:self._bases.popitem(last=False)
  self._bases.move_to_end(key);x,base_receipt=self._bases[key];x=x.copy()
  state=self._native_base(x,globals_,base_receipt,output_shape) if export else None
  if not export and output_shape is not None and tuple(output_shape)!=x.shape[:2]:raise ValueError('output geometry requires explicit export')
  records=[]
  for i,call in enumerate(layers):
   before=x;target=call['params'].get('target');mask=None if target is None else registry.canonical(target)
   full,tool_receipt=self._selected_operator(before,call,mask);x=blend(before,full,mask)
   if not np.isfinite(x).all():raise ValueError('nonfinite v6 policy layer')
   record={'index':i,'call':call,'before_sha256':pixel_sha256(before),'after_sha256':pixel_sha256(x),'tool':tool_receipt}
   if export:
    binding=None if target is None else MaskBinding.from_native(self.frame,registry.native(target),mask_id=target)
    kwargs={'layer_id':str(i)+':'+call['op']+':'+str(target),'before_sha256':pixel_sha256(state.canonical),'mask_binding':binding,'tool_receipt':tool_receipt}
    if call['op'] in ORDER:
     native_mask=None if binding is None else binding.for_output(self.frame,state.shape)
     native_full=detail_operators.apply(state.native,call['op'],call['params'],selection=native_mask if call['op']=='blur' else None,native=True)
     _,record['native_export']=state.apply_detail(full,native_full,**kwargs)
    else:_,record['native_export']=state.apply_layer(full,**kwargs)
    if not np.array_equal(x,state.canonical):raise RuntimeError('canonical/native v6 layer execution differs')
   records.append(record)
  output=state.output() if export else x
  return output,{'version':VERSION,'contract':CONTRACT,'executor_identity_sha256':digest(self.identity),'frame':self.frame.receipt(),
   'model_calls':calls,'program_sha256':digest(calls),'base':base_receipt,'layers':records,'masks':registry.receipt(),
   'canonical_output_sha256':pixel_sha256(x),'output_sha256':pixel_sha256(output),'export':None if state is None else state.receipt()}
