"""Absolute original-source warp prefix, then the explicit v4 editing policy."""
from collections import OrderedDict
import copy
import hashlib
from pathlib import Path
import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import rgb_input,pixel_sha256
from policy_detail_v4.runtime import DetailPolicyRenderer,DetailContext
from policy_masks_v3 import MAX_POINTS,definitions,point_count
from policy_renderer_v3 import PolicyState
from . import operators

VERSION='policy-renderer/20261023-v5-geometry'
CONTRACT='policy-actions/20261023-v5-geometry'
WARP_POINTS=4


class GeometryPolicyRenderer(DetailPolicyRenderer):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.legacy_order.insert(0,'warp')
  self.identity['legacy_op_order']=self.legacy_order
  self.identity.update(executor_version=VERSION,policy_contract=CONTRACT,geometry_version=operators.VERSION,
   geometry_ops=['warp'],
   geometry_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},
   geometry_contract={'op':'warp','parameters':'four ordered normalized original-source corners; orientation preserving convex quad',
    'canvas':'same native size/aspect','coordinate_frame':'all later actions/masks use the transformed source','max_cached_contexts':2,
    'quad_point_cost':WARP_POINTS,'combined_mask_and_warp_point_limit':MAX_POINTS,
    'condition_limit':operators.MAX_CONDITION,'sampling':'source-only pixel-center bilinear; exact identity'},
   policy_execution='absolute warp from immutable original source; fresh canonical context; v4 photometric/local/detail execution')
  self.identity['action_order_sha256']=digest({'geometry':'warp prefix','prior_action_order_sha256':self.identity['action_order_sha256']})
  self.identity['mask_policy_sha256']=digest({'prior_mask_policy_sha256':self.identity['mask_policy_sha256'],'geometry':'mask coordinates and hashes bound to transformed-source frame'})

 def normalize(self,calls):
  if not isinstance(calls,(list,tuple)):definitions(calls)
  # Mask declarations precede edit calls under the inherited public contract.
  # Accept an incoming warp prefix before those declarations, but validate the
  # complete unreduced payload and normalize to declarations, warp, other edits.
  raw_warp=[];other=[]
  for call in calls:
   (raw_warp if isinstance(call,dict) and call.get('op')=='warp' else other).append(call)
  specs,_=definitions(other+raw_warp)
  if raw_warp and sum(point_count(spec) for spec in specs.values())+WARP_POINTS>MAX_POINTS:
   raise operators.GeometryInvalid('geometry_point_bound','combined mask and warp point bound exceeded')
  warp=[]
  for call in raw_warp:
   if warp:raise operators.GeometryInvalid('duplicate_warp','one absolute warp control per program')
   if set(call['params'])!={'quad'}:raise operators.GeometryInvalid('warp_parameters','only the explicit quad parameter is supported')
   quad,_,_=operators.mapping(call['params']['quad']);warp=[{'op':'warp','params':{'quad':quad}}]
  normalized=super().normalize(other)
  result=[c for c in normalized if c['op']=='mask']+warp+[c for c in normalized if c['op']!='mask']
  definitions(result);return result

 def prepare(self,source_rgb,resource_recipe=None,source_id=None):
  import recipe_renderer
  return GeometryContext(self,source_rgb,resource_recipe or recipe_renderer.recipe_from_settings({}),source_id)


class GeometryContext:
 def __init__(self,renderer,source,template,source_id):
  self.renderer=renderer;self.identity=copy.deepcopy(renderer.identity);self.template=copy.deepcopy(template);self.source_id=source_id
  self.original=np.array(rgb_input(source),np.float32,copy=True,order='C');self.original.setflags(write=False)
  self.original_sha256=pixel_sha256(self.original);self._contexts=OrderedDict()
  key,context,receipt=self._candidate(operators.IDENTITY);self._contexts[key]=(context,receipt);self._active=context

 @property
 def frame(self):return self._active.frame

 def _registry(self,specs):return self._active._registry(specs)

 def _candidate(self,quad):
  key=digest({'original_source_sha256':self.original_sha256,'quad':quad})
  if key in self._contexts:
   context,receipt=self._contexts[key];return key,context,copy.deepcopy(receipt)
  # Release an inactive cached context before allocating another native frame.
  if len(self._contexts)>=2:self._contexts.popitem(last=False)
  transformed,receipt=operators.warp_rgb(self.original,quad)
  derived_id=digest({'original_source_id':self.source_id,'geometry':receipt})
  context=DetailContext(self.renderer,transformed,self.template,derived_id)
  return key,context,receipt

 def render(self,calls,export=False,output_shape=None):
  if self.identity!=self.renderer.identity:raise ValueError('geometry executor identity changed; prepare a new context')
  calls=self.renderer.normalize(calls);quad=operators.IDENTITY;body=[]
  for call in calls:
   if call['op']=='warp':quad=call['params']['quad']
   else:body.append(call)
  key,context,geometry=self._candidate(quad)
  # Same source-canvas/aspect restriction also applies to explicitly requested
  # exports. The inherited workframe permits ordinary pixel-rounding error.
  try:context.frame._shape(output_shape)
  except ValueError as error:raise operators.GeometryUnsupported('output_aspect_unsupported',str(error)) from error
  output,prior=context.render(body,export=export,output_shape=output_shape)
  if pixel_sha256(self.original)!=self.original_sha256:raise RuntimeError('immutable geometry source changed')
  self._contexts[key]=(context,copy.deepcopy(geometry));self._contexts.move_to_end(key)
  while len(self._contexts)>2:self._contexts.popitem(last=False)
  self._active=context
  mask_points=sum(point_count(call['params']['spec']) for call in calls if call['op']=='mask')
  warp_points=WARP_POINTS if any(call['op']=='warp' for call in calls) else 0
  geometry.update(quad_point_cost=WARP_POINTS,budgeted_quad_points=warp_points)
  receipt={**prior,'version':VERSION,'contract':CONTRACT,'executor_identity_sha256':digest(self.identity),
   'model_calls':calls,'program_sha256':digest(calls),'geometry':geometry,'original_source_id':self.source_id,
   'geometry_point_budget':{'mask_points':mask_points,'warp_points':warp_points,'total':mask_points+warp_points,'limit':MAX_POINTS},
   'original_source_sha256_float32':self.original_sha256,'transformed_source_sha256_float32':context.frame.source_sha256,
   'mask_coordinate_frame':'transformed original-source canvas; public masks resolved after warp',
   'geometry_export':'native export is anchored to transformed source, followed by v4 algorithms/layers',
   'photometric_program_sha256':prior['program_sha256']}
  digest(receipt);return output,receipt

 def state(self):return PolicyState(self)
