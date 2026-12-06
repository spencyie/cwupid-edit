"""Optional explicit v4 policy runtime; v3 frozen study snapshots remain intact."""
import copy,hashlib
from pathlib import Path
import numpy as np
from action_units_v2 import digest
from action_units_v2.contract import number
from algorithmic_tools_20261022.masked_export_v3.layers import MaskBinding,blend
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_renderer_v3 import PolicyRenderer,PolicyContext,TOOL_VERSIONS,effective_configuration
from policy_masks_v3 import definitions
from . import operators
from .exports import DetailExport

VERSION='policy-renderer/20261023-v4-details'
CONTRACT='policy-actions/20261023-v4-details'
ORDER=['blur','nr_luminance','nr_colour','sharpen','grain']

class DetailPolicyRenderer(PolicyRenderer):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.legacy_order.append('blur')
  self.identity.update(executor_version=VERSION,policy_contract=CONTRACT,detail_primitive_version=operators.VERSION,
   detail_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},
   actionable_detail_tools=ORDER,detail_execution_order=ORDER,
   policy_execution='v3 other globals, other local layers, new dehaze/clarity, then blur/NR/sharpen/grain global then sorted targets; actual canonical and native detail filtering')
  self.identity['action_order_sha256']=digest({'legacy':self.legacy_order,'new':['dehaze','clarity'],'detail':ORDER,'targets':'global then sorted names'})
  self.identity['mask_policy_sha256']=digest({'prior_mask_policy_sha256':self.identity['mask_policy_sha256'],'detail':operators.VERSION,'native':'actual detail candidate projected to canonical contribution with one opacity blend'})

 def normalize(self,calls):
  specs,body=definitions(calls);blur=[];other=[];seen=set()
  for call in body:
   if call['op']!='blur':other.append(call);continue
   p=copy.deepcopy(call['params']);target=p.get('target')
   if target is not None and (not isinstance(target,str) or target not in specs):raise ValueError('blur target needs explicit public mask')
   if target in seen:raise ValueError('duplicate absolute blur/target')
   seen.add(target)
   if set(p)-{'radius','shape','boost','target'} or 'radius' not in p:raise ValueError('blur requires explicit independent radius')
   p['radius']=number(p['radius'],0,32,'canonical blur radius');p['boost']=number(p.get('boost',0),0,1,'blur boost');p['shape']=p.get('shape','gaussian')
   if not isinstance(p['shape'],str) or p['shape'] not in {'gaussian','disk'}:raise ValueError('invalid independent blur kernel')
   blur.append({'op':'blur','params':p})
  defs=[{'op':'mask','params':{'name':name,'spec':spec}} for name,spec in sorted(specs.items())]
  normalized=super().normalize(defs+other);_,body=definitions(normalized)
  for call in body:
   if call['op']=='grain' and call['params'].get('GrainSeed',0)!=int(call['params'].get('GrainSeed',0)):raise ValueError('grain seed must be integer')
  def order(call):
   op=call['op'];target=call['params'].get('target')
   if op in ORDER:return (3,ORDER.index(op),'' if target is None else target)
   if op in TOOL_VERSIONS:return (2,['dehaze','clarity'].index(op),'' if target is None else target)
   return (1 if target is not None else 0,self.legacy_order.index(op),'' if target is None else target)
  result=defs+sorted(body+blur,key=order);definitions(result);return result

 def prepare(self,source_rgb,resource_recipe=None,source_id=None):
  import recipe_renderer
  return DetailContext(self,source_rgb,resource_recipe or recipe_renderer.recipe_from_settings({}),source_id)

class DetailContext(PolicyContext):
 def _uncached_operator(self,x,call):
  if call['op'] in ORDER:
   return operators.apply(x,call['op'],call['params']),operators.receipt(call['op'],call['params'])
  return super()._uncached_operator(x,call)

 def _selected_operator(self,x,call,mask):
  if call['op']!='blur':return self._operator(x,call)
  key=(pixel_sha256(x),digest(call),None if mask is None else pixel_sha256(mask))
  if key not in self._operators:
   out=operators.apply(x,'blur',call['params'],selection=mask);out.setflags(write=False)
   self._operators[key]=(out,operators.receipt('blur',call['params']))
   if len(self._operators)>8:self._operators.popitem(last=False)
  self._operators.move_to_end(key);out,receipt=self._operators[key]
  return out,copy.deepcopy(receipt)

 def render(self,calls,export=False,output_shape=None):
  if effective_configuration(self.renderer.F)!=self.identity['bundle_manifest']['effective_configuration']:raise ValueError('effective renderer configuration changed')
  calls=self.renderer.normalize(calls);specs,body=definitions(calls);registry=self._registry(specs)
  globals_=[c for c in body if c['op'] not in ORDER and c['op'] not in TOOL_VERSIONS and 'target' not in c['params']]
  layers=[c for c in body if c not in globals_];key=digest(globals_)
  if key not in self._bases:
   self._bases[key]=self._legacy(self.frame.canonical_rgb,globals_)
   if len(self._bases)>2:self._bases.popitem(last=False)
  self._bases.move_to_end(key);x,base_receipt=self._bases[key];x=x.copy()
  state=DetailExport(self.frame,x,output_shape,reconstruction=self.renderer.reconstruction,base_receipt=base_receipt) if export else None
  if not export and output_shape is not None and tuple(output_shape)!=x.shape[:2]:raise ValueError('output geometry requires explicit export')
  records=[]
  for i,call in enumerate(layers):
   before=x;target=call['params'].get('target');mask=None if target is None else registry.canonical(target)
   full,tool_receipt=self._selected_operator(before,call,mask);x=blend(before,full,mask)
   if not np.isfinite(x).all():raise ValueError('nonfinite v4 policy layer')
   record={'index':i,'call':call,'before_sha256':pixel_sha256(before),'after_sha256':pixel_sha256(x),'tool':tool_receipt}
   if export:
    binding=None if target is None else MaskBinding.from_native(self.frame,registry.native(target),mask_id=target)
    kwargs={'layer_id':str(i)+':'+call['op']+':'+str(target),'before_sha256':pixel_sha256(state.canonical),'mask_binding':binding,'tool_receipt':tool_receipt}
    if call['op'] in ORDER:
     native_mask=None if binding is None else binding.for_output(self.frame,state.shape)
     native_full=operators.apply(state.native,call['op'],call['params'],selection=native_mask if call['op']=='blur' else None,native=True)
     _,record['native_export']=state.apply_detail(full,native_full,**kwargs)
    else:_,record['native_export']=state.apply_layer(full,**kwargs)
    if not np.array_equal(x,state.canonical):raise RuntimeError('canonical/native detail layer execution differs')
   records.append(record)
  output=state.output() if export else x
  return output,{'version':VERSION,'contract':CONTRACT,'executor_identity_sha256':digest(self.identity),'frame':self.frame.receipt(),'model_calls':calls,'program_sha256':digest(calls),'base':base_receipt,'layers':records,'masks':registry.receipt(),'canonical_output_sha256':pixel_sha256(x),'output_sha256':pixel_sha256(output),'export':None if state is None else state.receipt()}
