"""Full policy-expressible global/local renderer with ordered native exports.

JOINT_TARGET_FIT_PROTOCOL_20261023 §§2,4,5: explicit geometry, bounded absolute
controls, source-bound canonical512, and shared SFT/RL finite-program replay.
"""
import copy,html,json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import jpath_fast as legacy
import training_renderer as prior_runtime
from action_units_v2.contract import canonical,digest,number
from action_units_v2 import to_strength_actions,CONTRACT_VERSION
from training_renderer import identity as legacy_identity,materialize_legacy_actions,effective_configuration,TOOL_VERSIONS
from algorithmic_tools_20261022.colored_v2 import dehaze_v2
from algorithmic_tools_20261022.resolution_v2 import clarity_v2
from algorithmic_tools_20261022.resolution_v2.context import CanonicalWorkframe,pixel_sha256
from algorithmic_tools_20261022.masked_export_v3.layers import LayeredExport,MaskBinding,blend
from policy_masks_v3 import MaskRegistry,definitions,MAX_MASKS,MAX_POINTS,MAX_CALLS,MAX_PROGRAM_BYTES,VERSION as MASK_VERSION

VERSION='policy-renderer/20261023-v3'
CONTRACT='policy-actions/20261023-v3'

def parameter_bounds(key):
 """Public slider domain, also checked for currently inactive parameters."""
 if key=='Exposure2012':return -3,3
 if key=='SharpenRadius':return .5,3
 if key=='Sharpness':return 0,150
 if key=='GrainSeed':return 0,2147483647
 if key.endswith('Hue') and key in legacy.rr.GRADE_KEYS:return 0,360
 if key in {'ParametricShadowSplit','ParametricMidtoneSplit','ParametricHighlightSplit'}:return 1,99
 if key in {'LuminanceSmoothing','ColorNoiseReduction','LuminanceNoiseReductionDetail','LuminanceNoiseReductionContrast','ColorNoiseReductionDetail','ColorNoiseReductionSmoothness','SharpenDetail','SharpenEdgeMasking','GrainAmount','GrainSize','GrainFrequency','PostCropVignetteMidpoint','PostCropVignetteFeather','PostCropVignetteHighlightContrast','SplitToningShadowSaturation','ColorGradeMidtoneSat','SplitToningHighlightSaturation','ColorGradeGlobalSat','ColorGradeBlending'}:return 0,100
 return -100,100

def load_look_catalog(F,census_paths=None):
 """Only measured, signature-matched registered looks are policy choices."""
 import jpath_looks as jl
 from jpath_looks_census import signature
 directory=F.models.p.get('looks')
 if not directory:return {}
 directory=Path(directory);tables=jl.Looks(directory)
 paths=census_paths or [directory.parent/'looks_census_full.json',directory.parent/'looks_census.json']
 xmls={}
 for path in paths:
  if Path(path).exists():
   for uuid,xml in json.loads(Path(path).read_text()).get('look_xml_by_uuid',{}).items():xmls.setdefault(uuid,xml)
 catalog={}
 for uuid,info in tables.man['looks'].items():
  xml=xmls.get(uuid)
  if not xml or (info.get('signature') and signature(xml)!=info['signature']):continue
  name=html.unescape(info['name'])
  catalog[name]={'name':name,'raw_name':info['name'],'uuid':uuid,'xml':xml,'span':list(tables.span(uuid)),'signature':info.get('signature'),'grayscale':bool(info.get('grayscale',False))}
 return catalog

def _tool_params(op,params,catalog):
 p=copy.deepcopy(params)
 if op in TOOL_VERSIONS:
  allowed={'amount','color'} if op=='dehaze' else {'amount'}
  if set(p)-allowed or 'amount' not in p:raise ValueError('new tools require normalized amount/color only')
  p['amount']=number(p['amount'],-1,1,'amount')
  if op=='dehaze':p['color']=number(p.get('color',1),0,1,'color')
 elif op=='look':
  if set(p)-{'name','amount','OverrideLookVignette'} or not isinstance(p.get('name'),str) or p['name'] not in catalog:raise ValueError('look is not registered with executable resources')
  lo,hi=catalog[p['name']]['span'];p['amount']=number(p.get('amount',1),lo,hi,'look amount')
  if 'OverrideLookVignette' in p:
   v=p['OverrideLookVignette']
   if type(v) is not bool and v not in ['True','False']:raise ValueError('look vignette override must be boolean')
   p['OverrideLookVignette']='True' if v is True or v=='True' else 'False'
 elif op in {'profile','tone_joint','local'}:raise ValueError('resource-only/implicit/native-local payload is not a policy control')
 else:
  stage=legacy.rr.STAGE.get(op)
  if stage is None:raise ValueError('unknown policy tool')
  allowed={k for k in stage.keys if not k.startswith('_')}-{'dmired','dtint'}
  if not p or set(p)-allowed:raise ValueError('invalid policy parameter for '+op)
  # Native Dehaze/Clarity never appear inside an old/global/local lane.
  for name in ['Dehaze','Clarity','Clarity2012','LocalDehaze','LocalClarity','LocalClarity2012']:
   if name in p:raise ValueError('native new-tool units require explicit original-edit serialization')
  for k,v in p.items():
   if k=='curves':
    if not isinstance(v,dict):raise ValueError('curves need explicit channel/point lists')
    for channel,points in v.items():
     if channel not in {'ToneCurvePV2012','ToneCurvePV2012Red','ToneCurvePV2012Green','ToneCurvePV2012Blue'} or not isinstance(points,list) or not 2<=len(points)<=64:raise ValueError('invalid curve channel/point count')
     previous=-1
     for point in points:
      if not isinstance(point,(list,tuple)) or len(point)!=2:raise ValueError('curve point needs two values')
      x=number(point[0],0,255,'curve x');number(point[1],0,255,'curve y')
      if x<=previous:raise ValueError('curve x values must increase')
      previous=x
   elif k=='ConvertToGrayscale':
    if type(v) is not bool and v not in ['True','False']:raise ValueError('gray switch must be boolean')
    p[k]='True' if v is True or v=='True' else 'False'
   else:
    p[k]=number(v,*parameter_bounds(k),k)
  if op=='curves':
   splits=[p.get(k,legacy.rr.DEFAULTS[k]) for k in ['ParametricShadowSplit','ParametricMidtoneSplit','ParametricHighlightSplit']]
   if not splits[0]<splits[1]<splits[2]:raise ValueError('parametric splits must strictly increase')
 return p

class PolicyRenderer:
 def __init__(self,F,look_catalog=None,source_admission_registry_sha256=None,reconstruction='projected_headroom_aligned'):
  if reconstruction not in {'residual','projected_headroom_aligned'}:raise ValueError('invalid export reconstruction')
  self.F=F;self.reconstruction=reconstruction;self.look_catalog=load_look_catalog(F) if look_catalog is None else copy.deepcopy(look_catalog)
  old=legacy_identity(F,reconstruction=reconstruction,source_admission_registry_sha256=source_admission_registry_sha256)
  bundle=old['executor_bundle_sha256']
  if prior_runtime._ACTIVE_BUNDLE_SHA is not None and bundle!=prior_runtime._ACTIVE_BUNDLE_SHA:raise ValueError('different numeric/code bundle in this process; use a fresh worker')
  prior_runtime._ACTIVE_BUNDLE_SHA=bundle
  self.legacy_order=[name for name in old['legacy_op_order'] if name not in {'profile','tone_joint','local'}]
  self.identity={**old,'executor_version':VERSION,'policy_contract':CONTRACT,'policy_mask_version':MASK_VERSION,
    'look_catalog_sha256':digest(self.look_catalog),'policy_parameter_bounds_sha256':digest({k:parameter_bounds(k) for name in self.legacy_order if name!='look' for k in legacy.rr.STAGE[name].keys if k not in {'curves','ConvertToGrayscale'}}),'policy_caps':{'masks':MAX_MASKS,'geometry_points':MAX_POINTS,'calls':MAX_CALLS,'canonical_json_bytes':MAX_PROGRAM_BYTES},
    'policy_execution':'global other controls as one recipe; target other controls as ordered masked full-context layers; new dehaze then clarity, global then sorted targets',
    'legacy_op_order':self.legacy_order,'canonical_local_tools':'same explicit global primitive in canonical frame; native local edits require original-mask serialization without fitting'}
  self.identity['action_order_sha256']=digest({'legacy':self.legacy_order,'local':'same order then sorted target names','new':['dehaze','clarity'],'target':'global then sorted names'})
  self.identity['mask_policy_sha256']=digest({'version':MASK_VERSION,'caps':self.identity['policy_caps'],'execution':self.identity['policy_execution'],'export':'source-bound per-layer latent candidate with one output-grid opacity blend; inherited mismatch is not corrected outside layer'})

 def prepare(self,source_rgb,resource_recipe=None,source_id=None):
  return PolicyContext(self,source_rgb,resource_recipe or legacy.rr.recipe_from_settings({}),source_id)

 def normalize(self,calls):
  specs,body=definitions(calls);seen=set();result=[]
  for call in body:
   op=call['op'];p=copy.deepcopy(call['params']);target=p.pop('target',None)
   if target is not None and (not isinstance(target,str) or target not in specs):raise ValueError('target has no explicit policy mask definition')
   if op not in self.legacy_order and op not in TOOL_VERSIONS:raise ValueError('tool is not policy-accessible')
   key=(op,target)
   if key in seen:raise ValueError('duplicate absolute tool/target in program')
   seen.add(key);p=_tool_params(op,p,self.look_catalog)
   if target is not None:p['target']=target
   result.append({'op':op,'params':p})
  def order(call):
   op=call['op'];target=call['params'].get('target')
   return (2,['dehaze','clarity'].index(op),'' if target is None else target) if op in TOOL_VERSIONS else (1 if target is not None else 0,self.legacy_order.index(op),'' if target is None else target)
  normalized=[{'op':'mask','params':{'name':name,'spec':specs[name]}} for name in sorted(specs)]+sorted(result,key=order)
  definitions(normalized)  # Normalization may expand defaults; recheck actual caps.
  return normalized

 def recipe(self,calls,template):
  prepared=copy.deepcopy(template);old=[]
  for call in calls:
   p=copy.deepcopy(call['params']);p.pop('target',None)
   if call['op']=='look':
    resource=self.look_catalog[p['name']];prepared['jpeg_look']=resource['xml'];prepared['look_xml']=None;prepared['look']=None;p['name']=resource['raw_name']
   old.append({'op':call['op'],'params':p})
  # Only explicit resources survive; no active hidden source settings/elements.
  prepared['elements']={};prepared['notes']=[]
  return materialize_legacy_actions(old,prepared)

class PolicyContext:
 def __init__(self,renderer,source,template,source_id):
  self.renderer=renderer;self.frame=CanonicalWorkframe.from_source(source,source_id=source_id)
  self.template=copy.deepcopy(template);self.identity=copy.deepcopy(renderer.identity)
  keys=['contract_version','executor_bundle_sha256','preprocess_sha256','action_order_sha256','resolution_policy_sha256','mask_policy_sha256','calibration_sha256','canonical_context_long_edge','tool_versions','legacy_op_order','new_tool_order']
  self._unit_identity={k:self.identity[k] for k in keys}
  self._bases=OrderedDict();self._masks=OrderedDict();self._dehaze=OrderedDict();self._operators=OrderedDict()

 def _registry(self,specs):
  key=digest(specs)
  if key not in self._masks:
   self._masks[key]=MaskRegistry(self.frame,specs)
   if len(self._masks)>2:self._masks.popitem(last=False)
  self._masks.move_to_end(key);return self._masks[key]

 def _legacy(self,x,calls):
  recipe=self.renderer.recipe(calls,self.template);y,receipt=legacy.render(x,recipe,self.renderer.F)
  if y.shape!=x.shape or not np.isfinite(y).all():raise ValueError('invalid legacy primitive output')
  if {'dehaze','clarity'}.intersection(receipt['stages']):raise RuntimeError('old new-tool operator entered v3')
  return np.asarray(np.clip(y,0,1),np.float32),receipt

 def _operator(self,x,call):
  # A local-coordinate trial often reuses unchanged prefix layers. Cache exact
  # immutable full outputs, never a rounded slider/input or an already-masked
  # result. This context already pins the source and complete executor identity.
  key=(pixel_sha256(x),digest(call))
  if key not in self._operators:
   output,receipt=self._uncached_operator(x,call)
   output=np.array(output,np.float32,copy=True);output.setflags(write=False)
   self._operators[key]=(output,copy.deepcopy(receipt))
   if len(self._operators)>8:self._operators.popitem(last=False)
  self._operators.move_to_end(key)
  output,receipt=self._operators[key]
  return output,copy.deepcopy(receipt)

 def _uncached_operator(self,x,call):
  op=call['op'];p=call['params']
  physical=None
  if op in TOOL_VERSIONS:
   action={'tool':op,'version':TOOL_VERSIONS[op],**{k:v for k,v in p.items() if k!='target'}}
   physical=to_strength_actions([action],self._unit_identity,contract_version=CONTRACT_VERSION)[0]
  if op=='dehaze':
   if p['amount']==0:return x.copy(),{'tool':op,'amount':0,'version':TOOL_VERSIONS[op]}
   key=(pixel_sha256(x),p['color'])
   if key not in self._dehaze:
    self._dehaze[key]=dehaze_v2.prepare(x,p['color'])
    if len(self._dehaze)>4:self._dehaze.popitem(last=False)
   self._dehaze.move_to_end(key);prepared=self._dehaze[key]
   return prepared.apply(physical['strength']),{'tool':op,'amount':p['amount'],**prepared.receipt()}
  if op=='clarity':return clarity_v2.process(x,physical['strength']),{'tool':op,'amount':p['amount'],'version':TOOL_VERSIONS[op]}
  return self._legacy(x,[call])

 def render(self,calls,export=False,output_shape=None):
  if effective_configuration(self.renderer.F)!=self.identity['bundle_manifest']['effective_configuration']:raise ValueError('effective renderer configuration changed')
  calls=self.renderer.normalize(calls);specs,body=definitions(calls);registry=self._registry(specs)
  globals_=[c for c in body if c['op'] not in TOOL_VERSIONS and 'target' not in c['params']]
  layers=[c for c in body if c not in globals_];key=digest(globals_)
  if key not in self._bases:
   self._bases[key]=self._legacy(self.frame.canonical_rgb,globals_)
   if len(self._bases)>2:self._bases.popitem(last=False)
  self._bases.move_to_end(key);x,base_receipt=self._bases[key];x=x.copy()
  state=LayeredExport(self.frame,x,output_shape,reconstruction=self.renderer.reconstruction,base_receipt=base_receipt) if export else None
  if not export and output_shape is not None and tuple(output_shape)!=x.shape[:2]:raise ValueError('output geometry requires export=True')
  records=[]
  for i,call in enumerate(layers):
   before=x;full,tool_receipt=self._operator(before,call);target=call['params'].get('target')
   mask=None if target is None else registry.canonical(target)
   x=blend(before,full,mask)
   if not np.isfinite(x).all():raise ValueError('nonfinite policy layer')
   record={'index':i,'call':call,'before_sha256':pixel_sha256(before),'after_sha256':pixel_sha256(x),'tool':tool_receipt}
   if export:
    binding=None if target is None else MaskBinding.from_native(self.frame,registry.native(target),mask_id=target)
    _,record['native_export']=state.apply_layer(full,layer_id=str(i)+':'+call['op']+':'+str(target),before_sha256=pixel_sha256(state.canonical),mask_binding=binding,tool_receipt=tool_receipt)
    if not np.array_equal(x,state.canonical):raise RuntimeError('canonical/export layer execution differs')
   records.append(record)
  output=state.output() if export else x
  receipt={'version':VERSION,'contract':CONTRACT,'executor_identity_sha256':digest(self.identity),'frame':self.frame.receipt(),'model_calls':calls,'program_sha256':digest(calls),
    'base':base_receipt,'layers':records,'masks':registry.receipt(),'canonical_output_sha256':pixel_sha256(x),'output_sha256':pixel_sha256(output),'export':None if state is None else state.receipt()}
  return output,receipt

 def state(self):return PolicyState(self)

class PolicyState:
 def __init__(self,context):self.context=context;self.calls=[]
 def propose(self,updates):
  # Each partial call is validated after merging into the actual mask registry;
  # a target update may refer to a previously defined target, never hidden data.
  if not isinstance(updates,(list,tuple)) or len(updates)>MAX_CALLS or len(canonical(updates))>MAX_PROGRAM_BYTES:raise ValueError('invalid update payload')
  merged={}
  def key(c):
   if not isinstance(c,dict) or set(c)!={'op','params'} or not isinstance(c['op'],str) or not isinstance(c['params'],dict):raise ValueError('invalid update call')
   target=c['params'].get('name') if c['op']=='mask' else c['params'].get('target')
   if target is not None and not isinstance(target,str):raise ValueError('target/name must be a string')
   return (c['op'],target)
  for call in self.calls:merged[key(call)]=copy.deepcopy(call)
  seen=set()
  for call in updates:
   k=key(call)
   if k in seen:raise ValueError('duplicate update control')
   seen.add(k);previous=merged.get(k,{}).get('params',{})
   merged[k]=copy.deepcopy(call) if call['op']=='mask' else {'op':call['op'],'params':{**previous,**copy.deepcopy(call['params'])}}
  calls=list(merged.values());calls=[c for c in calls if c['op']=='mask']+[c for c in calls if c['op']!='mask']
  return self.context.renderer.normalize(calls)

 def step(self,updates,export=False,output_shape=None):
  normalized=self.propose(updates);result=self.context.render(normalized,export,output_shape)
  self.calls=normalized
  return result
