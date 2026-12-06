"""Active common SFT/RL action renderer: physical Dehaze + local-Laplacian Clarity.

Native recipes are source evidence; new-unit actions are actual execution inputs.
See TRAINING_RENDERER_MIGRATION_20261023 decisions1–4. No training is launched.
"""
import copy,hashlib,json,re,importlib.util,os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import jpath_fast as legacy
from algorithmic_tools_20261022.colored_v2 import dehaze_v2
from algorithmic_tools_20261022.resolution_v2 import clarity_v2
from algorithmic_tools_20261022.resolution_v2.context import CanonicalWorkframe,pixel_sha256,mask_input

VERSION='training-renderer/20261023-algorithmic-v2'
TOOL_VERSIONS={'dehaze':dehaze_v2.VERSION,'clarity':clarity_v2.VERSION}
NATIVE_GLOBAL={'Dehaze','Clarity2012'}
NATIVE_LOCAL={'LocalDehaze','LocalClarity2012','LocalClarity'}
_ACTIVE_BUNDLE_SHA=None

def opencv_runtime_configuration():
 """Core §13.1/adopted identity gate: bind actual numerical backend flags.

 Optimized OpenCV paths can differ by float32 ulps with valid buffer layouts.
 Choosing an optimization mode is explicit caller configuration, not an
 implicit renderer change. Every selected mode and later drift must be bound.
 """
 import cv2
 ipp=getattr(cv2,'ipp',None)
 return {'optimized':bool(cv2.useOptimized()),'threads':int(cv2.getNumThreads()),
         'opencl':bool(cv2.ocl.useOpenCL()),
         'ipp':None if ipp is None or not hasattr(ipp,'useIPP') else bool(ipp.useIPP()),
         'ipp_not_exact':None if ipp is None or not hasattr(ipp,'useIPP_NotExact') else bool(ipp.useIPP_NotExact())}

def effective_configuration(F):
 import curves,jpath_masks
 local=next((str(Path(d).resolve()) for d in [os.environ.get('JPATH_LOCAL_DIR'),getattr(F,'dir',None)] if d and (Path(d)/'local_manifest.json').exists()),None)
 return {'vignette_mode':legacy.VIGNETTE_MODE,'grain_texture':legacy.rr.JPATH_GRAIN_TEXTURE,
         'curve_spline':curves.SPLINE,'curve_master':curves.MASTER,'curve_fit':str(curves.FIT),
         'local_pix_after':list(jpath_masks.PIX_STAGE_AFTER),'local_model_dir':local,
         'use_chart_prior':os.environ.get('USE_PRIOR','1')!='0',
         'opencv':opencv_runtime_configuration()}

def digest(value):
 from action_units_v2.contract import digest as canonical_digest
 return canonical_digest(value)

def native_tool_values(recipe):
 settings=recipe.get('settings',{})
 return {k:float(settings.get(k,0)) for k in sorted(NATIVE_GLOBAL)}

def legacy_scaffold(recipe):
 """Explicit migration helper; the active renderer itself refuses mixed units."""
 clean=copy.deepcopy(recipe);values=native_tool_values(clean)
 for name in NATIVE_GLOBAL:clean.setdefault('settings',{}).pop(name,None)
 # Local conversion needs explicit per-mask evidence. Never silently strip it.
 _refuse_native_tools(clean)
 return clean,values

def _refuse_native_tools(recipe):
 for name,value in native_tool_values(recipe).items():
  if not np.isfinite(value) or value!=0:raise ValueError(f'native {name} must be converted to new action units')
 for correction in (recipe.get('local') or {}).get('corrections',[]):
  for name in NATIVE_LOCAL:
   if float((correction.get('sliders') or {}).get(name,0))!=0:raise ValueError(f'native local {name} needs explicit per-mask conversion')
 # An opaque correction-group element cannot be presumed to contain no old
 # Dehaze/Clarity. The caller must attach and parse its executable local data.
 groups={'MaskGroupBasedCorrections','GradientBasedCorrections','CircularGradientBasedCorrections','PaintBasedCorrections'}
 if groups.intersection(recipe.get('elements',{})) and 'local' not in recipe:
  raise ValueError('local elements need parsed/executable corrections before unit conversion')

def materialize_legacy_actions(actions,template):
 """Build native-other controls from model calls; template supplies resources.

 No active hidden settings are inherited from the source target recipe. A look
 or parsed local payload must be explicit and executable; opaque counts fail.
 """
 recipe=legacy.rr.recipe_from_settings({});recipe['notes']=copy.deepcopy(template.get('notes',[]))
 recipe['elements']={k:v for k,v in (template.get('elements') or {}).items() if k not in {'MaskGroupBasedCorrections','GradientBasedCorrections','CircularGradientBasedCorrections','PaintBasedCorrections'}}
 for call in actions:
  op=call['op'];params=copy.deepcopy(call['params'])
  if op in {'dehaze','clarity'}:raise ValueError('new tools cannot enter the legacy action lane')
  if op=='look':
   if set(params)-{'name','amount','OverrideLookVignette'}:raise ValueError('unsupported look parameter')
   payload=template.get('jpeg_look') or template.get('look_xml')
   if not payload or not isinstance(payload,str):raise ValueError('look needs a registered source resource')
   match=re.search(r'crs:Name="([^"]*)"',payload)
   if not match or match.group(1)!=params.get('name'):raise ValueError('look resource/name mismatch')
   amount=float(params.get('amount',1))
   if not np.isfinite(amount) or not 0<=amount<=2:raise ValueError('look amount outside supported[0,2]')
   if re.search(r'crs:Amount="[^"]*"',payload):payload=re.sub(r'crs:Amount="[^"]*"',lambda m:f'crs:Amount="{amount:.12g}"',payload,count=1)
   else:payload=payload.replace('<rdf:Description',f'<rdf:Description crs:Amount="{amount:.12g}"',1)
   recipe['jpeg_look']=payload
   if 'OverrideLookVignette' in params:recipe['settings']['OverrideLookVignette']=params['OverrideLookVignette']
  elif op=='local':
   if set(params)-{'corrections','tables'} or not isinstance(params.get('corrections'),list):raise ValueError('local calls require executable parsed corrections, not opaque element counts')
   recipe['local']=params
  else:
   stage=legacy.rr.STAGE.get(op)
   if stage is None:raise ValueError('unsupported legacy action family')
   allowed={k for k in stage.keys if not k.startswith('_')}
   if op=='wb':allowed-={'dmired','dtint'}
   if set(params)-allowed:raise ValueError(f'unsupported {op} parameter')
   recipe['settings'].update(params)
 _refuse_native_tools(recipe)
 return recipe

DEFAULT_RECONSTRUCTION='projected_headroom_aligned'

def identity(F,calibration_sha256=None,targets=None,reconstruction=DEFAULT_RECONSTRUCTION,source_admission_registry_sha256=None):
 from action_units_v2 import CONTRACT_VERSION
 here=Path(__file__).resolve().parent;root=here/'algorithmic_tools_20261022'
 names=[Path(__file__),here/'jpath_fast.py',here/'recipe_renderer.py',root/'colored_v2/dehaze_v2.py',root/'colored_v2/planes.py',root/'resolution_v2/context.py',root/'resolution_v2/clarity_v2.py',root/'clarity/clarity.py']
 for name in ['jpath_fast_fit.py','jpath_ops.py','jpath_looks.py','jpath_fast_vignette.py','jpath_tone_stack.py','jpath_masks.py','local_xmp.py','training_renderer_io.py']:
  if (here/name).exists():names.append(here/name)
 if (root/'resolution_v2/projection.py').exists():names.append(root/'resolution_v2/projection.py')
 names+=sorted((here/'action_units_v2').glob('*.py'))
 names+=sorted((root/'resolution_v2').glob('*.py'))
 names+=sorted(root.rglob('*.py'))
 # Bind the surrounding measured-operator implementation as well as the new
 # cores. Modules resolved outside this directory are recorded explicitly.
 names+=sorted(here.glob('*.py'))
 names+=sorted((here/'range_v4').glob('*.py'))
 code={str(p.relative_to(here)):legacy.rr.file_sha256(p) for p in set(names)}
 for module in ['fit_point_ops','xtools_data','charts','common','jpath_fit','curves','sharpen','grain','tone_final','looks']:
  spec=importlib.util.find_spec(module)
  if spec and spec.origin and Path(spec.origin).is_file():code['resolved/'+module]=legacy.rr.file_sha256(spec.origin)
 resources={'fast_models':Path(F.dir),'analytic_exposure_curve':here/'range_v4/vendor/acr3_curve.json'}
 resources['parametric_curve']=here/'param_curve_fit.json'
 effective=effective_configuration(F)
 if effective['local_model_dir']:resources['active_local_model']=Path(effective['local_model_dir'])
 for key,value in F.models.p.items():
  if key=='xtools_root':
   r=Path(value)
   for name in ['charts.npz','point','sharpen','grain']:resources['xtools/'+name]=r/name
  else:resources[key]=Path(value)
 numeric={}
 for key,path in sorted(resources.items()):
  files=[path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file() and p.suffix in {'.json','.npz','.npy','.pt','.pkl'}) if path.is_dir() else []
  numeric[key]={str(p.relative_to(path)) if path.is_dir() else p.name:legacy.rr.file_sha256(p) for p in files}
 import cv2,PIL,sys
 import scipy
 bundle={'code':code,'resources':numeric,'configured_resources':{k:str(v) for k,v in sorted(resources.items())},'effective_configuration':effective,'runtime':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'opencv':cv2.__version__,'opencv_build_sha256':hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),'opencv_cpu_features':cv2.getCPUFeaturesLine(),'pillow':PIL.__version__,'platform':sys.platform}}
 # Native JPEG source annotations place a creative-look call after WB. Calls
 # set absolute controls; the recipe planner owns the measured pixel order,
 # including placement conditional on the registered look resource.
 legacy_order=['wb','look']+[st.name for st in legacy.rr.STAGES if st.name not in {'wb','look','dehaze','clarity'}]+['local']
 from training_renderer_io import VERSION as decode_version
 preprocessing={'color':'oriented 8-bit sRGB float32[0,1]','decode_version':decode_version,'decode_code_sha256':legacy.rr.file_sha256(here/'training_renderer_io.py'),'canonical_long_edge':512,'resize':'area down/cubic up, aspect-rounded, source-bound CanonicalWorkframe','geometry':'explicit EXIF and ICC conversion at byte input; no implicit crop'}
 resolution={'context_version':'canonical-workframe/20261022-v2','canonical':512,'export':reconstruction,'source_bound':True}
 masks={'canonical_actions':'named target at canonical HxW; full-context effect blended by mask','export':'whole-program targeted export refused until per-layer target-grid reconstruction is implemented; standalone explicit-grid export remains separate','native_local_new_tools':'requires explicit per-mask calibrated conversion; no legacy fallback'}
 result={'contract_version':CONTRACT_VERSION,'executor_version':VERSION,'executor_bundle_sha256':digest(bundle),'preprocess_sha256':digest(preprocessing),'action_order_sha256':digest({'legacy':legacy_order,'new':['dehaze','clarity'],'targets':'global then sorted registered names'}),'resolution_policy_sha256':digest(resolution),'mask_policy_sha256':digest(masks),'calibration_sha256':calibration_sha256,'canonical_context_long_edge':512,'tool_versions':TOOL_VERSIONS,'legacy_op_order':legacy_order,'new_tool_order':['dehaze','clarity'],'target_execution_order':[None,*sorted(targets or {})],'resolution_policy':resolution,'preprocessing':preprocessing,'bundle_manifest':bundle,'mask_policy':masks}
 if targets:result['targets']=targets
 if source_admission_registry_sha256 is not None:
  from action_units_v2.contract import require_sha
  result['source_admission_registry_sha256']=require_sha(source_admission_registry_sha256,'source_admission_registry_sha256')
 return result

class PreparedProgram:
 def __init__(self,frame,base,legacy_receipt,executor_identity,targets=None):
  self.frame=frame;self.base=np.array(base,np.float32,copy=True);self.base.setflags(write=False);self.legacy_receipt=legacy_receipt;self.identity=executor_identity;self.targets=targets or {}
  self._dehaze_cache=OrderedDict()

 def render(self,actions,output_shape=None,reconstruction=None,export=False):
  from action_units_v2 import to_strength_actions,CONTRACT_VERSION
  converted=to_strength_actions(actions,self.identity,contract_version=CONTRACT_VERSION)
  if export and any('target' in action for action in converted):
   raise ValueError('whole-program masked export needs explicit per-layer target-grid reconstruction; canonical masked SFT/RL is supported')
  expected_reconstruction=self.identity['resolution_policy']['export']
  reconstruction=expected_reconstruction if reconstruction is None else reconstruction
  if reconstruction!=expected_reconstruction:raise ValueError('export reconstruction differs from pinned executor identity')
  x=self.base.copy();receipts=[]
  for action in converted:
   tool=action['tool'];mask=None;target=action.get('target')
   if target is not None:
    if target not in self.targets:raise ValueError('unresolved action target')
    mask=mask_input(self.targets[target],x.shape[:2]);binding=(self.identity.get('targets') or {}).get(target)
    if binding is None or binding['mask_sha256']!=pixel_sha256(mask):raise ValueError('target mask identity mismatch')
   if action['strength']==0:
    extra={'version':TOOL_VERSIONS[tool],'identity':True}
   elif tool=='dehaze':
    color=action.get('color',1.)
    key=(pixel_sha256(x),float(color))
    if key not in self._dehaze_cache:
     self._dehaze_cache[key]=dehaze_v2.prepare(x,color)
     # PLACEHOLDER bounded cache: eight contexts avoid trajectory-length memory
     # growth while reusing the small calibration color grid (decision5).
     if len(self._dehaze_cache)>8:self._dehaze_cache.popitem(last=False)
    self._dehaze_cache.move_to_end(key)
    prepared=self._dehaze_cache[key];x=prepared.apply(action['strength'],mask);extra=prepared.receipt()
   else:x=clarity_v2.process(x,action['strength'],mask);extra={'version':clarity_v2.VERSION}
   receipts.append({**action,**extra})
  receipt={'renderer_version':VERSION,'executor_identity_sha256':digest(self.identity),'context':self.frame.receipt(),'legacy':self.legacy_receipt,'canonical_legacy_base_sha256':pixel_sha256(self.base),'actions':receipts,'canonical_output_sha256':pixel_sha256(x),'placement':'native-other legacy scaffold then new Dehaze/Clarity, all in one canonical frame'}
  if export:
   output,export_receipt=self.frame.export(x,output_shape,reconstruction=reconstruction,return_receipt=True);receipt['export']=export_receipt
  else:
   if output_shape is not None and tuple(output_shape)!=x.shape[:2]:raise ValueError('noncanonical output requires explicit export=True')
   output=x
  return output,receipt

class TrainingRenderer:
 def __init__(self,F,calibration_sha256=None,reconstruction=DEFAULT_RECONSTRUCTION,source_admission_registry_sha256=None):
  global _ACTIVE_BUNDLE_SHA
  self.F=F;self.reconstruction=reconstruction;self.identity=identity(F,calibration_sha256,reconstruction=reconstruction,source_admission_registry_sha256=source_admission_registry_sha256)
  # The measured legacy helpers contain process-global LUT/prior caches. Use a
  # fresh worker for another bundle instead of allowing cross-config cache reuse.
  current=self.identity['executor_bundle_sha256']
  if _ACTIVE_BUNDLE_SHA is not None and current!=_ACTIVE_BUNDLE_SHA:raise ValueError('different renderer bundle in this process; start a fresh worker to avoid legacy cache reuse')
  _ACTIVE_BUNDLE_SHA=current

 def prepare(self,source_rgb,legacy_recipe,source_id=None,mask_inputs=None,targets=None):
  if effective_configuration(self.F)!=self.identity['bundle_manifest']['effective_configuration']:raise ValueError('active renderer configuration changed; restart with a newly pinned identity')
  _refuse_native_tools(legacy_recipe)
  frame=CanonicalWorkframe.from_source(source_rgb,long_edge=512,source_id=source_id)
  target_arrays={};target_identities={}
  for name,value in (targets or {}).items():
   m=mask_input(value,frame.canonical_rgb.shape[:2]);target_arrays[name]=m.copy();target_identities[name]={'mask_sha256':pixel_sha256(m),'geometry_sha256':digest({'shape':list(m.shape),'context':frame.receipt()})}
  current_identity=copy.deepcopy(self.identity)
  if target_identities:
   current_identity['targets']=target_identities
   current_identity['target_execution_order']=[None,*sorted(target_identities)]
  base,receipt=legacy.render(frame.canonical_rgb,copy.deepcopy(legacy_recipe),self.F,masks=mask_inputs)
  if base.shape!=frame.canonical_rgb.shape or not np.isfinite(base).all():raise ValueError('legacy scaffold produced invalid shape or nonfinite output')
  if {'dehaze','clarity'}.intersection(receipt['stages']):raise RuntimeError('legacy Dehaze/Clarity entered training execution')
  return PreparedProgram(frame,np.clip(base,0,1),receipt,current_identity,target_arrays)

 def render(self,source_rgb,program,**kwargs):
  from action_units_v2 import CONTRACT_VERSION,compile_model_actions
  if program.get('contract_version')!=CONTRACT_VERSION:raise ValueError('unsupported training program contract')
  _refuse_native_tools(program['legacy_recipe'])
  compiled=compile_model_actions(program['legacy_actions'],self.identity)
  if compiled['actions']:raise ValueError('new tools cannot enter the legacy action lane')
  recipe=materialize_legacy_actions(compiled['legacy_actions'],program['legacy_recipe'])
  prepared=self.prepare(source_rgb,recipe,source_id=program.get('source_id'),targets=kwargs.pop('targets',None),mask_inputs=kwargs.pop('mask_inputs',None))
  return prepared.render(program['actions'],reconstruction=self.reconstruction,**kwargs)

class RLState:
 """Absolute controls relative to the original source, rerendered through SFT's path.

 Repeating an action is idempotent. Values are never added to already-edited
 pixels. The policy need not predict hashes or versions; the pinned registry
 supplies them when model calls are compiled.
 """
 def __init__(self,prepared,actions=()):
  from action_units_v2 import execution_actions
  self.prepared=prepared;self.actions=execution_actions(actions,prepared.identity)
 def step(self,actions):
  from action_units_v2 import execution_actions
  actions=execution_actions(actions,self.prepared.identity)
  merged={(a['tool'],a.get('target')):dict(a) for a in self.actions}
  for action in actions:merged[(action['tool'],action.get('target'))]=dict(action)
  order=self.prepared.identity['new_tool_order'];targets=self.prepared.identity['target_execution_order']
  proposed=sorted(merged.values(),key=lambda a:(order.index(a['tool']),targets.index(a.get('target'))))
  result=self.prepared.render(proposed)
  self.actions=proposed
  return result

class ModelEditingState:
 """Full policy-call RL state, including other tools, using the SFT executor.

 Calls set absolute controls. Updating another control reconstructs the legacy
 scaffold from all current model calls and rerenders from the original source.
 Two cached bases bound memory; new-tool caches are bounded inside each base.
 """
 def __init__(self,renderer,source_rgb,resource_recipe,source_id=None,targets=None,mask_inputs=None):
  _refuse_native_tools(resource_recipe)
  self.renderer=renderer;self.source=np.array(source_rgb,np.float32,copy=True);self.source.setflags(write=False)
  self.resources=copy.deepcopy(resource_recipe);self.source_id=source_id;self.targets=targets;self.mask_inputs=mask_inputs
  neutral=materialize_legacy_actions([],self.resources)
  initial=renderer.prepare(self.source,neutral,source_id,mask_inputs,targets)
  self.identity=initial.identity;self.calls=[];self._bases=OrderedDict([(digest([]),initial)])

 def step(self,calls):
  from action_units_v2 import compile_model_actions
  # Validate even partial updates before touching persistent state.
  incoming=compile_model_actions(calls,self.identity)
  normalized=incoming['legacy_actions']+[{'op':a['tool'],'params':{k:v for k,v in a.items() if k not in ('tool','version')}} for a in incoming['actions']]
  def key(call):return call['op'],call['params'].get('target') if call['op'] in TOOL_VERSIONS else None
  merged={key(call):copy.deepcopy(call) for call in self.calls}
  for call in normalized:
   k=key(call);previous=merged.get(k,{}).get('params',{})
   merged[k]={'op':call['op'],'params':{**previous,**call['params']}}
  legacy_order=self.identity['legacy_op_order'];new_order=self.identity['new_tool_order'];target_order=self.identity['target_execution_order']
  def order(call):
   return (1,new_order.index(call['op']),target_order.index(call['params'].get('target'))) if call['op'] in TOOL_VERSIONS else (0,legacy_order.index(call['op']),0)
  proposed=sorted(merged.values(),key=order);compiled=compile_model_actions(proposed,self.identity)
  base_key=digest(compiled['legacy_actions'])
  if base_key not in self._bases:
   recipe=materialize_legacy_actions(compiled['legacy_actions'],self.resources)
   prepared=self.renderer.prepare(self.source,recipe,self.source_id,self.mask_inputs,self.targets)
   if prepared.identity!=self.identity:raise ValueError('RL source/target identity changed')
   self._bases[base_key]=prepared
   if len(self._bases)>2:self._bases.popitem(last=False)
  self._bases.move_to_end(base_key)
  result=self._bases[base_key].render(compiled['actions'])
  self.calls=proposed
  return result
