"""Fit and verify new-unit labels against real, hash-verified training sources.

This is executor conversion admission. Corpus dedup/split, prompt, and outcome
quality gates remain separate; running this module does not launch training.
"""
import copy,json
from pathlib import Path
import numpy as np
from action_units_v2 import (digest,canonical,bind,make_program,calibrated_sidecar,
                             model_target,compile_model_actions,admit)
from algorithmic_tools_20261022.resolution_v2.context import resize,pixel_sha256
from training_renderer import (TrainingRenderer,RLState,ModelEditingState,legacy_scaffold,
                               materialize_legacy_actions,TOOL_VERSIONS)
from training_renderer_io import decode_srgb
from training_scope import native_has_heal_remove,exclusion_reason
from recipe_renderer import file_sha256

# Engineering search policy, not Adobe slider conversion. Freeze before fitting.
# Native values determine only whether a tool is present and its sign. Their
# magnitudes never initialize, scale, or supervise the new normalized amount.
PROTOCOL={'version':'inverse-new-units/20261023-v1','objective':'canonical sRGB mean squared error',
          'amount_grid':[0,.2,.4,.6,.8,1.], 'color_grid':[0,.5,1.],
          'coordinate_passes':2,'refine_offsets':[-.1,-.05,0,.05,.1],
          'inactive_native_tool':'remain absent','sign':'native active sign only',
          'acceptance':'finite; no worse than zero-new-tool scaffold; exact SFT/RL replay',
          'scope':'global, aligned JPEG-origin only; other actions preserved',
          'quality_admission':'separate and pending'}

def calibration_sha256():
 return digest({'protocol':PROTOCOL,'implementation_sha256':file_sha256(__file__)})

def read_json(path):return json.loads(Path(path).read_text())
def write_json(path,value):Path(path).write_bytes(canonical(value)+b'\n')
def mse(a,b):return float(np.mean((np.asarray(a,np.float64)-b)**2))

def _safe(root,name):
 path=(root/name).resolve()
 if not path.is_relative_to(root.resolve()):raise ValueError('artifact path escapes source directory')
 return path

def verify_source(root,registry):
 """Read and verify every retained native XMP before decoding either image."""
 root=Path(root);row=read_json(root/'native_candidate_row.json');receipt=read_json(root/'staging_receipt.json')
 if exclusion_reason(row):raise ValueError('excluded native source')
 if row['source_domain']!='rendered_proxy' or row['split']!='train':raise ValueError('pilot requires JPEG-origin train source')
 if registry.get('schema')!='training-source-registry/1':raise ValueError('current source admission registry required')
 excluded=set(registry['evaluation_family_ids'])|set(registry['renderer_fit_ids'])
 if any(row.get(key) in excluded for key in ['pair_id','family_id','asset_id']) or row['flags'].get('renderer_fit_family') is True:raise ValueError('evaluation/renderer-fit source refused before image decode')
 for name,expected in receipt['files'].items():
  path=_safe(root,name)
  if path.stat().st_size!=expected['bytes'] or file_sha256(path)!=expected['sha256']:raise ValueError('source artifact bytes differ: '+name)
 source=read_json(root/'source_binding.json');inventory=source['native_settings_inventory']
 if digest(inventory)!=row['source_build']['native_settings_inventory_sha256']:raise ValueError('native inventory hash differs')
 verified=set()
 for resource in inventory['native_xml_resources']:
  sha=resource['object']['sha256'];path=root/'native_xml'/f'{sha}.xmp'
  if file_sha256(path)!=sha or path.stat().st_size!=resource['object']['bytes']:raise ValueError('native XMP bytes differ')
  if native_has_heal_remove(path.read_bytes()):raise ValueError('whole native source excluded by scope')
  verified.add(sha)
 if verified!=set(row['source_build']['all_native_xml_sha256_verified']):raise ValueError('retained native XMP set differs')
 if not verified or not {row['r2']['before_xmp']['sha256'],row['r2']['after_xmp']['sha256']}<=verified:raise ValueError('native before/after settings missing from parsed scope inventory')
 for filename,expected in [('before.jpg',row['r2']['before_jpg']['sha256']),('final.jpg',row['r2']['final_jpg']['sha256']),('before_xmp.xmp',row['r2']['before_xmp']['sha256']),('after_xmp.xmp',row['r2']['after_xmp']['sha256']),('translated.xmp',row['label']['lr_jpeg_xmp_sha256'])]:
  if file_sha256(root/filename)!=expected:raise ValueError('source manifest differs: '+filename)
 flags=row['flags']
 if flags.get('framing_matches') is not True or flags.get('needs_homography') is not False or flags.get('has_masks') is not False or flags.get('has_local_edits') is not False:raise ValueError('geometry/local conversion pending')
 return row

def inputs(root,renderer,registry):
 if renderer.identity.get('source_admission_registry_sha256')!=digest(registry):raise ValueError('source admission registry changed')
 root=Path(root);row=verify_source(root,registry)
 source=decode_srgb(root/'before.jpg');target=decode_srgb(root/'final.jpg')
 if source.shape!=target.shape:raise ValueError('source/target geometry differs; explicit conversion needed')
 translated=read_json(root/'translated_recipe.json');scaffold,values=legacy_scaffold(translated)
 native_actions=row['label']['action'];other=[a for a in native_actions if a['op'] not in TOOL_VERSIONS]
 recipe=materialize_legacy_actions(other,scaffold)
 prepared=renderer.prepare(source,recipe,source_id=row['pair_id'])
 # Compare actual execution with the stripped native scaffold. Missing hidden
 # defaults/resources are a materialization failure, never quietly inherited.
 comparison=renderer.prepare(source,scaffold,source_id=row['pair_id'])
 if not np.array_equal(prepared.base,comparison.base):raise ValueError('other-action model calls do not reproduce native scaffold')
 return row,source,resize(target,prepared.base.shape[:2]),prepared,recipe,other,values

def _actions(amounts,color):
 return [{'tool':tool,'amount':amount,'version':TOOL_VERSIONS[tool],**({'color':color} if tool=='dehaze' else {})} for tool,amount in amounts.items()]

def fit(prepared,target,values,active_tools):
 """Deterministic bounded per-pair inverse fit; never modifies renderer code."""
 active={tool:float(values[key]) for tool,key in [('dehaze','Dehaze'),('clarity','Clarity2012')] if tool in active_tools and values[key]!=0}
 amounts={tool:0. for tool in active};color=1.;trace=[];cache={}
 baseline=mse(prepared.base,target)
 def evaluate(a,c):
  actions=_actions(a,c);key=digest(actions)
  if key not in cache:
   output,_=prepared.render(actions);loss=mse(output,target)
   if not np.isfinite(output).all() or not np.isfinite(loss):raise ValueError('nonfinite inverse fit')
   cache[key]=(loss,actions)
   trace.append({'actions':actions,'mse':loss,'trial':len(trace)})
  return cache[key][0]
 best=evaluate(amounts,color)
 for _ in range(PROTOCOL['coordinate_passes']):
  for tool,native in active.items():
   candidates=[]
   for magnitude in PROTOCOL['amount_grid']:
    for candidate_color in PROTOCOL['color_grid'] if tool=='dehaze' else [color]:
     a={**amounts,tool:float(np.sign(native)*magnitude)}
     candidates.append((evaluate(a,candidate_color),a,candidate_color))
   loss,a,c=min(candidates,key=lambda v:v[0])
   if loss<best:best,amounts,color=loss,a,c
 for tool,native in active.items():
  center=abs(amounts[tool]);candidates=[]
  for magnitude in sorted({float(np.clip(center+d,0,1)) for d in PROTOCOL['refine_offsets']}):
   for c in PROTOCOL['color_grid'] if tool=='dehaze' else [color]:
    a={**amounts,tool:float(np.sign(native)*magnitude)};candidates.append((evaluate(a,c),a,c))
  loss,a,c=min(candidates,key=lambda v:v[0])
  if loss<best:best,amounts,color=loss,a,c
 actions=_actions(amounts,color);output,_=prepared.render(actions)
 if mse(output,target)>baseline+1e-12:raise ValueError('fit is worse than zero-new-tool baseline')
 return actions,output,{'protocol':PROTOCOL,'calibration_sha256':calibration_sha256(),'trace':trace,
                       'selected_actions':actions,'baseline_mse':baseline,'selected_mse':mse(output,target)}

def calibrate(root,destination,renderer,registry):
 root=Path(root);destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
 row,source,target,prepared,recipe,other,values=inputs(root,renderer,registry)
 actions,output,fit_record=fit(prepared,target,values,{a['op'] for a in row['label']['action']});identity=prepared.identity
 if identity.get('source_admission_registry_sha256')!=digest(registry):raise ValueError('registry not pinned')
 binding=bind(row,identity);program=make_program(recipe,other,actions,identity)
 fit_record.update(binding_sha256=binding['binding_sha256'],program_sha256=digest(program))
 write_json(destination/'fit.json',fit_record)
 replay,receipt=prepared.render(actions);rl=RLState(prepared);rl_output,_=rl.step(actions);repeat,_=rl.step(actions)
 if not np.array_equal(output,replay) or not np.array_equal(output,rl_output) or not np.array_equal(output,repeat):raise ValueError('SFT/RL replay differs')
 np.savez_compressed(destination/'replay.npz',canonical_input=prepared.frame.canonical_rgb,canonical_target=target,canonical_output=replay)
 write_json(destination/'render_receipt.json',receipt)
 evidence={'binding_sha256':binding['binding_sha256'],'program_sha256':digest(program),
           'executor_identity_sha256':digest(identity),'calibration_sha256':calibration_sha256(),
           'source_before_sha256':binding['native_source']['before_jpg_sha256'],
           'source_final_sha256':binding['native_source']['final_jpg_sha256'],
           'fit_artifact_sha256':file_sha256(destination/'fit.json'),
           'replay_artifact_sha256':file_sha256(destination/'replay.npz'),
           'canonical_input_sha256':pixel_sha256(prepared.frame.canonical_rgb),
           'canonical_target_sha256':pixel_sha256(target),'canonical_output_sha256':pixel_sha256(replay),
           'accepted':True,'finite':True,'metrics':{'baseline_mse':fit_record['baseline_mse'],'fitted_mse':fit_record['selected_mse'],'sft_rl_max_error':float(np.max(np.abs(replay-rl_output)))},
           'artifacts':{'fit':'fit.json','replay':'replay.npz'}}
 sidecar=calibrated_sidecar(binding,recipe,other,actions,evidence)
 admit(sidecar,row,identity,admission_registry=registry)
 write_json(destination/'sidecar.json',sidecar)
 loaded=load_verified(root,destination,renderer,registry)
 write_json(destination/'model_target.json',loaded['model_target'])
 return {'pair_id':row['pair_id'],'native_values':values,'new_actions':actions,'metrics':evidence['metrics'],
         'program_sha256':digest(program),'executor_identity_sha256':digest(identity),
         'fit_trials':len(fit_record['trace']),'verified_replay':True,'full_training_admission':'pending corpus/prompt/quality gates'}

def load_verified(root,destination,renderer,registry):
 """The SFT conversion loader verifies real bytes and executes model calls.

 Hash-only metadata admission is deliberately insufficient at this boundary.
 The RL executor uses this same PreparedProgram and compiled normalized calls.
 """
 destination=Path(destination);row,source,target,prepared,recipe,other,values=inputs(root,renderer,registry)
 sidecar=read_json(destination/'sidecar.json');identity=prepared.identity
 admit(sidecar,row,identity,admission_registry=registry);evidence=sidecar['replay_evidence']
 files=evidence['artifacts'];fit_path=_safe(destination,files['fit']);replay_path=_safe(destination,files['replay'])
 if file_sha256(fit_path)!=evidence['fit_artifact_sha256'] or file_sha256(replay_path)!=evidence['replay_artifact_sha256']:raise ValueError('fit/replay artifact bytes differ')
 record=read_json(fit_path)
 if record['calibration_sha256']!=calibration_sha256() or record['protocol']!=PROTOCOL or record['program_sha256']!=sidecar['program_sha256'] or record['binding_sha256']!=sidecar['binding']['binding_sha256']:raise ValueError('fit protocol/program differs')
 calls=model_target(sidecar,row,identity,admission_registry=registry);compiled=compile_model_actions(calls,identity)
 rebuilt=materialize_legacy_actions(compiled['legacy_actions'],recipe)
 replay_prepared=renderer.prepare(source,rebuilt,source_id=row['pair_id'])
 output,_=replay_prepared.render(compiled['actions'])
 with np.load(replay_path,allow_pickle=False) as arrays:
  for name,actual in [('canonical_input',prepared.frame.canonical_rgb),('canonical_target',target),('canonical_output',output)]:
   if pixel_sha256(actual)!=evidence[name+'_sha256'] or not np.array_equal(actual,arrays[name]):raise ValueError('actual replay pixels differ: '+name)
 if record['selected_actions']!=compiled['actions'] or not np.isclose(record['selected_mse'],mse(output,target),rtol=0,atol=1e-12):raise ValueError('selected inverse fit differs')
 baseline=mse(prepared.base,target)
 if not np.isclose(record['baseline_mse'],baseline,rtol=0,atol=1e-12) or record['selected_mse']>baseline+1e-12:raise ValueError('inverse fit baseline/acceptance differs')
 for key,actual in [('baseline_mse',baseline),('fitted_mse',mse(output,target)),('sft_rl_max_error',0.)]:
  if not np.isclose(evidence['metrics'][key],actual,rtol=0,atol=1e-12):raise ValueError('recorded replay metric differs')
 if record['selected_mse']>min(t['mse'] for t in record['trace'])+1e-12:raise ValueError('inverse fit did not select the best evaluated candidate')
 full_state=ModelEditingState(renderer,source,recipe,source_id=row['pair_id'])
 rl_output,_=full_state.step(calls)
 if not np.array_equal(output,rl_output):raise ValueError('RL differs from verified SFT replay')
 repeated,_=full_state.step(calls)
 if not np.array_equal(output,repeated):raise ValueError('repeated absolute RL calls changed output')
 return {'model_target':calls,'prepared':replay_prepared,'actions':compiled['actions'],'output':output}
