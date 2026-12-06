"""Resumable direct search of executable policy programs against human finals.

Engineering search choices are PLACEHOLDER bounds, not proof of a minimum.
Each successful witness is replayable; failure only bounds this finite search.
"""
import copy,json,time,os,hashlib
from pathlib import Path
import numpy as np
from action_units_v2 import canonical,digest,compile_model_actions
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256,resize
from training_renderer import materialize_legacy_actions,ModelEditingState
from .space import PolicySpace

PROTOCOL={'version':'joint-target-fit/20261023-v1',
 'objective':'mean pixel CIEDE2000 to the human final at canonical512, float sRGB D65',
 'search':'deterministic multistart coordinate and random-subspace pattern search',
 'starts':['source-other-controls with new tools zero','all-neutral','seeded sparse neutral perturbation (24 coordinates)'],
 'coordinate_step_normalized':[.15,.06,.025,.01],
 'categorical':'all registered measured looks pre-fit at amounts0,1; best four refined at .5,1.5,2; coordinate-phase recheck and gray/color toggle',
 'newtool_prefit':'two signed coarse coordinate passes before broad search; no native-magnitude conversion',
 'random_subspace_trials_per_round':24,'seed':20261023,
 'budget':3600,'per_pair_goal':.75,'wall_seconds':1200,
 'local_masks':'source-only registered policy masks; no target-derived pixels',
 'receipt':'all source/target/bundle/mask/calls hashes; SFT/RL exact replay',
 'claim':'best found finite programs; no impossibility or universal reachability claim'}


def atomic_json(path,value):
 path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
 temporary.write_bytes(canonical(value)+b'\n');os.replace(temporary,path)


class Objective:
 def __init__(self,target):
  from skimage.color import rgb2lab
  self.target=np.asarray(target,np.float32)
  self.target_lab=rgb2lab(np.asarray(target,np.float64))
 def __call__(self,output):
  from skimage.color import rgb2lab,deltaE_ciede2000
  output=np.asarray(output,np.float32)
  if output.shape!=self.target.shape or not np.isfinite(output).all():raise ValueError('nonfinite or wrong-shaped rendered output')
  de=deltaE_ciede2000(rgb2lab(np.asarray(np.clip(output,0,1),np.float64)),self.target_lab)
  return {'de00_mean':float(de.mean()),'de00_p95':float(np.percentile(de,95)),
   'mse':float(np.mean((output.astype(np.float64)-self.target)**2)),
   'fraction_clipped':float(np.mean((output<=0)|(output>=1)))}


class PolicyEvaluator:
 """Actual shared executor, with bounded preparation cache and registered data.

 resource_selector(calls) may only select resources from a hash-bound catalog;
 it cannot return settings or target-derived image data. Root's local adapter
 supplies named masks and executable policy-call materialization.
 """
 def __init__(self,renderer,source,target,resource_recipe,source_id,
              targets=None,mask_inputs=None,resource_selector=None,materializer=None):
  self.renderer=renderer;self.source=np.array(source,np.float32,copy=True)
  self.resource_recipe=copy.deepcopy(resource_recipe);self.source_id=source_id
  self.targets=targets;self.mask_inputs=mask_inputs;self.resource_selector=resource_selector
  self.materializer=materializer or materialize_legacy_actions;self.base_cache={}
  neutral=renderer.prepare(source,self.materializer([],self.resource_recipe),source_id,mask_inputs,targets)
  self.identity=neutral.identity;self.target=resize(target,neutral.base.shape[:2]);self.objective=Objective(self.target)
  self.context_receipt=neutral.frame.receipt();self.last=None

 def __call__(self,calls):
  compiled=compile_model_actions(calls,self.identity)
  resources=self.resource_recipe if self.resource_selector is None else self.resource_selector(calls)
  key=digest({'calls':compiled['legacy_actions'],'resources':resources})
  if key not in self.base_cache:
   recipe=self.materializer(compiled['legacy_actions'],resources)
   base=self.renderer.prepare(self.source,recipe,self.source_id,self.mask_inputs,self.targets)
   if base.identity!=self.identity:raise ValueError('source/target/executor identity changed')
   self.base_cache[key]=base
   if len(self.base_cache)>2:del self.base_cache[next(iter(self.base_cache))]
  base=self.base_cache[key];output,receipt=base.render(compiled['actions'])
  self.last=(base,output,receipt)
  return self.objective(output)

 def replay(self,calls):
  metric=self(calls);base,output,receipt=self.last
  # ModelEditingState is the public RL path. Use the same selected catalog and
  # materializer for a custom policy adapter, and an exact replay otherwise.
  if self.materializer is materialize_legacy_actions:
   resources=self.resource_recipe if self.resource_selector is None else self.resource_selector(calls)
   state=ModelEditingState(self.renderer,self.source,resources,self.source_id,self.targets,self.mask_inputs)
   rl,_=state.step(calls);repeat,_=state.step(calls)
   if not np.array_equal(output,rl) or not np.array_equal(output,repeat):raise ValueError('finite witness differs from repeated public RL execution')
   replay_status='exact public ModelEditingState replay'
  else:
   # A local adapter must provide its own exact public-state replay before a
   # local witness is admitted. Never upgrade an internal render to RL proof.
   replay_status='pending custom policy-adapter public-state replay'
  return {'metrics':metric,'output':output,'receipt':receipt,'prepared':base,'replay_status':replay_status}


class Search:
 def __init__(self,space,evaluate,destination,protocol=None):
  self.space=space;self.evaluate=evaluate;self.destination=Path(destination)
  self.destination.mkdir(parents=True,exist_ok=True)
  self.protocol={**PROTOCOL,**(protocol or {})};self.rng=np.random.default_rng(self.protocol['seed'])
  self.cache={};self.trace=self.destination/'trace.jsonl';self.best=None;self.evaluations=0;self.start=time.monotonic();self.epoch_start=0
  self.improved_dimensions=set();self.attempted_dimensions=set();self.failed=[];self._seed_phase=False
  implementation={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob('*.py')) if not path.name.startswith('test_')}
  metadata={'protocol':self.protocol,'space':space.receipt(),'identity_sha256':digest(space.identity),'search_implementation':implementation}
  self.binding=digest(metadata)
  existing=self.destination/'protocol.json'
  if existing.exists():
   old=json.loads(existing.read_text())
   # Budget/wall extension is explicit and recorded, not an unrecorded reset.
   old_binding=old['binding_sha256']
   old_meta=old['metadata'];new_cmp=copy.deepcopy(metadata);old_cmp=copy.deepcopy(old_meta)
   for p in [new_cmp['protocol'],old_cmp['protocol']]:p.pop('budget',None);p.pop('wall_seconds',None)
   if digest(new_cmp)!=digest(old_cmp):raise ValueError('search protocol/space/executor changed; use a new experiment destination')
   if self.trace.exists():
    for line in self.trace.read_text().splitlines():
     row=json.loads(line);self.cache[row['key']]=row;self.evaluations+=1
     if row.get('dimension') is not None:self.attempted_dimensions.add(row['dimension'])
     if row.get('status')=='ok' and (self.best is None or row['metrics']['de00_mean']<self.best['metrics']['de00_mean']):self.best=row
   self.epoch_start=self.evaluations
   atomic_json(self.destination/f'extension_{self.evaluations}.json',{'old_binding_sha256':old_binding,'new_metadata':metadata})
  else:atomic_json(existing,{'binding_sha256':self.binding,'metadata':metadata})

 def exhausted(self):
  return self.evaluations>=self.protocol['budget'] or time.monotonic()-self.start>=self.protocol['wall_seconds'] or (not self._seed_phase and self.best is not None and self.best['metrics']['de00_mean']<=self.protocol['per_pair_goal'])

 def trial(self,vector,look,bw,phase,dimension=None):
  vector=np.clip(vector,0,1)
  try:
   calls=self.space.calls(vector,look,bw);key=digest(calls);construction_error=None
  except Exception as error:
   calls=None;key=digest({'invalid_vector':list(map(float,vector)),'look':look,'bw':bool(bw)});construction_error=error
  if dimension is not None:self.attempted_dimensions.add(dimension)
  if key in self.cache:return self.cache[key]
  if self.exhausted():return None
  before=time.monotonic();row={'key':key,'trial':self.evaluations,'phase':phase,'dimension':dimension,
   'vector':[float(v) for v in vector],'look':look,'bw':bool(bw)}
  try:
   if construction_error is not None:raise construction_error
   metric=self.evaluate(calls)
   if not all(np.isfinite(v) for v in metric.values()):raise ValueError('nonfinite objective')
   row.update(status='ok',metrics=metric)
  except Exception as error:row.update(status='refused',error_type=type(error).__name__,error=str(error)[:1600])
  row['seconds']=time.monotonic()-before
  with self.trace.open('ab') as stream:stream.write(canonical(row)+b'\n')
  self.cache[key]=row;self.evaluations+=1
  if row['status']=='ok' and (self.best is None or row['metrics']['de00_mean']<self.best['metrics']['de00_mean']):
   self.best=row
   if dimension is not None:self.improved_dimensions.add(dimension)
   atomic_json(self.destination/'best.json',{'trial':row,'model_calls':calls,'identity_sha256':digest(self.space.identity),'trace_evaluations':self.evaluations})
  if self.evaluations%100==0:
   print(json.dumps({'trials':self.evaluations,'elapsed':round(time.monotonic()-self.start,1),'best':None if self.best is None else self.best['metrics']['de00_mean']}),flush=True)
  return row

 @staticmethod
 def loss(row):return float('inf') if row is None or row.get('status')!='ok' else row['metrics']['de00_mean']

 def optimize(self,initial,look,bw,label,steps,trial_limit=None):
  initial_count=self.evaluations
  def stage_exhausted():return self.exhausted() or (trial_limit is not None and self.evaluations-initial_count>=trial_limit)
  current=self.trial(initial,look,bw,label+'/seed')
  if current is None:return
  if current.get('status')!='ok':return current
  vector=np.array(initial,float);current_loss=self.loss(current)
  for round_index,step in enumerate(steps):
   if stage_exhausted():break
   # All active scalar/curve/local dimensions receive both signs; random
   # ordering avoids a fixed ordering advantage for later controls.
   for index in self.rng.permutation(self.space.active):
    if stage_exhausted():break
    index=int(index);dim=self.space.dimensions[index]
    candidates=[]
    values={float(np.clip(vector[index]-step,0,1)),float(np.clip(vector[index]+step,0,1)),dim.normalized(dim.default)}
    if dim.integer and (dim.high-dim.low<=32 or dim.key=='category'):
     values|={dim.normalized(v) for v in range(int(dim.low),int(dim.high)+1)}
    for value in sorted(values):
     candidate=vector.copy();candidate[index]=value
     row=self.trial(candidate,look,bw,label+f'/coordinate/{round_index}',dim.name)
     candidates.append((self.loss(row),candidate,row))
    if candidates:
     loss,candidate,row=min(candidates,key=lambda x:x[0])
     if loss<current_loss:current_loss,vector,current=loss,candidate,row
   # Explore controls jointly, including complementary grading hue/saturation,
   # RGB curve offsets and global/local compensation missed by coordinates.
   for _ in range(self.protocol['random_subspace_trials_per_round']):
    if stage_exhausted():break
    size=int(self.rng.choice([2,4,8,16]));indices=self.rng.choice(self.space.active,min(size,len(self.space.active)),replace=False)
    candidate=vector.copy();candidate[indices]+=self.rng.normal(0,step/2,len(indices))
    row=self.trial(candidate,look,bw,label+f'/subspace/{round_index}')
    if self.loss(row)<current_loss:current_loss,vector,current=self.loss(row),np.clip(candidate,0,1),row
   look_index=next((i for i,d in enumerate(self.space.dimensions) if d.target is None and d.op=='look' and d.key=='amount'),None)
   for candidate_look in self.space.look_names:
    if stage_exhausted():break
    amounts=[1.] if candidate_look is None or look_index is None else [0.,.5,1.,1.5,2.]
    for amount in amounts:
     if stage_exhausted():break
     candidate=vector.copy()
     if look_index is not None:candidate[look_index]=self.space.dimensions[look_index].normalized(amount)
     row=self.trial(candidate,candidate_look,bw,label+f'/look/{round_index}')
     if self.loss(row)<current_loss:current_loss,look,current,vector=self.loss(row),candidate_look,row,candidate
   row=self.trial(vector,look,not bw,label+f'/gray/{round_index}')
   if self.loss(row)<current_loss:current_loss,bw,current=self.loss(row),not bw,row
  return current

 def run(self):
  starts=[(self.space.source,self.space.source_look,any(c['op']=='bw' and 'target' not in c['params'] and c['params'].get('ConvertToGrayscale') in [True,'True'] for c in self.space.source_calls),'source'),
          (self.space.default,None,False,'neutral')]
  perturbed=self.space.default.copy();chosen=self.rng.choice(self.space.active,min(24,len(self.space.active)),replace=False)
  perturbed[chosen]+=self.rng.normal(0,.10,len(chosen))
  starts.append((np.clip(perturbed,0,1),None,False,'perturbed'))
  for name,calls in getattr(self.space,'seed_programs',{}).items():
   look=next((c['params']['name'] for c in calls if c['op']=='look' and 'target' not in c['params']),None)
   bw=any(c['op']=='bw' and 'target' not in c['params'] and c['params'].get('ConvertToGrayscale') in [True,'True'] for c in calls)
   starts.append((self.space.encode(calls),look,bw,'known-witness/'+name))
  # First seed all starts, so a source-recipe failure never prevents a neutral
  # program from being assessed and included in the explicit denominator.
  self._seed_phase=True
  for vector,look,bw,label in starts:self.trial(vector,look,bw,label+'/initial')
  self._seed_phase=False
  # Optional generic geometry proposals supply initial witnesses without
  # multiplying full optimization starts. A winning proposal is still carried
  # into the best-based look/new-tool stages and later refinement.
  initial_only={'known-witness/'+name for name in getattr(self.space,'initial_only_seed_programs',())}
  starts=[start for start in starts if start[3] not in initial_only]
  look_index=next((i for i,d in enumerate(self.space.dimensions) if d.target is None and d.op=='look' and d.key=='amount'),None)
  if self.best is not None and not self.exhausted() and look_index is not None and len(self.space.look_names)>1:
   center=np.array(self.best['vector']);bw=self.best['bw'];candidates=[]
   for look in self.space.look_names:
    if look is None:continue
    for amount in [0.,1.]:
     candidate=center.copy();candidate[look_index]=self.space.dimensions[look_index].normalized(amount)
     row=self.trial(candidate,look,bw,'look-prefit')
     candidates.append((self.loss(row),look))
   selected=[]
   for _,look in sorted(candidates):
    if look not in selected:selected.append(look)
    if len(selected)==4:break
   for look in selected:
    for amount in [.5,1.5,2.]:
     candidate=center.copy();candidate[look_index]=self.space.dimensions[look_index].normalized(amount)
     self.trial(candidate,look,bw,'look-prefit-refine')
   if self.best is not None:starts.append((np.array(self.best['vector']),self.best['look'],self.best['bw'],'look-prefit'))
  # New operators have independent units and can use either sign regardless of
  # the native recipe. A cheap direct pre-fit supplies a useful joint seed.
  indices={(d.op,d.key):i for i,d in enumerate(self.space.dimensions) if d.target is None}
  if self.best is not None and not self.exhausted() and all(key in indices for key in [('dehaze','amount'),('dehaze','color'),('clarity','amount')]):
   vector=np.array(self.best['vector']);look=self.best['look'];bw=self.best['bw'];current_loss=self.loss(self.best)
   for pass_index in range(2):
    for tool in ['dehaze','clarity']:
     for amount in [-1.,-.5,0.,.5,1.]:
      for color in [0.,.5,1.] if tool=='dehaze' else [None]:
       candidate=vector.copy();index=indices[(tool,'amount')];candidate[index]=self.space.dimensions[index].normalized(amount)
       if color is not None:
        index=indices[('dehaze','color')];candidate[index]=self.space.dimensions[index].normalized(color)
       row=self.trial(candidate,look,bw,'newtool-prefit/'+str(pass_index))
       if self.loss(row)<current_loss:current_loss,vector=self.loss(row),candidate
   starts.append((vector,look,bw,'newtool-prefit'))
  share=max(1,(self.protocol['budget']-self.evaluations)//len(starts))
  for vector,look,bw,label in starts:
   self.optimize(vector,look,bw,label,self.protocol['coordinate_step_normalized'][:2],trial_limit=share)
   if self.exhausted():break
  if self.best is not None and not self.exhausted():
   self.optimize(np.array(self.best['vector']),self.best['look'],self.best['bw'],'best-refine',self.protocol['coordinate_step_normalized'][2:])
  # An explicit extension starts from the best existing finite witness rather
  # than interpreting old trace rows as a fresh independent multi-start run.
  while self.best is not None and not self.exhausted():
   old_count=self.evaluations
   center=np.array(self.best['vector']);jitter=center.copy()
   choose=self.rng.choice(self.space.active,min(16,len(self.space.active)),replace=False)
   jitter[choose]+=self.rng.normal(0,.04,len(choose))
   self.optimize(np.clip(jitter,0,1),self.best['look'],self.best['bw'],'extension', [.025,.01])
   if self.evaluations==old_count:break
  summary={'protocol':self.protocol,'evaluations':self.evaluations,'elapsed_this_run':time.monotonic()-self.start,
   'successful_trials':sum(r['status']=='ok' for r in self.cache.values()),
   'refused_trials':sum(r['status']!='ok' for r in self.cache.values()),
   'dimensions_total':len(self.space.dimensions),'dimensions_active':len(self.space.active),
   'dimensions_attempted':sorted(self.attempted_dimensions),
   'dimensions_unattempted':[self.space.dimensions[int(i)].name for i in self.space.active if self.space.dimensions[int(i)].name not in self.attempted_dimensions],
   'look_categories_attempted':sorted({r['look'] for r in self.cache.values() if r.get('look') is not None}),
   'look_categories_unattempted':[name for name in self.space.look_names if name is not None and not any(r.get('look')==name for r in self.cache.values())],
   'best':self.best,'claim':'finite search result, not a lower bound on achievable error'}
  atomic_json(self.destination/'search_summary.json',summary)
  return summary
