"""Optional reserved-budget search; immutable v1/v4 studies never import this."""
import copy,json,time
from collections import OrderedDict
import numpy as np
from action_units_v2 import canonical,digest
from .solver import Search,atomic_json

VERSION='joint-target-fit/20261023-v2-allocation'
PHASES={'global':[('seeds_catalog',180,60),('coarse',220,80),('fine',500,160)],
 'joint':[('seeds_catalog',200,120),('coarse',900,300),('fine_a',900,270),('jacobian',600,180),('fine_b',1000,330)]}


class AllocationSearch(Search):
 version=VERSION
 def __init__(self,space,evaluate,destination,protocol=None):
  cfg=dict(protocol or {});self.stage=cfg.pop('allocation_stage','joint');self.use_jacobian=cfg.pop('use_jacobian',True)
  if self.stage not in PHASES:raise ValueError('unknown allocation stage')
  self.phase_name=None;self.phase_limit=0;self.phase_started=0.;self.phase_offset=0.;self.phase_wall=0.;self.prior_elapsed=0.
  cfg.update(version=self.version,search='reserved fine budget, at most three coarse branches, optional bounded finite Jacobian',
   allocation_stage=self.stage,use_jacobian=self.use_jacobian,allocation_template=PHASES[self.stage])
  if hasattr(evaluate,'target'):
   from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
   cfg['canonical_target_sha256']=pixel_sha256(np.asarray(evaluate.target,np.float32))
  if hasattr(evaluate,'original_source_sha256'):cfg['original_source_sha256']=evaluate.original_source_sha256
  super().__init__(space,evaluate,destination,cfg)
  self.pixel_cache=OrderedDict();self.phase_history=[];self.phase_costs={};self.phase_elapsed={};self._seeds=[];self._literal_encodable={}
  if self.trace.exists():
   for line in self.trace.read_text().splitlines():
    row=json.loads(line);name=row.get('allocation_phase')
    if name:self.phase_costs[name]=self.phase_costs.get(name,0)+1;self.phase_elapsed[name]=max(self.phase_elapsed.get(name,0),row.get('phase_elapsed_seconds',0))
    self.prior_elapsed=max(self.prior_elapsed,row.get('fit_elapsed_seconds',0))
  ledger=self.destination/'allocation_ledger.json'
  if ledger.exists():
   saved=json.loads(ledger.read_text());self.phase_history=saved['phases'];self.prior_elapsed=max(self.prior_elapsed,saved.get('fit_elapsed_seconds',0))
  self._phase_cost_start=0

 def elapsed(self):return self.prior_elapsed+time.monotonic()-self.start
 def exhausted(self):
  if super().exhausted() or self.elapsed()>=self.protocol['wall_seconds']:return True
  if self.phase_name is None:return False
  return self.phase_costs.get(self.phase_name,0)>=self.phase_limit or self.phase_offset+time.monotonic()-self.phase_started>=self.phase_wall

 def _normal(self,calls):
  renderer=getattr(self.evaluate,'renderer',None)
  return renderer.normalize(calls) if renderer is not None and hasattr(renderer,'normalize') else calls

 @staticmethod
 def _fields(calls):
  result={}
  def flatten(value,path):
   if isinstance(value,dict):
    for key,item in value.items():flatten(item,path+'/'+str(key))
   elif isinstance(value,list):
    for index,item in enumerate(value):flatten(item,path+'/'+str(index))
   else:result[path]=value
  for call in calls:
   params=call['params'];name=params.get('name') if call['op']=='mask' else params.get('target','global')
   flatten(params,call['op']+'/'+str(name))
  return result

 def trial(self,vector,look,bw,phase,dimension=None,literal_calls=None,need_pixels=False,reference=None):
  vector=np.clip(np.asarray(vector,float),0,1)
  if dimension is not None:self.attempted_dimensions.add(dimension)
  calls=None;error=None
  try:calls=self._normal(self.space.calls(vector,look,bw) if literal_calls is None else literal_calls);key=digest(calls)
  except Exception as exc:error=exc;key=digest({'invalid_vector':repr(vector.tolist()),'look':look,'bw':bool(bw),'literal':literal_calls})
  cached=self.cache.get(key)
  if cached is not None and (not need_pixels or key in self.pixel_cache):return cached
  if self.exhausted():return None
  rerender=cached is not None
  before=time.monotonic();row={'key':key if not rerender else digest({'rerender_of':key,'trial':self.evaluations}),
   'program_key':key,'rerender_of':key if rerender else None,'trial':self.evaluations,'phase':phase,'allocation_phase':self.phase_name,
   'dimension':dimension,'vector':vector.tolist(),'look':look,'bw':bool(bw),'public_evaluator_invoked':False,
   'tested_search_dimensions':[],'changed_policy_fields':[],'pixel_effect_vs_reference':'not_measured'}
  reference_pixels=None
  if reference is not None and calls is not None:
   old_fields=self._fields(self._calls(reference));new_fields=self._fields(calls)
   row['changed_policy_fields']=[p for p in sorted(set(old_fields)|set(new_fields)) if old_fields.get(p)!=new_fields.get(p)]
   if row['changed_policy_fields']:
    row['tested_search_dimensions']=[d.name for i,d in enumerate(self.space.dimensions) if d.actual(vector[i])!=d.actual(reference['vector'][i])]
   reference_pixels=self.pixel_cache.get(reference.get('program_key',reference['key']))
  try:
   if error is not None:raise error
   row['public_evaluator_invoked']=True;metric=self.evaluate(calls)
   if not all(np.isfinite(v) for v in metric.values()):raise ValueError('nonfinite objective')
   row.update(status='ok',metrics=metric)
   last=getattr(self.evaluate,'last',None)
   if last is not None and len(last)>1 and isinstance(last[1],np.ndarray):
    if reference_pixels is not None:row['pixel_effect_vs_reference']='nonzero' if not np.array_equal(reference_pixels,last[1]) else 'exactly_zero'
    self.pixel_cache[key]=np.array(last[1],copy=True);self.pixel_cache.move_to_end(key)
    while len(self.pixel_cache)>4:self.pixel_cache.popitem(last=False)
  except Exception as exc:row.update(status='refused',error_type=type(exc).__name__,error=str(exc)[:1600])
  if not row['public_evaluator_invoked']:row['tested_search_dimensions']=[]
  if hasattr(self.evaluate,'last_timing') and row['public_evaluator_invoked']:row['evaluator_timing']=copy.deepcopy(self.evaluate.last_timing)
  row['seconds']=time.monotonic()-before;row['phase_elapsed_seconds']=self.phase_offset+time.monotonic()-self.phase_started;row['fit_elapsed_seconds']=self.elapsed()
  improved=row['status']=='ok' and (self.best is None or row['metrics']['de00_mean']<self.best['metrics']['de00_mean'])
  if improved or literal_calls is not None:row['model_calls']=copy.deepcopy(calls)
  with self.trace.open('ab') as stream:stream.write(canonical(row)+b'\n')
  self.cache[row['key']]=row
  if not rerender:self.cache[key]=row
  self.evaluations+=1;self.phase_costs[self.phase_name]=self.phase_costs.get(self.phase_name,0)+1
  if improved:
   self.best=row
   if dimension is not None:self.improved_dimensions.add(dimension)
   atomic_json(self.destination/'best.json',{'trial':row,'model_calls':calls,'identity_sha256':digest(self.space.identity),'trace_evaluations':self.evaluations})
  if self.evaluations%100==0:print(json.dumps({'solver':self.version,'phase':self.phase_name,'trials':self.evaluations,'elapsed':round(self.elapsed(),1),'best':None if self.best is None else self.best['metrics']['de00_mean']}),flush=True)
  return row

 def _calls(self,row):return row.get('model_calls') or self.space.calls(np.array(row['vector']),row['look'],row['bw'])
 def _pixels(self,row):
  key=row.get('program_key',row['key'])
  if key not in self.pixel_cache:
   self.trial(np.array(row['vector']),row['look'],row['bw'],'jacobian/residual-rerender',literal_calls=self._calls(row),need_pixels=True)
  return self.pixel_cache.get(key)

 def _initial(self):
  source_bw=any(c['op']=='bw' and 'target' not in c['params'] and c['params'].get('ConvertToGrayscale') in [True,'True'] for c in self.space.source_calls)
  self._seed_phase=True
  initial=[(self.space.source,self.space.source_look,source_bw,'source'),(self.space.default,None,False,'neutral')]
  jitter=self.space.default.copy();chosen=self.rng.choice(self.space.active,min(24,len(self.space.active)),replace=False);jitter[chosen]+=self.rng.normal(0,.1,len(chosen));initial.append((np.clip(jitter,0,1),None,False,'perturbed'))
  for v,look,bw,name in initial:
   row=self.trial(v,look,bw,'seeds/'+name)
   if row is not None and row['status']=='ok':self._seeds.append(row)
  for name,calls in getattr(self.space,'seed_programs',{}).items():
   look=next((c['params']['name'] for c in calls if c['op']=='look' and 'target' not in c['params']),None)
   bw=any(c['op']=='bw' and 'target' not in c['params'] and c['params'].get('ConvertToGrayscale') in [True,'True'] for c in calls)
   v=self.space.encode(calls);row=self.trial(v,look,bw,'seeds/literal/'+name,literal_calls=calls)
   if row is not None and row['status']=='ok':
    self._seeds.append(row)
    literal_pixels=self._pixels(row)
    encoded=self.trial(v,look,bw,'seeds/encoded/'+name,need_pixels=literal_pixels is not None)
    if literal_pixels is not None and encoded is not None and encoded['status']=='ok':
     encoded_pixels=self._pixels(encoded)
     self._literal_encodable[row.get('program_key',row['key'])]=encoded_pixels is not None and bool(np.array_equal(literal_pixels,encoded_pixels))
  self._seed_phase=False
  if self.best is None or self.exhausted():return
  index=next((i for i,d in enumerate(self.space.dimensions) if d.target is None and d.op=='look' and d.key=='amount'),None)
  if index is not None:
   center=copy.deepcopy(self.best)
   for look in self.space.look_names:
    if look is None:continue
    for amount in [0.,1.]:
     v=np.array(center['vector']);v[index]=self.space.dimensions[index].normalized(amount);self.trial(v,look,center['bw'],'catalog/look',reference=center)
     if self.exhausted():break
    if self.exhausted():break
  indices={(d.op,d.key):i for i,d in enumerate(self.space.dimensions) if d.target is None}
  for _ in range(2):
   for tool in ['dehaze','clarity']:
    if (tool,'amount') not in indices:continue
    for amount in [-1.,-.5,0.,.5,1.]:
     for color in [0.,.5,1.] if tool=='dehaze' else [None]:
      if self.exhausted():return
      row=self.best;v=np.array(row['vector']);v[indices[(tool,'amount')]]=self.space.dimensions[indices[(tool,'amount')]].normalized(amount)
      if color is not None and (tool,'color') in indices:v[indices[(tool,'color')]]=color
      self.trial(v,row['look'],row['bw'],'catalog/new-tools',reference=row)

 def _relevant(self,index,row):
  d=self.space.dimensions[index];v=np.array(row['vector']);lookup={(p.op,p.key,p.target):j for j,p in enumerate(self.space.dimensions)}
  def active(op,key):
   j=lookup.get((op,key,d.target));return j is not None and abs(self.space.dimensions[j].actual(v[j]))>1e-10
  if d.op=='bw' and d.key!='ConvertToGrayscale':
   if d.target is None:return bool(row['bw'])
   return active('bw','ConvertToGrayscale')
  if d.op=='sharpen' and d.key!='Sharpness':return active('sharpen','Sharpness')
  if d.op=='grain' and d.key not in {'GrainAmount','GrainSeed'}:return active('grain','GrainAmount')
  if d.op=='vignette' and d.key!='PostCropVignetteAmount':return active('vignette','PostCropVignetteAmount')
  if d.op=='blur' and d.key!='radius':return active('blur','radius')
  if d.op=='mask':
   return any(p.target==d.target and p.op not in {'mask','look'} and abs(p.actual(v[j])-p.default)>1e-10 for j,p in enumerate(self.space.dimensions))
  return True

 def _sweep(self,start,steps,label,limit=None,fine=False):
  current=start;begin=self.evaluations
  for step in steps:
   for raw in self.rng.permutation(self.space.active):
    if self.exhausted() or (limit is not None and self.evaluations-begin>=limit):return
    index=int(raw);d=self.space.dimensions[index]
    if not self._relevant(index,current):continue
    actual_step=(.002 if step>=.01 else .0005) if fine and d.op=='warp' else step
    if d.curve is not None:actual_step=max(actual_step,1/(d.high-d.low))
    center=np.array(current['vector']);values={float(np.clip(center[index]-actual_step,0,1)),float(np.clip(center[index]+actual_step,0,1)),d.normalized(d.default)}
    if d.integer and (d.high-d.low<=32 or d.key=='category'):values|={d.normalized(x) for x in range(int(d.low),int(d.high)+1)}
    for value in sorted(values):
     if self.exhausted() or (limit is not None and self.evaluations-begin>=limit):return
     v=np.array(current['vector']);v[index]=value;r=self.trial(v,current['look'],current['bw'],label,d.name,reference=current)
     if self.loss(r)<self.loss(current):current=r
   if not self.exhausted():
    r=self.trial(np.array(current['vector']),current['look'],not current['bw'],label+'/gray')
    if self.loss(r)<self.loss(current):current=r

 def _coarse(self):
  if self.best is None:return
  lookup={(d.op,d.key,d.target):i for i,d in enumerate(self.space.dimensions)}
  for hue,sat in [('SplitToningShadowHue','SplitToningShadowSaturation'),('ColorGradeMidtoneHue','ColorGradeMidtoneSat'),
                  ('SplitToningHighlightHue','SplitToningHighlightSaturation'),('ColorGradeGlobalHue','ColorGradeGlobalSat')]:
   hi=lookup.get(('grade',hue,None));si=lookup.get(('grade',sat,None))
   if hi is None or si is None:continue
   for angle in [0,90,180,270]:
    if self.exhausted():return
    row=self.best;v=np.array(row['vector']);v[hi]=self.space.dimensions[hi].normalized(angle);v[si]=self.space.dimensions[si].normalized(10)
    self.trial(v,row['look'],row['bw'],'coarse/coupled-grade-activation',reference=row)
  # Coupled local activation precedes geometry and conditionally inactive knobs.
  for target in [None,*sorted({d.target for d in self.space.dimensions if d.target is not None})]:
   index=next((i for i,d in enumerate(self.space.dimensions) if d.op=='exposure' and d.target==target),None)
   if index is None:continue
   for amount in [-.5,-.15,.15,.5]:
    if self.exhausted():return
    row=self.best;v=np.array(row['vector']);v[index]=self.space.dimensions[index].normalized(amount)
    self.trial(v,row['look'],row['bw'],'coarse/activation',self.space.dimensions[index].name,reference=row)
  candidates=[self.best,*self._seeds];unique={}
  for row in sorted((r for r in candidates if r is not None and r['status']=='ok'),key=self.loss):unique.setdefault(row.get('program_key',row['key']),row)
  branches=list(unique.values())[:3];remaining=max(0,self.phase_limit-self.phase_costs.get(self.phase_name,0));share=max(1,remaining//max(1,len(branches)))
  for row in branches:
   if self.exhausted():break
   self._sweep(row,[.15,.06],'coarse/coordinate',limit=share)

 def _fine(self):
  old=-1;rounds=0
  while self.best is not None and not self.exhausted() and old!=self.evaluations and rounds<12:
   old=self.evaluations;self._sweep(self.best,[.025,.01,.003],'fine/coordinate',fine=True);rounds+=1

 def _jacobian(self):
  if not self.use_jacobian or not hasattr(self.evaluate,'target'):return
  from skimage.color import rgb2lab
  target=rgb2lab(np.asarray(self.evaluate.target,np.float64));damping=.01
  for iteration in range(3):
   if self.exhausted() or self.best is None:return
   base=self.best;key=base.get('program_key',base['key'])
   if key in self._literal_encodable and not self._literal_encodable[key]:return
   pixels=self._pixels(base)
   if pixels is None:return
   residual=(rgb2lab(np.asarray(pixels,np.float64))-target)[::8,::8];weights=1/np.sqrt(np.maximum(np.linalg.norm(residual,axis=-1),.5));r=(residual*weights[...,None]).reshape(-1)
   indices=[int(i) for i in self.space.active if self._relevant(int(i),base) and not (self.space.dimensions[int(i)].integer and self.space.dimensions[int(i)].high-self.space.dimensions[int(i)].low<=64)]
   indices.sort(key=lambda i:(self.space.dimensions[i].name not in self.improved_dimensions,abs(self.space.dimensions[i].actual(base['vector'][i])-self.space.dimensions[i].default)<1e-10,i))
   indices=(indices[iteration*32:]+indices[:iteration*32])[:96];columns=[];used=[];v0=np.array(base['vector'])
   for index in indices:
    if self.exhausted():break
    step=.01 if v0[index]+.01<=1 else -.01;v=v0.copy();v[index]+=step
    row=self.trial(v,base['look'],base['bw'],'jacobian/derivative',self.space.dimensions[index].name,need_pixels=True,reference=base)
    if row is None:break
    if row['status']!='ok':
     v=v0.copy();step=-step;v[index]=np.clip(v[index]+step,0,1);step=v[index]-v0[index]
     if step==0:continue
     row=self.trial(v,base['look'],base['bw'],'jacobian/derivative-opposite',self.space.dimensions[index].name,need_pixels=True,reference=base)
    if row is None or row['status']!='ok':continue
    probe=self._pixels(row)
    if probe is None:continue
    column=(((rgb2lab(np.asarray(probe,np.float64))-target)[::8,::8]-residual)*weights[...,None]).reshape(-1)/step
    if np.linalg.norm(column)>1e-7:columns.append(column);used.append(index)
   if not columns or self.exhausted():return
   J=np.stack(columns,axis=1);gram=J.T@J;regularized=gram+np.diag(damping*np.maximum(np.diag(gram),1e-8))
   try:delta=np.linalg.solve(regularized,-J.T@r)
   except np.linalg.LinAlgError:delta=np.linalg.lstsq(regularized,-J.T@r,rcond=1e-8)[0]
   before=self.loss(self.best)
   for alpha in [1.,.5,.25,.125]:
    if self.exhausted():break
    v=v0.copy();v[np.asarray(used,int)]+=alpha*np.clip(delta,-.08,.08)
    self.trial(v,base['look'],base['bw'],'jacobian/joint-step',reference=base)
   damping=max(.001,damping/2) if self.loss(self.best)<before else damping*10

 def run(self):
  template=PHASES[self.stage];default_budget=sum(p[1] for p in template);default_wall=sum(p[2] for p in template)
  caps=[int(self.protocol['budget']*p[1]/default_budget) for p in template];caps[-1]+=self.protocol['budget']-sum(caps)
  walls=[self.protocol['wall_seconds']*p[2]/default_wall for p in template];roll=0;wall_roll=0.
  completed={p['name']:p for p in self.phase_history}
  for index,(name,_,_) in enumerate(template):
   final=index==len(template)-1
   if name in completed:
    row=completed[name];roll+=row['unused_units'];wall_roll+=row['unused_seconds'];continue
   self.phase_name=name;self.phase_limit=caps[index]+(roll if final else 0);self.phase_wall=walls[index]+(wall_roll if final else 0)
   self.phase_started=time.monotonic();self.phase_offset=self.phase_elapsed.get(name,0)
   if self.best is None or not self.exhausted():
    if name=='seeds_catalog':self._initial()
    elif name=='coarse':self._coarse()
    elif name=='jacobian':self._jacobian()
    else:self._fine()
   elapsed=self.phase_offset+time.monotonic()-self.phase_started;used=self.phase_costs.get(name,0)
   row={'name':name,'reserved_units':self.phase_limit,'used_units':used,'unused_units':max(0,self.phase_limit-used),'wall_seconds':elapsed,'wall_ceiling':self.phase_wall,'unused_seconds':max(0,self.phase_wall-elapsed)}
   self.phase_history.append(row);roll+=row['unused_units'];wall_roll+=row['unused_seconds']
   atomic_json(self.destination/'allocation_ledger.json',{'version':self.version,'phases':self.phase_history,'fit_elapsed_seconds':self.elapsed(),'evaluations':self.evaluations})
  rows=list(self.cache.values());coverage={}
  for name,_,_ in template:
   phase_rows=[r for r in rows if r.get('allocation_phase')==name]
   tested=sorted({d for r in phase_rows if r.get('public_evaluator_invoked') for d in r.get('tested_search_dimensions',[])})
   coverage[name]={'actual_publicly_tested_search_dimensions':tested,
    'unattempted_search_dimensions':[self.space.dimensions[int(i)].name for i in self.space.active if self.space.dimensions[int(i)].name not in tested],
    'actual_policy_fields_changed':sorted({p for r in phase_rows if r.get('public_evaluator_invoked') for p in r.get('changed_policy_fields',[])}),
    'pixel_effect_probes':{kind:sum(r.get('pixel_effect_vs_reference')==kind for r in phase_rows) for kind in ['nonzero','exactly_zero','not_measured']},
    'timing':{key:sum(r.get('evaluator_timing',{}).get(key,0) for r in phase_rows) for key in ['render_seconds','objective_seconds']}}
  summary={'protocol':self.protocol,'evaluations':self.evaluations,'elapsed_this_run':time.monotonic()-self.start,'fit_elapsed_seconds':self.elapsed(),
   'successful_trials':sum(r['status']=='ok' for r in rows),'refused_trials':sum(r['status']!='ok' for r in rows),
   'public_evaluator_invocations':sum(bool(r.get('public_evaluator_invoked')) for r in rows),
   'cached_pixel_rerenders':sum(r.get('rerender_of') is not None for r in rows),'allocation':self.phase_history,'per_phase_coverage':coverage,
   'dimensions_total':len(self.space.dimensions),'dimensions_active':len(self.space.active),'dimensions_attempted':sorted(self.attempted_dimensions),
   'dimensions_unattempted':[self.space.dimensions[int(i)].name for i in self.space.active if self.space.dimensions[int(i)].name not in self.attempted_dimensions],
   'look_categories_attempted':sorted({r['look'] for r in rows if r.get('look') is not None}),
   'look_categories_unattempted':[look for look in self.space.look_names if look is not None and not any(r.get('look')==look for r in rows)],
   'best':self.best,'claim':'finite actual public programs; failed search is not evidence of impossibility'}
  atomic_json(self.destination/'search_summary.json',summary);return summary
