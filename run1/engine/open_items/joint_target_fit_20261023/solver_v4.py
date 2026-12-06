"""Optional physical finest-mask steps over unchanged v3 allocation/topologies.

No renderer, public action, global/coarse or active-study semantics change.
The final .003 fine tier uses the pinned pure unit helper. Earlier .025/.01
fine tiers remain multiscale exploration; reset proposals are finite patterns.
"""
import copy,hashlib,json,time
from pathlib import Path
import numpy as np
from action_units_v2 import canonical,digest
from policy_fine_units_v1 import units
from .solver import atomic_json
from .solver_v3 import TopologySearch

VERSION='joint-target-fit/20261023-v4-physical-mask-fines'


class PhysicalFineSearch(TopologySearch):
 version=VERSION
 def __init__(self,space,evaluate,destination,protocol=None):
  cfg=dict(protocol or {})
  cfg['physical_fine_units']={'version':units.VERSION,'code_sha256':hashlib.sha256(Path(units.__file__).read_bytes()).hexdigest(),
   'finest_tier':.003,'preparatory_fine_tiers_unchanged':[.025,.01],'derivative_canonical_pixels':.5,
   'canonical_shape':self._shape(evaluate,'canonical'),'native_shape':self._shape(evaluate,'native'),
   'resets':'explicit finite patterns, not physically capped derivative steps','ordered_ranges':'directional neighbors without relabeling/sorting'}
  super().__init__(space,evaluate,destination,cfg)
  self.unit_trace=self.destination/'physical_steps.jsonl'

 @staticmethod
 def _shape(evaluate,kind):
  value=getattr(evaluate,'original_canonical_rgb',None) if kind=='canonical' else getattr(evaluate,'source',None)
  if value is None:
   context=getattr(evaluate,'context',None);frame=getattr(context,'frame',None)
   value=getattr(frame,'canonical_rgb' if kind=='canonical' else 'source_rgb',None)
  if value is None and kind=='canonical':value=getattr(evaluate,'target',None)
  return None if value is None else list(map(int,value.shape[:2]))

 def _describe(self,index,row,phase):
  dimension=self.space.dimensions[index];spec=None
  if dimension.op=='mask':
   spec=next((c['params']['spec'] for c in self._calls(row) if c['op']=='mask' and c['params']['name']==dimension.target),None)
   if spec is None:raise ValueError('current literal program has no named mask '+str(dimension.target))
  shapes=self.protocol['physical_fine_units']
  if shapes['canonical_shape'] is None or shapes['native_shape'] is None:raise ValueError('actual canonical/native frame shapes unavailable')
  descriptor=units.describe(dimension,spec,shapes['canonical_shape'],shapes['native_shape'],phase=phase)
  descriptor.update(current_full_mask_spec_sha256=None if spec is None else digest(spec),
   actual_literal_program_sha256=digest(self._calls(row)),canonical_shape=shapes['canonical_shape'],native_shape=shapes['native_shape'],
   postwarp_frame='same-aspect active source canvas of this literal program; no mask raster or original-native alignment inferred')
  return descriptor,spec

 def _record(self,record):
  record={'version':self.version,'search_binding_sha256':self.binding,'allocation_phase':self.phase_name,
   'fit_elapsed_seconds':self.elapsed(),**record}
  with self.unit_trace.open('ab') as stream:stream.write(canonical(record)+b'\n')

 def _ordered(self,dimension,spec,current,value,derivative):
  parts=dimension.key.split('/')
  if len(parts)<2 or parts[-2]!='range':return value,None
  node=spec
  for part in parts[:-2]:node=node[int(part) if isinstance(node,list) else part]
  if node.get('kind')!='luminance':return value,None
  values=node['range'];index=int(parts[-1]);lower=values[index-1] if index else dimension.low;upper=values[index+1] if index+1<len(values) else dimension.high
  actual=dimension.actual(value);center=dimension.actual(current);restricted=float(np.clip(actual,lower,upper))
  if derivative and restricted!=actual:restricted=(center+(lower if actual<center else upper))/2
  result=dimension.normalized(restricted)
  return result,{'current_index':index,'current_ordered_values':values,'lower':lower,'upper':upper,
   'requested_actual':actual,'effective_actual':restricted,'restricted_without_sorting':restricted!=actual,'derivative_half_gap':bool(derivative and restricted!=actual)}

 def _probe(self,index,base,value,label,descriptor,spec,requested,branch,need_pixels=False,derivative=False):
  dimension=self.space.dimensions[index];center=float(base['vector'][index]);value=float(np.clip(value,0,1))
  value,ordered=self._ordered(dimension,spec,center,value,derivative) if dimension.op=='mask' else (value,None)
  effective=value-center;record={'dimension':dimension.name,'descriptor':descriptor,'branch':branch,
   'requested_normalized_step':float(requested),'effective_normalized_step':effective,
   'actual_parameter_change':dimension.actual(value)-dimension.actual(center),'center_normalized':center,
   'candidate_normalized':value,'ordered_range':ordered,'new_invocation_units':0,'public_evaluator_invoked_now':False}
  if abs(effective)<1e-14:
   self._record({**record,'status':'zero_normalized_delta','pixel_effect_vs_reference':'not_invoked'});return None,effective
  if self.exhausted():
   self._record({**record,'status':'unattempted_budget_or_wall','pixel_effect_vs_reference':'not_invoked'});return None,effective
  # Establish reference pixels only when needed. This is a charged inherited
  # rerender if they were evicted; a cached record is not a free pixel oracle.
  reference_start=self.evaluations
  if hasattr(self.evaluate,'last'):self._pixels(base)
  record['reference_recovery_invocation_units']=self.evaluations-reference_start
  if self.exhausted():
   self._record({**record,'status':'unattempted_after_charged_reference_recovery','new_invocation_units':self.evaluations-reference_start,'pixel_effect_vs_reference':'not_invoked'});return None,effective
  before=self.evaluations;vector=np.array(base['vector']);vector[index]=value
  row=self.trial(vector,base['look'],base['bw'],label,dimension.name,need_pixels=need_pixels,reference=base)
  record.update(status='no_result' if row is None else row['status'],new_invocation_units=self.evaluations-reference_start,
   public_evaluator_invoked_now=bool(row is not None and self.evaluations>before and row.get('public_evaluator_invoked')),
   returned_trial=None if row is None else row['trial'],program_key=None if row is None else row.get('program_key',row['key']),
   cache_reused=bool(row is not None and self.evaluations==before),
   pixel_effect_vs_reference='not_measured' if row is None else row.get('pixel_effect_vs_reference','not_measured'),
   actual_policy_fields_changed=[] if row is None else row.get('changed_policy_fields',[]),
   error=None if row is None else row.get('error'))
  if record['cache_reused']:
   record['cached_prior_pixel_effect']=record['pixel_effect_vs_reference'];record['pixel_effect_vs_reference']='not_measured_cached_return'
  self._record(record);return row,effective

 def _geometry_values(self,index,current,step):
  dimension=self.space.dimensions[index];descriptor,spec=self._describe(index,current,'fine');center=float(current['vector'][index]);kind=descriptor['kind']
  if kind in {'inactive_circular_orientation','unclassified_pending'}:
   self._record({'dimension':dimension.name,'descriptor':descriptor,'status':'skipped_'+kind,'new_invocation_units':0,'public_evaluator_invoked_now':False});return []
  if kind.startswith('discrete_native_'):
   proposals=[(dimension.normalized(value),dimension.normalized(value)-center,'native_integer_neighbor') for value in descriptor['neighbor_actual_values']]
  elif kind=='discrete_boolean':proposals=[(dimension.normalized(value),dimension.normalized(value)-center,'enumerated_boolean') for value in descriptor['values']]
  else:
   physical=descriptor.get('proposed_normalized_step')
   if physical is None:
    self._record({'dimension':dimension.name,'descriptor':descriptor,'status':'pending_step_descriptor','new_invocation_units':0,'public_evaluator_invoked_now':False});return []
   amount=(.002 if step>=.01 else .0005) if dimension.op=='warp' else step
   if step<=.003:amount=min(amount,physical)
   branch='physical_finest' if step<=.003 else 'unchanged_multiscale_fine'
   if not descriptor['derivative_allowed']:branch+='/finite_nonsmooth_pattern'
   proposals=[(center-amount,-amount,branch),(center+amount,amount,branch)]
  proposals.append((dimension.normalized(dimension.default),dimension.normalized(dimension.default)-center,'default_reset_pattern'))
  unique={}
  for value,requested,branch in proposals:unique.setdefault(float(np.clip(value,0,1)),(value,requested,branch,descriptor,spec))
  return [unique[value] for value in sorted(unique)]

 def _sweep(self,start,steps,label,limit=None,fine=False):
  if not fine:return super()._sweep(start,steps,label,limit=limit,fine=False)
  current=start;begin=self.evaluations
  for step in steps:
   for raw in self.rng.permutation(self.space.active):
    if self.exhausted() or (limit is not None and self.evaluations-begin>=limit):return
    index=int(raw);dimension=self.space.dimensions[index]
    if not self._relevant(index,current):continue
    if dimension.op in {'mask','warp'}:
     key=current.get('program_key',current['key'])
     if key in self._literal_encodable and not self._literal_encodable[key]:
      self._record({'dimension':dimension.name,'status':'literal_not_losslessly_encodable','new_invocation_units':0,'public_evaluator_invoked_now':False});continue
     try:proposals=self._geometry_values(index,current,step)
     except Exception as error:
      self._record({'dimension':dimension.name,'status':'descriptor_refused','error':str(error),'new_invocation_units':0,'public_evaluator_invoked_now':False});continue
     dimension_base=current
     for value,requested,branch,descriptor,spec in proposals:
      if self.exhausted() or (limit is not None and self.evaluations-begin>=limit):return
      row,_=self._probe(index,dimension_base,value,label,descriptor,spec,requested,branch)
      if self.loss(row)<self.loss(current):current=row
     continue
    # Byte-for-byte v2 global/local photometric coordinate semantics.
    actual_step=step
    if dimension.curve is not None:actual_step=max(actual_step,1/(dimension.high-dimension.low))
    center=np.array(current['vector']);values={float(np.clip(center[index]-actual_step,0,1)),float(np.clip(center[index]+actual_step,0,1)),dimension.normalized(dimension.default)}
    if dimension.integer and (dimension.high-dimension.low<=32 or dimension.key=='category'):values|={dimension.normalized(x) for x in range(int(dimension.low),int(dimension.high)+1)}
    for value in sorted(values):
     if self.exhausted() or (limit is not None and self.evaluations-begin>=limit):return
     vector=np.array(current['vector']);vector[index]=value;row=self.trial(vector,current['look'],current['bw'],label,dimension.name,reference=current)
     if self.loss(row)<self.loss(current):current=row
   if not self.exhausted():
    row=self.trial(np.array(current['vector']),current['look'],not current['bw'],label+'/gray')
    if self.loss(row)<self.loss(current):current=row

 def _joint_ordered_ranges(self,vector,base,used,descriptors):
  groups={};notes=[]
  for index in used:
   dimension=self.space.dimensions[index]
   if index not in descriptors or dimension.op!='mask' or '/'.join(dimension.key.split('/')[-2:-1])!='range':continue
   descriptor,spec=descriptors[index]
   if descriptor.get('mask_kind')!='luminance':continue
   prefix=dimension.key.rsplit('/',1)[0];groups[(dimension.target,prefix)]=spec
  for (target,prefix),spec in groups.items():
   indices=[i for i,d in enumerate(self.space.dimensions) if d.op=='mask' and d.target==target and d.key.rsplit('/',1)[0]==prefix]
   indices.sort(key=lambda i:int(self.space.dimensions[i].key.split('/')[-1]))
   before=np.array([self.space.dimensions[i].actual(base[i]) for i in indices]);after=np.array([self.space.dimensions[i].actual(vector[i]) for i in indices]);delta=after-before;scale=1.
   for j in range(len(indices)-1):
    closing=delta[j]-delta[j+1]
    if closing>0:scale=min(scale,max(0.,(before[j+1]-before[j])/closing))
   if scale<1:
    scale*=.999999
    for index,value in zip(indices,before+scale*delta):vector[index]=self.space.dimensions[index].normalized(value)
   notes.append({'target':target,'range_path':prefix,'common_step_scale':scale,'before':before.tolist(),'requested':after.tolist(),
    'effective':[self.space.dimensions[i].actual(vector[i]) for i in indices],'sorted_or_relabelled':False})
  return notes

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
   descriptors={};eligible=[]
   for index in indices:
    dimension=self.space.dimensions[index]
    if dimension.op not in {'mask','warp'}:eligible.append(index);continue
    try:descriptor,spec=self._describe(index,base,'derivative')
    except Exception as error:
     self._record({'dimension':dimension.name,'status':'descriptor_refused','error':str(error),'new_invocation_units':0,'public_evaluator_invoked_now':False});continue
    if not descriptor['derivative_allowed'] or descriptor.get('proposed_normalized_step') is None:
     self._record({'dimension':dimension.name,'descriptor':descriptor,'status':'skipped_nonderivative_branch','new_invocation_units':0,'public_evaluator_invoked_now':False});continue
    descriptors[index]=(descriptor,spec);eligible.append(index)
   eligible.sort(key=lambda i:(self.space.dimensions[i].name not in self.improved_dimensions,abs(self.space.dimensions[i].actual(base['vector'][i])-self.space.dimensions[i].default)<1e-10,i))
   indices=(eligible[iteration*32:]+eligible[:iteration*32])[:96];columns=[];used=[];v0=np.array(base['vector'])
   for index in indices:
    if self.exhausted():break
    if index in descriptors:
     descriptor,spec=descriptors[index];amount=descriptor['proposed_normalized_step'];requested=amount if v0[index]+amount<=1 else -amount
     row,step=self._probe(index,base,v0[index]+requested,'jacobian/derivative',descriptor,spec,requested,'physical_derivative',need_pixels=True,derivative=True)
     if row is not None and row['status']!='ok':row,step=self._probe(index,base,v0[index]-requested,'jacobian/derivative-opposite',descriptor,spec,-requested,'physical_derivative_opposite',need_pixels=True,derivative=True)
    else:
     step=.01 if v0[index]+.01<=1 else -.01;vector=v0.copy();vector[index]+=step
     row=self.trial(vector,base['look'],base['bw'],'jacobian/derivative',self.space.dimensions[index].name,need_pixels=True,reference=base)
     if row is not None and row['status']!='ok':
      vector=v0.copy();step=-step;vector[index]=np.clip(vector[index]+step,0,1);step=vector[index]-v0[index]
      if step==0:continue
      row=self.trial(vector,base['look'],base['bw'],'jacobian/derivative-opposite',self.space.dimensions[index].name,need_pixels=True,reference=base)
    if row is None or row['status']!='ok' or abs(step)<1e-14:continue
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
    vector=v0.copy();vector[np.asarray(used,int)]+=alpha*np.clip(delta,-.08,.08)
    # Joint finite proposals can be large. Preserve ordered luminance indices;
    # the local encoder's sorting must not silently relabel Jacobian columns.
    requested=vector.copy()
    for index in used:
     if index in descriptors and self.space.dimensions[index].op=='mask':vector[index],_=self._ordered(self.space.dimensions[index],descriptors[index][1],v0[index],float(np.clip(vector[index],0,1)),False)
    ordered=self._joint_ordered_ranges(vector,v0,used,descriptors);start_units=self.evaluations
    joint=self.trial(vector,base['look'],base['bw'],'jacobian/joint-step',reference=base)
    geometry=[i for i in used if i in descriptors]
    if geometry:self._record({'branch':'joint_finite_step','status':'no_result' if joint is None else joint['status'],
      'requested_normalized_steps':{self.space.dimensions[i].name:float(requested[i]-v0[i]) for i in geometry},
      'effective_normalized_steps':{self.space.dimensions[i].name:float(vector[i]-v0[i]) for i in geometry},'ordered_range_groups':ordered,
      'new_invocation_units':self.evaluations-start_units,'public_evaluator_invoked_now':bool(joint is not None and self.evaluations>start_units and joint.get('public_evaluator_invoked')),
      'pixel_effect_vs_reference':'not_measured' if joint is None else joint.get('pixel_effect_vs_reference','not_measured')})
   damping=max(.001,damping/2) if self.loss(self.best)<before else damping*10

 def run(self):
  summary=super().run();rows=[] if not self.unit_trace.exists() else [json.loads(line) for line in self.unit_trace.read_text().splitlines()]
  summary['physical_steps']={'helper':self.protocol['physical_fine_units'],'records':len(rows),'public_probe_invocations':sum(row.get('public_evaluator_invoked_now',False) for row in rows),
   'cache_reuses':sum(row.get('cache_reused',False) for row in rows),'reference_recovery_invocation_units':sum(row.get('reference_recovery_invocation_units',0) for row in rows),'zero_pixel_effect':sum(row.get('pixel_effect_vs_reference')=='exactly_zero' for row in rows),
   'statuses':{status:sum(row['status']==status for row in rows) for status in sorted({row['status'] for row in rows})},
   'trace_file':'physical_steps.jsonl','scope':'Geometry finest/derivative steps only; global/coarse/topology/allocation unchanged; no output-space impossibility claim'}
  atomic_json(self.destination/'search_summary.json',summary);return summary
