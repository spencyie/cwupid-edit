"""Source-free synthetic mask/math regressions, no photo or native export."""
import copy,json,time
import numpy as np
import pytest
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import resize
from policy_masks_v3 import validate,rasterize
from .local_space import _geometry_dimensions,_set_path,_ordered_ranges
from .space import Dimension
from .solver import Objective
from .solver_v3 import TopologySearch
from .solver_v4 import PhysicalFineSearch
from .test_solver_v2 import ManySpace


class MaskSpace:
 def __init__(self,spec,active_keys):
  self.spec=validate(spec);self.identity={'fixture':'generated finite mask plus local exposure'}
  self.dimensions=_geometry_dimensions('m',self.spec)+[Dimension('exposure','Exposure2012',-3,3,0,target='m')]
  self.active=np.array([i for i,d in enumerate(self.dimensions) if d.key in active_keys],int)
  self.default=np.array([d.normalized(d.default) for d in self.dimensions]);self.source=self.default.copy();self.source[-1]=self.dimensions[-1].normalized(.4)
  self.source_look=None;self.source_calls=self.calls(self.source);self.look_names=[None];self.seed_programs={};self.initial_only_seed_programs=set()
 def calls(self,vector,look=None,bw=False):
  spec=copy.deepcopy(self.spec)
  for d,v in zip(self.dimensions,vector):
   if d.op=='mask':_set_path(spec,d.key,d.actual(v))
  _ordered_ranges(spec)  # owner behavior: v4 must guard before this relabels
  return [{'op':'mask','params':{'name':'m','spec':spec}}, {'op':'exposure','params':{'Exposure2012':self.dimensions[-1].actual(vector[-1]),'target':'m'}}]
 def encode(self,calls):
  spec=calls[0]['params']['spec'];values=[]
  for d in self.dimensions:
   if d.op!='mask':values.append(d.normalized(calls[-1]['params']['Exposure2012']));continue
   node=spec
   for key in d.key.split('/'):node=node[int(key) if isinstance(node,list) else key]
   values.append(d.normalized(node))
  return np.array(values)
 def receipt(self):return {'mask':self.spec,'active':[self.dimensions[i].name for i in self.active]}


class MaskEvaluator:
 def __init__(self,space,target_spec=None,constant=False):
  self.space=space;self.calls=0;self.last=None;self.constant=constant
  y,x=np.mgrid[:128,:256].astype(np.float32);self.source=np.stack([x/255,y/127,(x/255+y/127)/2],axis=-1)
  self.original_canonical_rgb=resize(self.source,(32,64));self.target=self.pixels([{'op':'mask','params':{'spec':validate(target_spec or space.spec)}}]);self.objective=Objective(self.target)
 def pixels(self,calls):
  spec=next(c['params']['spec'] for c in calls if c['op']=='mask')
  if self.constant:return np.full((32,64,3),.4,np.float32)
  mask=resize(rasterize(spec,self.source.shape[:2],self.source),(32,64))
  return np.repeat((.15+.5*mask)[...,None],3,axis=-1).astype(np.float32)
 def __call__(self,calls):
  self.calls+=1;rgb=self.pixels(calls);self.last=(None,rgb,{'program_sha256':digest(calls)});return self.objective(rgb)


def initialized(cls,space,evaluate,destination,budget=200,phase='fine_b'):
 search=cls(space,evaluate,destination,{'budget':budget,'wall_seconds':30,'allocation_stage':'joint','per_pair_goal':-1})
 search.phase_name=phase;search.phase_limit=budget;search.phase_wall=30;search.phase_started=time.monotonic()
 base=search.trial(space.source,None,False,'fixture/base');return search,base


def unit_rows(search):return [] if not search.unit_trace.exists() else [json.loads(line) for line in search.unit_trace.read_text().splitlines()]


def test_quarter_pixel_finest_reaches_target_that_old_minimum_skips(tmp_path):
 spec={'kind':'radial','center':[.5,.5],'radius':[.28,.4],'feather':.5};target={**spec,'center':[.5+.25/64,.5]};space=MaskSpace(spec,['center/0'])
 old,base=initialized(TopologySearch,space,MaskEvaluator(space,target),tmp_path/'v3');old._sweep(base,[.003],'fixture/fine',fine=True)
 new,base=initialized(PhysicalFineSearch,space,MaskEvaluator(space,target),tmp_path/'v4');new._sweep(base,[.003],'fixture/fine',fine=True)
 assert new.best['metrics']['de00_mean']<1e-5
 assert old.best['metrics']['de00_mean']>new.best['metrics']['de00_mean']+.01
 physical=[row for row in unit_rows(new) if row.get('branch')=='physical_finest' and row['status']=='ok']
 assert physical and all(abs(row['actual_parameter_change'])*64<=.25000001 for row in physical)
 assert any(row['pixel_effect_vs_reference']=='nonzero' for row in physical)


def test_global_trials_and_coarse_mask_search_remain_identical(tmp_path):
 def objective(calls):return {'de00_mean':1+float(np.mean((np.array(calls[0]['params']['values'])-.2)**2))}
 space=ManySpace(8);traces=[]
 for cls,name in [(TopologySearch,'old'),(PhysicalFineSearch,'new')]:
  result=cls(space,objective,tmp_path/name,{'budget':90,'wall_seconds':30,'allocation_stage':'global','per_pair_goal':-1}).run()
  traces.append([(r['phase'],r['vector'],r['look'],r['bw'],r['status']) for r in map(json.loads,(tmp_path/name/'trace.jsonl').read_text().splitlines())])
 assert traces[0]==traces[1]
 space=MaskSpace({'kind':'radial','center':[.5,.5],'radius':[.2,.4],'feather':.5},['center/0']);traces=[]
 for cls,name in [(TopologySearch,'coarse_old'),(PhysicalFineSearch,'coarse_new')]:
  search,base=initialized(cls,space,MaskEvaluator(space),tmp_path/name);search._sweep(base,[.15,.06],'fixture/coarse',fine=False)
  traces.append([(r['vector'],r['metrics']) for r in map(json.loads,(tmp_path/name/'trace.jsonl').read_text().splitlines())])
 assert traces[0]==traces[1]


@pytest.mark.parametrize('spec,key,kind',[
 ({'kind':'color','point':[.5,.5],'radius':20,'softness':.5},'point/0','discrete_native_source_pixel'),
 ({'kind':'polygon','points':[[.2,.2],[.8,.2],[.5,.8]],'feather':0},'points/0/0','discrete_native_polygon_vertex')])
def test_native_integer_neighbors_are_explicit_and_never_jacobian_columns(tmp_path,spec,key,kind):
 space=MaskSpace(spec,[key]);search,base=initialized(PhysicalFineSearch,space,MaskEvaluator(space),tmp_path)
 proposals=search._geometry_values(int(space.active[0]),base,.003)
 neighbors=[p for p in proposals if p[2]=='native_integer_neighbor'];assert len(neighbors)==2
 descriptor=neighbors[0][3];assert descriptor['kind']==kind and not descriptor['derivative_allowed']
 assert [round(space.dimensions[space.active[0]].actual(p[0])*(255 if kind.endswith('source_pixel') else 256)-(0 if kind.endswith('source_pixel') else .5)) for p in neighbors]==[descriptor['current_index']-1,descriptor['current_index']+1]
 search._sweep(base,[.003],'fixture/fine',fine=True);before=search.evaluations;search._jacobian()
 assert search.evaluations==before
 assert any(row['status']=='skipped_nonderivative_branch' for row in unit_rows(search))


def test_ordered_luminance_derivatives_and_joint_steps_do_not_relabel_indices(tmp_path):
 spec={'kind':'luminance','range':[.2,.4,.41,.8]};space=MaskSpace(spec,['range/1','range/2']);search,base=initialized(PhysicalFineSearch,space,MaskEvaluator(space),tmp_path)
 i=next(i for i,d in enumerate(space.dimensions) if d.key=='range/1');d=space.dimensions[i];value,note=search._ordered(d,space.spec,base['vector'][i],d.normalized(.6),True)
 assert d.actual(value)==pytest.approx(.405) and note['restricted_without_sorting']
 vector=np.array(base['vector']);descriptors={}
 for index in space.active:
  desc,node=search._describe(int(index),base,'derivative');descriptors[int(index)]=(desc,node)
  vector[index]+=.08 if space.dimensions[index].key.endswith('/1') else -.08
 notes=search._joint_ordered_ranges(vector,np.array(base['vector']),list(map(int,space.active)),descriptors)
 emitted=space.calls(vector)[0]['params']['spec']['range'];raw=[space.dimensions[i].actual(vector[i]) for i,d in enumerate(space.dimensions) if d.op=='mask' and d.key.startswith('range/')]
 assert emitted==raw==sorted(raw) and notes[0]['common_step_scale']<1 and not notes[0]['sorted_or_relabelled']


def test_refusals_zero_effect_cache_and_reference_recovery_are_honest(tmp_path):
 spec={'kind':'radial','center':[.5,.5],'radius':[.2,.4],'feather':.5};space=MaskSpace(spec,['center/0']);e=MaskEvaluator(space,constant=True);search,base=initialized(PhysicalFineSearch,space,e,tmp_path)
 index=int(space.active[0]);descriptor,node=search._describe(index,base,'fine');amount=descriptor['proposed_normalized_step'];search.pixel_cache.clear();before=search.evaluations
 search._probe(index,base,base['vector'][index]+amount,'fixture/fine',descriptor,node,amount,'physical_finest')
 first=unit_rows(search)[-1];assert first['reference_recovery_invocation_units']==1 and first['new_invocation_units']==2
 assert first['pixel_effect_vs_reference']=='exactly_zero'
 search._probe(index,base,base['vector'][index]+amount,'fixture/fine',descriptor,node,amount,'physical_finest')
 cached=unit_rows(search)[-1];assert cached['cache_reused'] and not cached['public_evaluator_invoked_now'] and cached['new_invocation_units']==0
 original=space.calls
 def refused(v,*args):
  if v[index]>base['vector'][index]+1.5*amount:raise ValueError('explicit source-free candidate refusal')
  return original(v,*args)
 space.calls=refused;search._probe(index,base,base['vector'][index]+2*amount,'fixture/refused',descriptor,node,2*amount,'physical_finest')
 final=unit_rows(search)[-1];assert final['status']=='refused' and not final['public_evaluator_invoked_now'] and final['new_invocation_units']==1
 assert e.calls==3 and search.evaluations-before==3


def test_hard_branches_inactive_angles_and_missing_frames_are_typed(tmp_path):
 spec={'kind':'radial','center':[.5,.5],'radius':[.2,.4],'feather':0};space=MaskSpace(spec,['center/0']);search,base=initialized(PhysicalFineSearch,space,MaskEvaluator(space),tmp_path/'hard');search._jacobian()
 assert any(row['status']=='skipped_nonderivative_branch' for row in unit_rows(search))
 space=MaskSpace({**spec,'feather':.5},['angle']);search,base=initialized(PhysicalFineSearch,space,MaskEvaluator(space),tmp_path/'circle');assert search._geometry_values(int(space.active[0]),base,.003)==[]
 assert unit_rows(search)[-1]['status']=='skipped_inactive_circular_orientation'
 e=MaskEvaluator(space);e.source=None;search,base=initialized(PhysicalFineSearch,space,e,tmp_path/'missing');search._sweep(base,[.003],'fixture/fine',fine=True)
 assert any(row['status']=='descriptor_refused' for row in unit_rows(search))


def test_geometry_jacobian_uses_half_pixel_and_keeps_budget_and_best(tmp_path):
 spec={'kind':'radial','center':[.5,.5],'radius':[.28,.4],'feather':.5};target={**spec,'center':[.5+1/64,.5]};space=MaskSpace(spec,['center/0'])
 search,base=initialized(PhysicalFineSearch,space,MaskEvaluator(space,target),tmp_path,budget=100,phase='jacobian');before=base['metrics']['de00_mean'];search._jacobian()
 probes=[row for row in unit_rows(search) if row.get('branch')=='physical_derivative' and row['status']=='ok']
 assert probes and all(abs(row['actual_parameter_change'])*64<=.50000001 for row in probes)
 assert search.evaluations<=100 and search.best['metrics']['de00_mean']<before
 assert any(row.get('branch')=='joint_finite_step' for row in unit_rows(search))


def test_current_nested_spec_and_actual_frame_shapes_bind_descriptor(tmp_path):
 spec={'kind':'combine','components':[{'mode':'add','spec':{'kind':'radial','center':[.5,.5],'radius':[.2,.4],'feather':.5}}]}
 space=MaskSpace(spec,['components/0/spec/angle']);e=MaskEvaluator(space);search,base=initialized(PhysicalFineSearch,space,e,tmp_path)
 radius=next(i for i,d in enumerate(space.dimensions) if d.key=='components/0/spec/radius/0');angle=int(space.active[0]);v=np.array(base['vector']);v[radius]=space.dimensions[radius].normalized(.3)
 changed=search.trial(v,None,False,'fixture/current-full-spec');desc,current=search._describe(angle,changed,'fine')
 assert current['components'][0]['spec']['radius'][0]==pytest.approx(.3)
 assert desc['current_full_mask_spec_sha256']==digest(current)
 assert desc['actual_literal_program_sha256']==digest(search._calls(changed))
 assert desc['canonical_shape']==[32,64] and desc['native_shape']==[128,256]
 assert desc['proposed_normalized_step']*360*(.3*64)*np.pi/180==pytest.approx(.25)
