import json,time
import numpy as np
import pytest
from .space import Dimension
from .solver import Objective
from .solver_v2 import AllocationSearch


class ManySpace:
 def __init__(self,n=96):
  self.identity={'fixture':'public finite many-control program'};self.dimensions=[Dimension('fixture',str(i),0,1,.5) for i in range(n)]
  self.active=np.arange(n);self.default=np.full(n,.5);self.source=np.full(n,.8);self.source_look=None;self.source_calls=[];self.look_names=[None];self.seed_programs={}
 def calls(self,v,look=None,bw=False):return [{'op':'fixture','params':{'values':list(map(float,v)),'bw':bool(bw)}}]
 def encode(self,calls):return np.array(calls[0]['params']['values'])
 def receipt(self):return {'fixture_dimensions':len(self.dimensions),'seeds':self.seed_programs}


def test_many_dimensions_reach_reserved_fine_budget_and_keep_best(tmp_path):
 space=ManySpace()
 def objective(calls):return {'de00_mean':1+float(np.mean((np.array(calls[0]['params']['values'])-.2)**2))}
 result=AllocationSearch(space,objective,tmp_path,{'budget':90,'wall_seconds':30,'allocation_stage':'global','per_pair_goal':-1}).run()
 phases={p['name']:p for p in result['allocation']}
 assert result['evaluations']<=90 and phases['coarse']['used_units']<=22
 assert phases['fine']['used_units']>=50
 assert result['best']['metrics']['de00_mean']<=objective(space.calls(space.source))['de00_mean']
 assert result['per_phase_coverage']['fine']['actual_publicly_tested_search_dimensions']
 assert result['per_phase_coverage']['fine']['unattempted_search_dimensions']
 resumed=AllocationSearch(space,objective,tmp_path,{'budget':90,'wall_seconds':30,'allocation_stage':'global','per_pair_goal':-1}).run()
 assert resumed['evaluations']==result['evaluations'] and resumed['best']==result['best']


def test_literal_witness_survives_lossy_search_parameterization(tmp_path):
 space=ManySpace(8);calls=space.calls(space.default);calls[0]['params']['literal_only']=True;space.seed_programs={'retained-finite':calls}
 def objective(program):return {'de00_mean':.2 if program[0]['params'].get('literal_only') else 1+sum(program[0]['params']['values'])}
 result=AllocationSearch(space,objective,tmp_path,{'budget':60,'wall_seconds':30,'allocation_stage':'global','per_pair_goal':-1}).run()
 assert result['best']['metrics']['de00_mean']==.2
 assert result['best']['model_calls'][0]['params']['literal_only'] is True


def test_many_dimensions_reach_both_joint_fine_reservations(tmp_path):
 space=ManySpace(192)
 def objective(calls):return {'de00_mean':1+float(np.mean((np.array(calls[0]['params']['values'])-.2)**2))}
 result=AllocationSearch(space,objective,tmp_path,{'budget':360,'wall_seconds':30,'allocation_stage':'joint','use_jacobian':False,'per_pair_goal':-1}).run()
 phases={p['name']:p for p in result['allocation']}
 assert phases['coarse']['used_units']<=90
 assert phases['fine_a']['used_units']==90
 assert phases['jacobian']['used_units']==0
 assert phases['fine_b']['used_units']>=160
 assert result['evaluations']<=360
 assert result['per_phase_coverage']['fine_b']['actual_publicly_tested_search_dimensions']


class ImageEvaluator:
 def __init__(self,space):
  self.calls=0;self.target=self.pixels(space.calls(np.array([.2,.7])));self.last=None;self.objective=Objective(self.target)
 def pixels(self,calls):
  x,y=calls[0]['params']['values']
  return np.broadcast_to(np.array([.2+.3*x+.1*y,.1+.1*x+.3*y,.15+.1*x-.1*y],np.float32),(16,24,3)).copy()
 def __call__(self,calls):
  self.calls+=1;output=self.pixels(calls);self.last=(None,output,{})
  return self.objective(output)


def test_resume_refuses_a_changed_actual_human_target(tmp_path):
 space=ManySpace(2);evaluator=ImageEvaluator(space)
 AllocationSearch(space,evaluator,tmp_path,{'budget':50,'wall_seconds':30,'allocation_stage':'global'})
 evaluator.target=evaluator.target+.01
 with pytest.raises(ValueError,match='changed'):
  AllocationSearch(space,evaluator,tmp_path,{'budget':50,'wall_seconds':30,'allocation_stage':'global'})


def test_cache_rerender_refusal_and_actual_field_coverage_are_counted(tmp_path):
 space=ManySpace(2);evaluator=ImageEvaluator(space);search=AllocationSearch(space,evaluator,tmp_path,{'budget':50,'wall_seconds':30,'allocation_stage':'global','per_pair_goal':-1})
 search.phase_name='fine';search.phase_limit=50;search.phase_wall=30;search.phase_started=time.monotonic()
 base=search.trial(space.default,None,False,'fixture/first')
 search.trial(space.default,None,False,'fixture/cache')
 search.pixel_cache.clear();search.trial(space.default,None,False,'fixture/rerender',need_pixels=True)
 assert evaluator.calls==2 and search.evaluations==2
 vector=space.default.copy();vector[0]=.51
 actual=search.trial(vector,None,False,'fixture/coordinate',dimension=space.dimensions[1].name,reference=base)
 assert actual['tested_search_dimensions']==[space.dimensions[0].name]
 assert actual['changed_policy_fields']==['fixture/global/values/0']
 original=space.calls
 def bad(v,*args):
  if v[0]>.95:raise ValueError('invalid explicit finite geometry')
  return original(v,*args)
 space.calls=bad;vector[0]=1
 refused=search.trial(vector,None,False,'fixture/refused',dimension=space.dimensions[0].name,reference=base)
 assert refused['status']=='refused' and refused['public_evaluator_invoked'] is False
 assert refused['tested_search_dimensions']==[]
 assert search.evaluations==4 and evaluator.calls==3
 assert len((tmp_path/'trace.jsonl').read_text().splitlines())==4


def test_bounded_jacobian_phase_runs_through_real_image_objective(tmp_path):
 space=ManySpace(2);evaluator=ImageEvaluator(space)
 result=AllocationSearch(space,evaluator,tmp_path,{'budget':180,'wall_seconds':30,'allocation_stage':'joint','per_pair_goal':-1}).run()
 phases={p['name']:p for p in result['allocation']}
 assert phases['jacobian']['used_units']>0
 assert result['evaluations']<=180 and evaluator.calls<=result['evaluations']
 assert result['best']['metrics']['de00_mean']<.1
 assert phases['fine_b']['reserved_units']>=50
