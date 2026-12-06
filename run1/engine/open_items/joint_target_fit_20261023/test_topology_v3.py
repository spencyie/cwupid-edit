import copy,json
import numpy as np
import pytest
from policy_masks_v3 import definitions
from .topology_v3 import select,KINDS
from .solver_v3 import TopologySearch,VERSION
from .test_search import FixtureSpace


SPECS={
 'linear':{'kind':'linear','zero':[.5,.8],'full':[.5,.2]},
 'radial':{'kind':'radial','center':[.5,.5],'radius':[.3,.3]},
 'polygon':{'kind':'polygon','points':[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]},
 'brush':{'kind':'brush','dabs':[{'point':[.5,.5],'radius':.1}]},
 'luminance':{'kind':'luminance','range':[.1,.2,.7,.9]},
 'color':{'kind':'color','point':[.5,.5],'radius':20},
 'combine':{'kind':'combine','components':[{'mode':'add','spec':{'kind':'radial','center':[.5,.5],'radius':[.4,.4]}}]}}


class Evaluator:
    identity={'fixture':'public-topology'}
    original_source_sha256='a'*64
    target=np.full((8,12,3),.4,np.float32)
    context=object()
    def __init__(self):
        self.calls=[];self.renderer=type('Renderer',(),{'normalize':lambda _,calls:copy.deepcopy(calls)})()
    def __call__(self,calls):
        self.calls.append(copy.deepcopy(calls));specs,body=definitions(calls)
        loss=1. if not specs else (KINDS.index(next(iter(specs.values()))['kind'])+1)/10
        return {'de00_mean':loss,'mse':loss/100}


def proposals(context,base_calls,**kwargs):
    programs={};rows=[]
    for kind in KINDS:
        for profile,amount in [('positive',.4),('negative',-.4)]:
            name='source-topology/'+kind+'/'+profile;target='proposal_'+kind
            programs[name]=copy.deepcopy(base_calls)+[{'op':'mask','params':{'name':target,'spec':SPECS[kind]}},
                {'op':'exposure','params':{'Exposure2012':amount,'target':target}}]
            rows.append({'name':name,'kind':kind})
    return {'programs':programs,'receipt':{'proposals':rows,'refusals':[]}}


def test_all14_and_base_execute_before_stopping_two_kinds_refine_and_budget_is_shared(tmp_path):
    evaluator=Evaluator();result=select(evaluator,[],tmp_path,_propose=proposals,budget=3600,wall_seconds=1200)
    assert len(evaluator.calls)==15 and result['all14_and_base_evaluated']
    assert result['phase_cost_units']==16 and result['remaining_joint_budget']==3584
    assert result['proposer_public_context_replays_charged']==1
    assert len(result['programs'])==14 and len(result['selected_topologies'])==2
    assert [row['kind'] for row in result['selected_topologies']]==['linear','radial']
    assert result['best']['model_calls']==result['programs']['source-topology/linear/positive']
    assert sum(fate=='literal_only_not_refined' for fate in result['kind_fates'].values())==5
    calls=len(evaluator.calls)
    assert select(evaluator,[],tmp_path,_propose=proposals,budget=3600,wall_seconds=1200)==result
    assert len(evaluator.calls)==calls
    changed=Evaluator();changed.target=changed.target+.01
    with pytest.raises(ValueError,match='binding changed'):select(changed,[],tmp_path,_propose=proposals,budget=3600,wall_seconds=1200)


def test_refusals_and_tight_budget_keep_base_and_every_denominator_fate(tmp_path):
    evaluator=Evaluator()
    def refused(*args,**kwargs):raise ValueError('source proposer unavailable')
    result=select(evaluator,[],tmp_path/'refused',_propose=refused)
    assert result['best']['name']=='literal_base' and len(result['rows'])==15
    assert not result['all14_and_base_evaluated'] and result['phase_cost_units']==16
    assert all(fate=='pending_or_refused_no_successful_literal' for fate in result['kind_fates'].values())
    small=select(Evaluator(),[],tmp_path/'small',_propose=proposals,budget=8)
    assert small['phase_cost_units']<=7 and small['remaining_joint_budget']>=1
    assert any(row['status'].startswith('unattempted') for row in small['rows'])


def test_interrupted_invocation_is_not_rerun_or_credited_with_a_metric(tmp_path):
    class Interrupted(Evaluator):
        def __call__(self,calls):
            if self.calls:raise KeyboardInterrupt('simulated interrupted public invocation')
            return super().__call__(calls)
    with pytest.raises(KeyboardInterrupt):select(Interrupted(),[],tmp_path,_propose=proposals)
    resumed=Evaluator();result=select(resumed,[],tmp_path,_propose=proposals)
    assert not resumed.calls and result['phase_cost_units']==3
    assert result['best']['name']=='literal_base' and len(result['rows'])==15
    assert result['interrupted_resume_conservative_wall_charge'] and not result['all14_and_base_evaluated']
    assert result['remaining_joint_wall_seconds']<=1080
    assert any(row['status']=='interrupted_public_trial' for row in result['rows'])


def test_only_best_initial_only_proposal_may_become_coarse_branch(tmp_path):
    space=FixtureSpace();space.seed_programs={f'topology/{i}':space.calls(np.array([.05+i*.05,.7])) for i in range(14)}
    space.initial_only_seed_programs=set(space.seed_programs)
    def metric(calls):
        p=calls[0]['params'];return {'de00_mean':(p['x']-.2)**2+(p['y']-.7)**2}
    search=TopologySearch(space,metric,tmp_path,{'budget':180,'wall_seconds':10,'per_pair_goal':-1,'allocation_stage':'joint','use_jacobian':False})
    starts=[];original=search._sweep
    def sweep(start,*args,**kwargs):
        if args and args[1]=='coarse/coordinate':starts.append(start['phase'])
        return original(start,*args,**kwargs)
    search._sweep=sweep;result=search.run()
    assert result['protocol']['version']==VERSION
    assert sum('topology/' in phase for phase in starts)<=1
    assert result['best']['metrics']['de00_mean']<.001
    trace=[json.loads(line) for line in (tmp_path/'trace.jsonl').read_text().splitlines()]
    assert any(row['allocation_phase']=='fine_a' for row in trace)
    assert any(row['name']=='fine_b' and row['reserved_units']>0 for row in result['allocation'])
