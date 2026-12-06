import copy,json
import numpy as np
import pytest
from action_units_v2 import compile_model_actions
from .space import PolicySpace,Dimension
from .solver import Search,Objective
from .local_space import LocalPolicySpace


def identity():
    return {'contract_version':'action_units_v2/1','executor_bundle_sha256':'a'*64,
      'preprocess_sha256':'b'*64,'action_order_sha256':'c'*64,'resolution_policy_sha256':'d'*64,
      'mask_policy_sha256':'e'*64,'calibration_sha256':None,'canonical_context_long_edge':512,
      'tool_versions':{'dehaze':'fixture-dehaze','clarity':'fixture-clarity'},
      'legacy_op_order':['wb','look','profile','calibration','exposure','contrast','highlights','shadows','whites','blacks','tone_joint','texture','vibsat','curves','hsl','bw','grade','nr_luminance','nr_colour','sharpen','vignette','grain','local'],
      'new_tool_order':['dehaze','clarity']}


def test_geometry_accounting_includes_explicit_warp_and_matches_executor():
    from .accounting import geometry_point_budget
    calls=[{'op':'mask','params':{'name':'m','spec':{'kind':'linear','zero':[0,0],'full':[1,1]}}}]
    assert geometry_point_budget(calls)=={'mask_points':2,'warp_points':0,'total':2}
    calls.append({'op':'warp','params':{'quad':[[0,0],[1,0],[1,1],[0,1]]}})
    receipt={'geometry_point_budget':{'mask_points':2,'warp_points':4,'total':6,'limit':1024}}
    assert geometry_point_budget(calls,receipt)==receipt['geometry_point_budget']
    with pytest.raises(ValueError,match='differs'):
        geometry_point_budget(calls,{'geometry_point_budget':{'mask_points':2,'warp_points':0,'total':2,'limit':1024}})


def test_global_public_programs_keep_native_curve_knots_and_all_signs():
    calls=[{'op':'exposure','params':{'Exposure2012':.4}},
           {'op':'curves','params':{'curves':{'ToneCurvePV2012':[[0,0],[71,50],[183,220],[255,255]]}}}]
    space=PolicySpace(identity(),calls)
    result=space.calls(space.source)
    compile_model_actions(result,space.identity)
    points=next(c['params']['curves']['ToneCurvePV2012'] for c in result if c['op']=='curves')
    assert [71,50] in points and [183,220] in points
    for tool in ['dehaze','clarity']:
        index=next(i for i,d in enumerate(space.dimensions) if d.op==tool and d.key=='amount')
        for value,expected in [(0,-1),(1,1)]:
            vector=space.default.copy();vector[index]=value
            emitted=space.calls(vector)
            compile_model_actions(emitted,space.identity)
            assert next(c['params']['amount'] for c in emitted if c['op']==tool)==expected


def test_local_masks_are_public_finite_geometry_and_targeted_calls():
    from policy_masks_v3 import definitions
    adapter=LocalPolicySpace({'subject':{'kind':'radial','center':[.4,.5],'radius':[.2,.3]}},include_generic=False)
    space=PolicySpace(identity(),local_adapter=adapter)
    vector=space.default.copy()
    for i,d in enumerate(space.dimensions):
        if d.target=='subject' and d.op=='exposure':vector[i]=d.normalized(.7)
        if d.target=='subject' and d.op=='mask' and d.key=='center/0':vector[i]=d.normalized(.6)
        if d.target=='subject' and d.op=='bw' and d.key=='ConvertToGrayscale':vector[i]=1
    calls=space.calls(vector);masks,body=definitions(calls)
    assert masks['subject']['center'][0]==pytest.approx(.6)
    assert any(c['op']=='exposure' and c['params'].get('target')=='subject' and c['params']['Exposure2012']==pytest.approx(.7) for c in body)
    assert any(c['op']=='bw' and c['params'].get('target')=='subject' and c['params']['ConvertToGrayscale'] is True for c in body)
    assert 'raster' not in json.dumps(calls) and 'corrections' not in json.dumps(calls)
    encoded=space.encode(calls)
    replay=space.calls(encoded)
    masks2,body2=definitions(replay)
    assert masks2['subject']['center'][0]==pytest.approx(.6)
    assert any(c['op']=='exposure' and c['params'].get('target')=='subject' and c['params']['Exposure2012']==pytest.approx(.7) for c in body2)


class FixtureSpace:
    def __init__(self):
        self.identity={'fixture':'same-executor'};self.dimensions=[Dimension('x','x',0,1,.5),Dimension('y','y',0,1,.5)]
        self.active=np.array([0,1]);self.default=np.array([.5,.5]);self.source=np.array([.9,.9]);self.source_look=None;self.source_calls=[];self.look_names=[None]
    def calls(self,v,look=None,bw=False):return [{'op':'fixture','params':{'x':float(v[0]),'y':float(v[1]),'bw':bw}}]
    def encode(self,calls):return np.array([calls[0]['params']['x'],calls[0]['params']['y']])
    def receipt(self):return {'fixture':'two actual scalar controls'}


def test_search_resumes_same_space_and_rejects_executor_drift(tmp_path):
    space=FixtureSpace()
    def evaluate(calls):
        p=calls[0]['params'];return {'de00_mean':(p['x']-.2)**2+(p['y']-.7)**2}
    first=Search(space,evaluate,tmp_path,{'budget':20,'per_pair_goal':-1,'wall_seconds':10,'random_subspace_trials_per_round':1})
    a=first.run();assert a['evaluations']>=20 and a['best']['metrics']['de00_mean']<.1
    second=Search(space,evaluate,tmp_path,{'budget':40,'per_pair_goal':-1,'wall_seconds':10,'random_subspace_trials_per_round':1})
    b=second.run();assert b['evaluations']>=40 and b['best']['metrics']['de00_mean']<=a['best']['metrics']['de00_mean']
    other=FixtureSpace();other.identity={'fixture':'changed-executor'}
    with pytest.raises(ValueError,match='changed'):Search(other,evaluate,tmp_path,{'budget':60,'per_pair_goal':-1,'wall_seconds':10,'random_subspace_trials_per_round':1})


def test_initial_only_geometry_seeds_are_evaluated_without_diluting_full_starts(tmp_path):
    space=FixtureSpace();space.seed_programs={'geometry-proposal':space.calls(np.array([.2,.7]))}
    space.initial_only_seed_programs={'geometry-proposal'}
    def evaluate(calls):
        p=calls[0]['params'];return {'de00_mean':(p['x']-.2)**2+(p['y']-.7)**2}
    result=Search(space,evaluate,tmp_path,{'budget':25,'per_pair_goal':-1,'wall_seconds':10,'random_subspace_trials_per_round':1}).run()
    trace=[json.loads(line) for line in (tmp_path/'trace.jsonl').read_text().splitlines()]
    matching=[r for r in trace if r['phase'].startswith('known-witness/geometry-proposal/')]
    assert len(matching)==1 and matching[0]['phase'].endswith('/initial')
    assert result['best']['metrics']['de00_mean']==0


def test_objective_is_human_target_similarity_and_refuses_invalid_pixels():
    target=np.full((8,12,3),.4,np.float32);metric=Objective(target)
    assert metric(target)['de00_mean']==0
    assert metric(target+.1)['de00_mean']>0
    with pytest.raises(ValueError):metric(np.full_like(target,np.nan))


def test_joint_parameter_refinement_compensates_correlated_controls(tmp_path):
    from .refine import refine
    space=FixtureSpace()
    def pixels(calls):
        p=calls[0]['params'];x,y=p['x'],p['y']
        return np.broadcast_to(np.array([.2+.3*x+.1*y,.1+.1*x+.3*y,.15+.1*x-.1*y],np.float32),(16,24,3)).copy()
    target=pixels(space.calls(np.array([.2,.7])))
    class Evaluator:
        def __init__(self):self.target=target;self.last=None;self.objective=Objective(target)
        def __call__(self,calls):
            output=pixels(calls);self.last=(None,output,{})
            return self.objective(output)
        def replay(self,calls):
            metrics=self(calls)
            return {'metrics':metrics,'output':self.last[1],'model_calls':calls,'replay_status':'exact fixture policy replay'}
    result,replay=refine(space,Evaluator(),space.calls(space.source),tmp_path,budget=30,goal=.05,
        protocol={'normalized_step_cap':.3,'sample_stride':2})
    assert result['best']['de00_mean']<.05
    assert result['evaluations']<=30
    params=replay['model_calls'][0]['params']
    assert abs(params['x']-.2)<.01 and abs(params['y']-.7)<.01


def test_joint_refiner_traces_invalid_geometry_proposals_instead_of_aborting(tmp_path):
    from .refine import refine
    from policy_geometry_v5.operators import GeometryInvalid
    space=FixtureSpace();space.source=np.array([.5,.5]);valid_calls=space.calls
    def calls(v,look=None,bw=False):
        if v[0]>.55:raise GeometryInvalid('quad_convexity','invalid proposal fixture')
        return valid_calls(v,look,bw)
    space.calls=calls
    class Evaluator:
        target=np.full((8,8,3),.2,np.float32)
        def __init__(self):self.last=None;self.objective=Objective(self.target)
        def __call__(self,calls):
            p=calls[0]['params'];output=np.full_like(self.target,.1+.2*p['x']+.1*p['y'])
            self.last=(None,output,{})
            return self.objective(output)
        def replay(self,calls):
            return {'metrics':self(calls),'replay_status':'exact fixture replay','model_calls':calls}
    result,_=refine(space,Evaluator(),space.calls(space.source),tmp_path,budget=12,goal=-1,
        protocol={'normalized_difference':.2,'iterations':2})
    rows=[json.loads(line) for line in (tmp_path/'trace.jsonl').read_text().splitlines()]
    assert any(row['status']=='refused' and 'quad_convexity' in row['error'] and row['program_sha256'] is None for row in rows)
    assert result['public_replay']=='exact fixture replay'


def test_v4_capabilities_activate_details_and_preserve_integer_seed():
    current=identity();current['legacy_op_order'].append('blur')
    current['actionable_detail_tools']=['blur','nr_luminance','nr_colour','sharpen','grain']
    calls=[{'op':'grain','params':{'GrainAmount':20,'GrainSeed':123456789}},
           {'op':'blur','params':{'radius':4,'shape':'disk','boost':.2}}]
    local=LocalPolicySpace({'m':{'kind':'radial','center':[.5,.5],'radius':[.3,.3]}},include_generic=False,identity=current)
    space=PolicySpace(current,calls,local_adapter=local)
    assert not any(d.inert for d in space.dimensions if d.op in current['actionable_detail_tools'])
    seed=next(d for d in space.dimensions if d.op=='grain' and d.key=='GrainSeed' and d.target is None)
    assert seed.integer and seed.frozen
    assert space.names.index(seed.name) not in space.active
    encoded=space.calls(space.source)
    assert next(c['params']['GrainSeed'] for c in encoded if c['op']=='grain' and 'target' not in c['params'])==123456789
    blur=next(c['params'] for c in encoded if c['op']=='blur' and 'target' not in c['params'])
    assert blur['radius']==4 and blur['shape']=='disk' and blur['boost']==.2


def test_sealed_source_paths_rebind_without_metadata_mutation(tmp_path):
    from .study import source_path
    row={'path':'/burner/stage/sources/abc'}
    before=copy.deepcopy(row)
    assert source_path(row,{'/burner/stage':str(tmp_path)})==tmp_path/'sources'/'abc'
    assert row==before


def geometry_identity():
    result=identity();result['legacy_op_order'].insert(0,'warp');result['geometry_ops']=['warp']
    return result


def test_v5_quad_search_is_global_only_finite_and_round_trips():
    from policy_geometry_v5.operators import GeometryInvalid
    current=geometry_identity()
    quad=[[.1,.08],[.9,.12],[.93,.91],[.07,.95]]
    calls=[{'op':'warp','params':{'quad':quad}}]
    local=LocalPolicySpace({},identity=current)
    space=PolicySpace(current,calls,local_adapter=local)
    dims=[d for d in space.dimensions if d.op=='warp']
    assert len(dims)==8 and all(d.target is None for d in dims)
    emitted=space.calls(space.encode(calls))
    assert next(c['params']['quad'] for c in emitted if c['op']=='warp')==quad
    assert 'derived_matrix' not in json.dumps(emitted)
    assert all(d.op!='warp' for d in local.dimensions())
    assert len([name for name in space.seed_programs if name.startswith('generic-public-quad/')])==6
    invalid=space.default.copy()
    for i,d in enumerate(space.dimensions):
        if d.op=='warp' and d.key=='quad/1/0':invalid[i]=0
    with pytest.raises(GeometryInvalid):space.calls(invalid)
    assert not any(c['op']=='warp' for c in space.calls(space.default))


def test_geometry_admission_and_original_native_mask_fates_are_explicit(monkeypatch):
    from . import study
    flags={'needs_homography':True,'framing_matches':False}
    with pytest.raises(ValueError,match='unavailable'):study.admit_geometry((100,200,3),(100,200,3),flags,identity())
    study.admit_geometry((100,200,3),(100,200,3),flags,geometry_identity())
    with pytest.raises(ValueError,match='aspect'):study.admit_geometry((100,200,3),(100,100,3),flags,geometry_identity())
    def refuse(*args,**kwargs):raise AssertionError('native original-coordinate mask converter must not run for free warp search')
    monkeypatch.setattr(study,'build_local_seed',refuse)
    frame=type('Frame',(),{'source_sha256':'transformed-source-sha'})()
    parsed={'local':{'corrections':[{},{}]}}
    seed=study.local_seed_for_frame(parsed,frame,{'source_sha256_float32':'original-source-sha'},geometry_identity(),'unused')
    assert seed['mask_specs']=={} and seed['source_calls']==[]
    assert seed['receipt']['native_correction_count']==2
    assert seed['receipt']['status']=='pending_native_mask_frame_conversion'
    assert seed['receipt']['native_source_alignment_claim'] is False


def test_actual_v5_fit_replay_keeps_immutable_original_source_binding(monkeypatch):
    from pathlib import Path
    import cv2,jpath_fast,training_renderer,recipe_renderer
    from policy_geometry_v5.runtime import GeometryPolicyRenderer
    from policy_geometry_v5.operators import warp_rgb
    from .evaluator_v3 import PolicyV3Evaluator
    cfg=Path('/path/to/2026-10-22/can/work/renderer_v3_cache/cfg_looks.json')
    models=Path('/path/to/jpath_20261019/fast/models_s3g')
    if not cfg.exists() or not models.exists():pytest.skip('actual measured numeric bundle unavailable')
    cv2.setNumThreads(0);monkeypatch.setattr(training_renderer,'_ACTIVE_BUNDLE_SHA',None)
    renderer=GeometryPolicyRenderer(jpath_fast.Fast(cfg,models),look_catalog={})
    y,x=np.mgrid[:64,:96].astype(np.float32)
    source=np.stack([.1+.7*x/96,.1+.7*y/64,.3+.08*np.sin(x*.3)],-1).astype(np.float32)
    quad=[[.12,.1],[.91,.06],[.96,.91],[.08,.95]];target,_=warp_rgb(source,quad)
    evaluator=PolicyV3Evaluator(renderer,source,target,recipe_renderer.recipe_from_settings({}),'v5-fit-fixture')
    original=evaluator.original_source_sha256;before=evaluator.original_canonical_rgb.copy()
    calls=[{'op':'warp','params':{'quad':quad}}]
    replay=evaluator.replay(calls,export=True)
    assert replay['metrics']['de00_mean']<1e-5
    assert replay['export_diagnostics']['human_final_native_metrics']['de00_mean']==0
    assert evaluator.context.frame.source_sha256!=original
    assert evaluator.original_source_sha256==original and np.array_equal(evaluator.original_canonical_rgb,before)
    evaluator([])
    assert evaluator.context.frame.source_sha256==original
