"""Generated mask/math and accounting tests; no photographs or native exports."""
import copy,json,time
from types import SimpleNamespace
import numpy as np
import pytest
from action_units_v2 import digest,canonical
from algorithmic_tools_20261022.resolution_v2.context import CanonicalWorkframe,pixel_sha256
from policy_masks_v3 import definitions,point_count,rasterize,MAX_POINTS,MAX_MASKS
from policy_seed_v3 import build_local_seed
from .untrusted_native_v1 import propose,IDENTITY_QUAD
from .untrusted_stage_v1 import select


class Renderer:
    identity={'geometry_ops':['warp'],'legacy_op_order':['warp','exposure']}
    def normalize(self,calls):
        specs,_=definitions(calls)
        if len(specs)>MAX_MASKS or sum(point_count(s) for s in specs.values())+4>MAX_POINTS:raise ValueError('finite geometry cap')
        return copy.deepcopy(calls)


def context():
    y,x=np.mgrid[:48,:64].astype(np.float32)
    source=np.stack([.1+.5*x/63,.1+.5*y/47,.2+.1*x/63],-1)
    return SimpleNamespace(original=source,source_id='generated-only',renderer=Renderer(),frame=CanonicalWorkframe.from_source(source))


def binding(ctx):return {'source_sha256_float32':pixel_sha256(ctx.original),'framing_matches':None,'needs_homography':None}


def correction(i=0,sliders=None):
    return {'active':True,'amount':1.,'group':'generated','index':i,'sliders':{'LocalExposure2012':.1+i*.01} if sliders is None else sliders,'curves':{},'range':None,
        'masks':[{'what':'Mask/Gradient','active':True,'blend':0,'attrs':{'ZeroX':.1,'ZeroY':.2,'FullX':.8,'FullY':.6}}]}


def recipe(n=1):return {'local':{'corrections':[correction(i) for i in range(n)],'tables':{}}}


def test_composite_covers_thirteen_active_corrections_without_four_mask_truncation():
    ctx=context();raw=recipe(13);before=copy.deepcopy(raw);old=build_local_seed(raw,ctx.frame,geometry_binding=binding(ctx))
    assert not old['mask_specs'] and all(row['status'].startswith('pending explicit') for row in old['receipt']['corrections'])
    base=[{'op':'warp','params':{'quad':[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]}},{'op':'exposure','params':{'Exposure2012':.2}}]
    got=propose(ctx,raw,base,geometry_binding=binding(ctx))
    assert raw==before and got['literal_base']==base and len(got['programs'])==4
    composite=got['programs']['composite'];specs,body=definitions(composite)
    assert len(specs)==13 and sum(point_count(s) for s in specs.values())+4<=1024
    assert next(c['params']['quad'] for c in body if c['op']=='warp')==IDENTITY_QUAD
    assert len([c for c in body if c['params'].get('target')])==13
    assert got['receipt']['hypothesis_provenance']['composite']['covers_all_active_correction_geometries']
    assert not got['receipt']['native_alignment_claim'] and got['receipt']['known_public_renderer_invocations']==0
    assert old==build_local_seed(raw,ctx.frame,geometry_binding=binding(ctx))


def test_explicit_caps_and_dependency_fates_do_not_silently_drop_corrections():
    ctx=context();too_many=propose(ctx,recipe(17),[],geometry_binding=binding(ctx))
    assert 'composite' not in too_many['programs'] and len(too_many['programs'])==3
    assert too_many['receipt']['active_correction_count']==17
    assert too_many['receipt']['composite']['no_full_composite_claim']
    raw=recipe(5);raw['local']['corrections'][1]['masks']=[{'what':'Mask/Image','attrs':{},'active':True}]
    got=propose(ctx,raw,[],geometry_binding=binding(ctx))
    assert 'composite' not in got['programs'] and len(got['receipt']['corrections'])==5
    assert got['receipt']['corrections'][1]['status']=='pending_source_dependency'
    assert [row['source_rank'] for row in got['receipt']['hypothesis_provenance'].values()]==[0,2,3]


def test_shared_contour_budget_reserves_warp_and_exposes_approximation(monkeypatch,tmp_path):
    import jpath_masks as jm
    ctx=context();raw=recipe(3)
    for c in raw['local']['corrections'][1:]:c['masks']=[{'what':'Mask/Image','attrs':{},'active':True}]
    monkeypatch.setattr(jm,'LocalModel',lambda _:object())
    def combine(components,H,W,*args):
        y,x=np.mgrid[:H,:W];return (((x-W*.5)**2+(y-H*.5)**2)<(H*.3)**2).astype(np.float32)
    monkeypatch.setattr(jm,'combine',combine)
    got=propose(ctx,raw,[],geometry_binding=binding(ctx),model_dir=tmp_path)
    allocation=got['receipt']['contour_point_allocation']
    assert allocation['explicit_warp_points']==4 and allocation['equal_remaining_point_share']==509
    specs,_=definitions(got['programs']['composite'])
    assert len(specs)==3 and sum(point_count(s) for s in specs.values())+4<=1024
    assert all('mask_approximation' in row for row in got['receipt']['corrections'][1:])
    assert b'source_raster' not in canonical(got['programs'])


def test_new_tool_only_activation_is_explicit_and_never_native_units():
    ctx=context();raw={'local':{'corrections':[correction(sliders={'LocalDehaze':.8,'LocalClarity2012':.5})]}}
    got=propose(ctx,raw,[],geometry_binding=binding(ctx));_,body=definitions(got['programs']['composite'])
    targeted=[c for c in body if 'target' in c['params']]
    assert targeted==[{'op':'exposure','params':{'Exposure2012':.25,'target':'hyp_native_000'}}]
    fate=got['receipt']['hypothesis_provenance']['composite']['correction_fates'][0]
    assert len(fate['unconverted_native_operators'])==2 and fate['activation']['Exposure2012']==.25


def test_source_hash_callbacks_deadline_and_old_geometry_fates_fail_closed():
    ctx=context();raw=recipe(3);wrong={**binding(ctx),'source_sha256_float32':'0'*64}
    assert propose(ctx,raw,[],geometry_binding=wrong)['receipt']['status']=='refused_original_source_hash_mismatch'
    def ai(*args):raise AssertionError('dynamic callback must not execute')
    got=propose(ctx,raw,[],geometry_binding=binding(ctx),mask_inputs=SimpleNamespace(ai_fn=ai,rasters={}))
    assert got['receipt']['status']=='refused_dynamic_ai_callback'
    timed=propose(ctx,raw,[],geometry_binding=binding(ctx),deadline=time.monotonic()-1)
    assert not timed['programs'] and all(row['status']=='unattempted_preparation_wall' for row in timed['receipt']['corrections'])


class Evaluator:
    def __init__(self):
        self.context=context();self.renderer=self.context.renderer;self.identity=self.renderer.identity
        self.original_source_sha256=pixel_sha256(self.context.original);self.target=self.context.original;self.calls=[]
    def __call__(self,calls):
        self.calls.append(copy.deepcopy(calls));specs,body=definitions(calls)
        return {'de00_mean':1./max(1,len(specs)),'mse':0.}


def test_stage_scores_all_literals_once_and_recovery_consumes_no_new_calls(tmp_path):
    ev=Evaluator();raw=recipe(13);base=[{'op':'exposure','params':{'Exposure2012':.2}}]
    got=select(ev,raw,base,tmp_path,geometry_binding=binding(ev.context))
    assert len(ev.calls)==4 and got['phase_cost_units']==4 and got['remaining_joint_budget']==3596
    assert got['phase_wall_cap']==60. and got['known_proposer_public_invocations']==0
    assert got['best']['name']=='composite' and len(got['selected_mask_specs'])==13
    assert got['all_emitted_literals_attempted'] and got['literal_base']==base
    assert select(ev,raw,base,tmp_path,geometry_binding=binding(ev.context))==got and len(ev.calls)==4
    (tmp_path/'summary.json').unlink()
    recovered=select(ev,raw,base,tmp_path,geometry_binding=binding(ev.context))
    assert len(ev.calls)==4 and recovered['best']==got['best'] and recovered['phase_cost_units']==4
    ev.target=ev.target+.01
    with pytest.raises(ValueError,match='binding changed'):select(ev,raw,base,tmp_path,geometry_binding=binding(ev.context))


def test_stage_tight_budget_refusals_and_union_capacity_keep_best_literal(tmp_path):
    ev=Evaluator();raw=recipe(13)
    small=select(ev,raw,[],tmp_path/'small',geometry_binding=binding(ev.context),budget=3,wall_seconds=100)
    assert len(ev.calls)==2 and small['phase_cost_units']==2 and small['remaining_joint_budget']==1
    assert small['phase_wall_cap']==10 and any(r['status']=='unattempted_budget_or_wall' for r in small['rows'])
    retained={f'old_{i}':{'kind':'linear','zero':[0,0],'full':[1,0]} for i in range(4)}
    other=Evaluator();got=select(other,raw,[],tmp_path/'union',geometry_binding=binding(other.context),retained_masks=retained)
    assert got['best']['name']=='composite' and not got['selected_mask_specs']
    assert got['refinement']['status']=='literal_only_refinement_union_pending'
    class Refused(Evaluator):
        def __call__(self,calls):self.calls.append(calls);raise ValueError('generated public refusal')
    bad=Refused();refusal=select(bad,raw,[],tmp_path/'refused',geometry_binding=binding(bad.context))
    assert len(bad.calls)==4 and refusal['phase_cost_units']==4 and refusal['best'] is None
    assert all(row['status']=='refused' for row in refusal['rows'])


def test_interrupted_trial_or_preparation_is_charged_never_rerun(tmp_path):
    class Interrupted(Evaluator):
        def __call__(self,calls):
            if self.calls:raise KeyboardInterrupt('simulated crash after pre-invocation checkpoint')
            return super().__call__(calls)
    ev=Interrupted();raw=recipe(13)
    with pytest.raises(KeyboardInterrupt):select(ev,raw,[],tmp_path/'trial',geometry_binding=binding(ev.context))
    resumed=Evaluator();got=select(resumed,raw,[],tmp_path/'trial',geometry_binding=binding(resumed.context))
    assert not resumed.calls and got['phase_cost_units']==2 and got['remaining_joint_wall_seconds']<=1140
    assert got['best']['name']=='composite' and any(row['status']=='interrupted_public_trial' for row in got['rows'])
    def interrupted(*args,**kwargs):raise KeyboardInterrupt('source preparation crash')
    with pytest.raises(KeyboardInterrupt):select(resumed,raw,[],tmp_path/'prep',geometry_binding=binding(resumed.context),_propose=interrupted)
    got=select(resumed,raw,[],tmp_path/'prep',geometry_binding=binding(resumed.context),_propose=interrupted)
    assert not resumed.calls and got['phase_cost_units']==0 and not got['programs'] and not got['all_emitted_literals_attempted']
