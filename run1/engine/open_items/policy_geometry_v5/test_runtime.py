from pathlib import Path
import copy
import cv2
import numpy as np
import pytest
import torch
import jpath_fast,training_renderer
from action_units_v2 import digest
from policy_detail_v4.runtime import DetailPolicyRenderer
from .runtime import GeometryPolicyRenderer
from .operators import IDENTITY,GeometryInvalid,GeometryUnsupported,warp_rgb


@pytest.fixture(scope='module')
def renderers():
 cv2.setNumThreads(0);torch.set_num_threads(1)
 assert cv2.getNumThreads()==1, 'This OpenCV5/GCD build uses setNumThreads(0) for sequential mode'
 training_renderer._ACTIVE_BUNDLE_SHA=None
 cfg=Path('/path/to/2026-10-22/can/work/renderer_v3_cache/cfg_looks.json')
 models=Path('/path/to/jpath_20261019/fast/models_s3g')
 if not cfg.exists() or not models.exists():pytest.skip('numeric bundle unavailable')
 F=jpath_fast.Fast(cfg,models)
 return DetailPolicyRenderer(F,look_catalog={}),GeometryPolicyRenderer(F,look_catalog={})


def source():
 y,x=np.mgrid[:540,:724].astype(np.float32)
 return np.stack([.1+.7*x/724,.15+.6*y/540,.4+.06*np.sin(x*.7)*np.cos(y*.6)],-1).astype(np.float32)


def warp(quad=None):return {'op':'warp','params':{'quad':copy.deepcopy(IDENTITY if quad is None else quad)}}


def test_no_warp_and_identity_preserve_v4_pixels_and_native_source(renderers):
 old,new=renderers;x=source();calls=[{'op':'exposure','params':{'Exposure2012':.15}},{'op':'clarity','params':{'amount':.1}}]
 expected,_=old.prepare(x).render(calls);ctx=new.prepare(x)
 for program in (calls,[warp()]+calls):
  result,receipt=ctx.render(program);assert np.array_equal(result,expected)
  assert receipt['geometry']['identity_exact']
 native,receipt=ctx.render([warp()],export=True)
 assert np.array_equal(native,x) and receipt['original_source_sha256_float32']==receipt['transformed_source_sha256_float32']


def test_warp_is_actual_native_prefix_and_all_masks_use_edited_source(renderers):
 _,renderer=renderers;x=source();quad=[[.12,.12],[.88,.06],[.94,.88],[.18,.93]]
 ctx=renderer.prepare(x);mask={'op':'mask','params':{'name':'right','spec':{'kind':'polygon','points':[[.5,0],[1,0],[1,1],[.5,1]],'opacity':.5}}}
 calls=[warp(quad),mask,{'op':'exposure','params':{'Exposure2012':.5,'target':'right'}},{'op':'blur','params':{'radius':1.2,'target':'right'}}]
 canonical,receipt=ctx.render(calls);native,native_receipt=ctx.render(calls,export=True)
 transformed,_=warp_rgb(x,quad);assert np.array_equal(ctx.frame.source_rgb,transformed)
 baseline,_=ctx.render([warp(quad),mask],export=True);m=ctx._registry({'right':mask['params']['spec']}).native('right')
 assert np.array_equal(native[m==0],baseline[m==0])
 assert receipt['canonical_output_sha256']==native_receipt['canonical_output_sha256']
 assert all(layer['native_export']['fractional_opacity_bound'] for layer in native_receipt['layers'])
 assert np.array_equal(x,source()) and not ctx.original.flags.writeable
 assert [c['op'] for c in native_receipt['model_calls'] if c['op']!='mask'][0]=='warp'
 assert native_receipt['program_sha256']==digest(native_receipt['model_calls'])


def test_absolute_full_state_partial_update_and_native_replay(renderers):
 _,renderer=renderers;ctx=renderer.prepare(source());state=ctx.state()
 q1=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]];q2=[[.2,.1],[.8,.15],[.9,.85],[.1,.9]]
 state.step([warp(q1),{'op':'exposure','params':{'Exposure2012':.3}}])
 output,receipt=state.step([warp(q2),{'op':'clarity','params':{'amount':.2}}],export=True)
 full=renderer.normalize([warp(q2),{'op':'exposure','params':{'Exposure2012':.3}},{'op':'clarity','params':{'amount':.2}}])
 replay,replay_receipt=renderer.prepare(source()).render(full,export=True)
 assert np.array_equal(output,replay) and receipt['output_sha256']==replay_receipt['output_sha256']
 identity,_=state.step([warp(),{'op':'exposure','params':{'Exposure2012':0}},{'op':'clarity','params':{'amount':0}}],export=True)
 assert np.array_equal(identity,source())
 assert len(ctx._contexts)<=2
 previous=copy.deepcopy(state.calls);active=ctx.frame.source_sha256
 with pytest.raises(GeometryInvalid):state.step([warp([[0,0],[1,1],[1,0],[0,1]])])
 assert state.calls==previous and ctx.frame.source_sha256==active


def test_public_schema_and_canvas_refusals_are_explicit_and_atomic(renderers):
 _,renderer=renderers;ctx=renderer.prepare(source());state=ctx.state();state.step([warp()]);previous=copy.deepcopy(state.calls)
 for call in [{'op':'warp','params':{'quad':IDENTITY,'H':np.eye(3).tolist()}},
              {'op':'warp','params':{'quad':IDENTITY,'target':'m'}},
              {'op':'warp','params':{'quad':IDENTITY,'aspect':1}}]:
  with pytest.raises(GeometryInvalid):state.step([call])
  assert state.calls==previous
 with pytest.raises(GeometryUnsupported):ctx.render([warp()],export=True,output_shape=(300,300))
 with pytest.raises(GeometryInvalid):renderer.normalize([warp(),warp()])


def test_source_mutation_after_prepare_cannot_change_results(renderers):
 _,renderer=renderers;x=source();ctx=renderer.prepare(x);expected,_=ctx.render([warp()]);x[:]=0
 actual,_=ctx.render([warp()]);assert np.array_equal(actual,expected)


def test_every_emitted_public_tool_is_in_the_declared_registry(renderers):
 _,renderer=renderers
 calls=renderer.normalize([warp(),{'op':'exposure','params':{'Exposure2012':.1}},
                           {'op':'clarity','params':{'amount':.1}},
                           {'op':'blur','params':{'radius':1}}])
 declared=set(renderer.identity['legacy_op_order'])|set(renderer.identity['tool_versions'])
 assert renderer.legacy_order[0]==renderer.identity['legacy_op_order'][0]=='warp'
 assert renderer.identity['geometry_ops']==['warp']
 assert all(call['op'] in declared for call in calls if call['op']!='mask')


def polygon(points):
 angles=np.arange(points)*2*np.pi/points
 coords=np.round(np.stack([.5+.4*np.cos(angles),.5+.4*np.sin(angles)],-1),3).tolist()
 return {'op':'mask','params':{'name':'many','spec':{'kind':'polygon','points':coords}}}


def test_combined_mask_and_quad_point_cap_preserves_no_warp_capacity(renderers):
 old,renderer=renderers
 # Each payload remains below the independent32KiB cap.
 assert renderer.normalize([polygon(1024)])==old.normalize([polygon(1024)])
 assert renderer.normalize([polygon(1020),warp()])
 assert renderer.identity['geometry_contract']['quad_point_cost']==4
 assert renderer.identity['geometry_contract']['combined_mask_and_warp_point_limit']==1024
 with pytest.raises(GeometryInvalid,match='combined mask and warp point bound'):
  renderer.normalize([polygon(1021),warp()])


def test_cumulative_state_rechecks_combined_point_cap_and_records_cost(renderers):
 _,renderer=renderers;ctx=renderer.prepare(source());state=ctx.state()
 _,receipt=state.step([polygon(1024)])
 assert receipt['geometry_point_budget']=={'mask_points':1024,'warp_points':0,'total':1024,'limit':1024}
 previous=copy.deepcopy(state.calls);active=ctx.frame.source_sha256
 with pytest.raises(GeometryInvalid):state.step([warp()])
 assert state.calls==previous and ctx.frame.source_sha256==active
 _,receipt=state.step([polygon(1020),warp()])
 assert receipt['geometry_point_budget']=={'mask_points':1020,'warp_points':4,'total':1024,'limit':1024}
 assert receipt['geometry']['quad_point_cost']==receipt['geometry']['budgeted_quad_points']==4
 previous=copy.deepcopy(state.calls)
 with pytest.raises(GeometryInvalid):state.step([polygon(1021)])
 assert state.calls==previous
