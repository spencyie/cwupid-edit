from pathlib import Path
import copy
import cv2
import numpy as np
import pytest
import torch
import jpath_fast,training_renderer
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256,resize
from policy_detail_v4.runtime import DetailPolicyRenderer
from policy_geometry_v5 import GeometryPolicyRenderer
from policy_geometry_v5.operators import IDENTITY,warp_rgb
from policy_training_v3.adapter import runtime_factory,INPUT_SEMANTICS
from .runtime import NativePolicyRenderer,NativeDetailContext,VERSION,CONTRACT


@pytest.fixture(scope='module')
def renderers():
 cv2.setNumThreads(0);torch.set_num_threads(1)
 assert cv2.getNumThreads()==1
 training_renderer._ACTIVE_BUNDLE_SHA=None
 cfg=Path('/path/to/2026-10-22/can/work/renderer_v3_cache/cfg_looks.json')
 models=Path('/path/to/jpath_20261019/fast/models_s3g')
 if not cfg.exists() or not models.exists():pytest.skip('numeric bundle unavailable')
 F=jpath_fast.Fast(cfg,models)
 return DetailPolicyRenderer(F,look_catalog={}),GeometryPolicyRenderer(F,look_catalog={}),NativePolicyRenderer(F,look_catalog={})


def source(seed=1,shape=(612,816)):
 rng=np.random.default_rng(seed);y,x=np.mgrid[:shape[0],:shape[1]].astype(np.float32)
 channels=[.08+.75*x/shape[1],.12+.68*y/shape[0],.35+.15*np.sin(x*.37)*np.cos(y*.41)]
 rgb=np.stack(channels,-1)+rng.uniform(-.025,.025,(*shape,3)).astype(np.float32)
 return np.clip(rgb,0,1).astype(np.float32)


PROGRAMS=[[],[{'op':'exposure','params':{'Exposure2012':.45}}],
 [{'op':'contrast','params':{'Contrast2012':35}}],
 [{'op':'wb','params':{'IncrementalTemperature':18,'IncrementalTint':-12}},{'op':'vibsat','params':{'Saturation':15,'Vibrance':25}}],
 [{'op':'curves','params':{'curves':{'ToneCurvePV2012':[[0,0],[64,48],[160,185],[255,255]]}}}]]


@pytest.mark.parametrize('seed',[1,7])
@pytest.mark.parametrize('calls',PROGRAMS)
def test_canonical_exact_v4_v5_multiple_sources_programs(renderers,seed,calls):
 old,geometry,new=renderers;x=source(seed)
 expected,_=old.prepare(x).render(calls);prior,_=geometry.prepare(x).render(calls)
 actual,receipt=new.prepare(x).render(calls)
 assert np.array_equal(actual,expected) and np.array_equal(actual,prior)
 assert receipt['version']==VERSION and receipt['contract']==CONTRACT
 assert receipt['executor_identity_sha256']==digest(new.identity)
 assert new.identity!=old.identity and new.identity!=geometry.identity


def test_native_repeat_replay_and_explicit_base_hook(renderers):
 _,_,renderer=renderers;x=source();calls=PROGRAMS[1]+PROGRAMS[2]
 context=renderer.prepare(x);canonical,_=context.render(calls)
 first,receipt=context.render(calls,export=True);second,repeated=context.render(calls,export=True)
 replay,replayed=renderer.prepare(x).render(calls,export=True)
 assert np.array_equal(first,second) and np.array_equal(first,replay)
 assert all(r['canonical_output_sha256']==pixel_sha256(canonical) for r in [receipt,repeated,replayed])
 assert all(r['executor_identity_sha256']==digest(renderer.identity) for r in [receipt,repeated,replayed])
 assert receipt['export']['legacy_base']['native_base']['actual_native_global_sha256_float32']
 assert receipt['export']['legacy_base']['native_base']['target_pixels_used'] is False
 assert isinstance(context._active,NativeDetailContext)
 assert np.isfinite(first).all() and 0<=first.min()<=first.max()<=1
 exact,_=context.render(calls,export=True,output_shape=canonical.shape[:2]);assert np.array_equal(exact,canonical)


def test_no_effect_and_small_grid_fallback_are_exact_and_declared(renderers):
 old,_,renderer=renderers;x=source();actual,receipt=renderer.prepare(x).render([],export=True)
 assert np.array_equal(actual,x)
 assert receipt['export']['legacy_base']['native_base']['status']=='exact identity on both grids'
 for shape in [(153,204),None]:
  src=x if shape else source(shape=(150,200))
  expected,_=old.prepare(src).render(PROGRAMS[1],export=True,output_shape=shape)
  actual,receipt=renderer.prepare(src).render(PROGRAMS[1],export=True,output_shape=shape)
  assert np.array_equal(actual,expected)
  assert 'fallback' in receipt['export']['legacy_base']['native_base']['status']


def test_mask_zero_and_fractional_opacity_after_dense_global_base(renderers):
 _,_,renderer=renderers;x=source();context=renderer.prepare(x)
 mask={'op':'mask','params':{'name':'right','spec':{'kind':'polygon','points':[[.5,0],[1,0],[1,1],[.5,1]],'opacity':.4}}}
 global_calls=PROGRAMS[1]+PROGRAMS[2]
 baseline,_=context.render([mask]+global_calls,export=True)
 for local in [{'op':'exposure','params':{'Exposure2012':.7,'target':'right'}},
               {'op':'dehaze','params':{'amount':.15,'color':.5,'target':'right'}},
               {'op':'blur','params':{'radius':1.5,'target':'right'}}]:
  actual,receipt=context.render([mask]+global_calls+[local],export=True)
  m=context._registry({'right':mask['params']['spec']}).native('right')
  assert np.array_equal(actual[m==0],baseline[m==0])
  lower=baseline*(1-m[...,None]);upper=lower+m[...,None]
  assert (actual-lower).min()>=-2e-7 and (actual-upper).max()<=2e-7
  assert all(r['native_export']['mask_zero_exact'] and r['native_export']['fractional_opacity_bound'] for r in receipt['layers'])


def test_warp_uses_transformed_dense_source_but_adapter_input_is_original(renderers):
 _,geometry,renderer=renderers;x=source();quad=[[.12,.1],[.9,.08],[.94,.91],[.07,.88]]
 calls=[{'op':'warp','params':{'quad':quad}}]+PROGRAMS[1]
 context=renderer.prepare(x,source_id='fixed-source');original_input=context.frame.canonical_rgb.copy()
 assert np.array_equal(original_input,resize(x,original_input.shape[:2]))
 canonical,receipt=context.render(calls);expected,_=geometry.prepare(x).render(calls)
 assert np.array_equal(canonical,expected)
 transformed,_=warp_rgb(x,quad);assert np.array_equal(context.frame.source_rgb,transformed)
 native,receipt=context.render(calls,export=True)
 assert receipt['original_source_sha256_float32']==pixel_sha256(x)
 assert receipt['transformed_source_sha256_float32']==pixel_sha256(transformed)
 assert receipt['export']['legacy_base']['native_base']['source_sha256_float32']==pixel_sha256(transformed)
 assert 'original decoded source' in INPUT_SEMANTICS and not np.array_equal(context.frame.canonical_rgb,original_input)
 # The shared adapter explicitly registered optional v6 in69b067b8. Runtime
 # recognition is separate from source/corpus/prompt/outcome admission gates.
 assert runtime_factory(renderer) is NativePolicyRenderer
 x[:]=0;repeat,_=context.render(calls,export=True);assert np.array_equal(native,repeat)


def test_absolute_partial_state_native_replay(renderers):
 _,_,renderer=renderers;x=source();ctx=renderer.prepare(x);state=ctx.state()
 state.step(PROGRAMS[1]);actual,receipt=state.step(PROGRAMS[2],export=True)
 replay,replayed=renderer.prepare(x).render(state.calls,export=True)
 assert np.array_equal(actual,replay) and receipt['program_sha256']==replayed['program_sha256']
 previous=copy.deepcopy(state.calls)
 with pytest.raises(ValueError):state.step([{'op':'contrast','params':{'Contrast2012':101}}])
 assert state.calls==previous


def test_residual_mode_uses_explicit_inherited_fallback(renderers):
 old,_,renderer=renderers
 baseline=DetailPolicyRenderer(old.F,look_catalog={},reconstruction='residual')
 candidate=NativePolicyRenderer(renderer.F,look_catalog={},reconstruction='residual')
 x=source();expected,_=baseline.prepare(x).render(PROGRAMS[1],export=True)
 actual,receipt=candidate.prepare(x).render(PROGRAMS[1],export=True)
 assert np.array_equal(actual,expected)
 assert 'fallback' in receipt['export']['legacy_base']['native_base']['status']


def test_all_later_tool_families_keep_canonical_pixels_exact(renderers):
 old,geometry,renderer=renderers;x=source(shape=(600,800))
 mask={'op':'mask','params':{'name':'right','spec':{'kind':'linear','zero':[.3,0],'full':[.7,0]}}}
 calls=[mask]+PROGRAMS[1]+[{'op':'contrast','params':{'Contrast2012':20,'target':'right'}},
  {'op':'dehaze','params':{'amount':.1,'color':.4}},
  {'op':'clarity','params':{'amount':-.15,'target':'right'}},
  {'op':'blur','params':{'radius':.6,'target':'right'}},
  {'op':'nr_luminance','params':{'LuminanceSmoothing':15}},
  {'op':'nr_colour','params':{'ColorNoiseReduction':10}},
  {'op':'sharpen','params':{'Sharpness':20,'SharpenRadius':1}},
  {'op':'grain','params':{'GrainAmount':10,'GrainSize':20,'GrainFrequency':30,'GrainSeed':123}}]
 expected,_=old.prepare(x).render(calls);v5,_=geometry.prepare(x).render(calls)
 context=renderer.prepare(x);actual,_=context.render(calls);native,receipt=context.render(calls,export=True)
 assert np.array_equal(actual,expected) and np.array_equal(actual,v5)
 assert receipt['canonical_output_sha256']==pixel_sha256(expected)
 repeat,_=context.render(calls,export=True);assert np.array_equal(native,repeat)
