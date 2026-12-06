from pathlib import Path
import copy
import numpy as np
import pytest
import jpath_fast,training_renderer
from policy_renderer_v3 import PolicyRenderer
from .runtime import DetailPolicyRenderer
from algorithmic_tools_20261022.resolution_v2.context import resize

@pytest.fixture(scope='module')
def renderers():
 training_renderer._ACTIVE_BUNDLE_SHA=None
 cfg=Path('/path/to/jpath_20261019/cfg_final.json');models=cfg.parent/'fast/models_s3g'
 if not cfg.exists() or not models.exists():pytest.skip('measured numeric bundle absent')
 F=jpath_fast.Fast(cfg,models)
 return PolicyRenderer(F,look_catalog={}),DetailPolicyRenderer(F,look_catalog={})

def source():
 yy,xx=np.mgrid[:720,:964].astype(np.float32)
 return np.stack([.2+.5*xx/964,.2+.5*yy/720,.4+.08*np.sin(xx*.7)*np.cos(yy*.6)],-1).astype(np.float32)

def test_v4_preserves_v3_program_pixels_when_no_new_detail_is_used(renderers):
 old,new=renderers;calls=[{'op':'exposure','params':{'Exposure2012':.2}},{'op':'dehaze','params':{'amount':.25,'color':.5}},{'op':'clarity','params':{'amount':.3}}]
 a,_=old.prepare(source()).render(calls);b,_=new.prepare(source()).render(calls)
 assert np.array_equal(a,b)

def test_all_detail_tools_are_visible_in_sft_and_rl_and_native_export(renderers):
 _,renderer=renderers;ctx=renderer.prepare(source());base,_=ctx.render([])
 definition={'op':'mask','params':{'name':'m','spec':{'kind':'polygon','points':[[.5,0],[1,0],[1,1],[.5,1]],'opacity':.5}}}
 for op,p in [('nr_luminance',{'LuminanceSmoothing':80}),('nr_colour',{'ColorNoiseReduction':80}),('sharpen',{'Sharpness':80}),('grain',{'GrainAmount':60,'GrainSeed':7}),('blur',{'radius':4,'shape':'disk'})]:
  calls=[definition,{'op':op,'params':{**p,'target':'m'}}]
  canonical,receipt=ctx.render(calls);rl,_=ctx.state().step(calls)
  assert np.array_equal(canonical,rl) and np.abs(canonical-base).max()>1e-6,op
  native,native_receipt=ctx.render(calls,export=True);predecessor,_=ctx.render([definition],export=True)
  mask=ctx._registry({'m':definition['params']['spec']}).native('m')
  assert np.array_equal(native[mask==0],predecessor[mask==0])
  assert native_receipt['canonical_output_sha256']==receipt['canonical_output_sha256']
  assert native_receipt['layers'][0]['native_export']['fractional_opacity_bound']
  assert 'unmasked_native_algorithm_sha256_float32' in native_receipt['layers'][0]['native_export']
  assert float(np.mean(np.abs(resize(native,canonical.shape[:2])-canonical))*255)<.03

def test_new_blur_and_grain_state_have_strict_schema_and_atomic_refusal(renderers):
 _,renderer=renderers;ctx=renderer.prepare(source());state=ctx.state();state.step([{'op':'blur','params':{'radius':2}}]);before=copy.deepcopy(state.calls)
 for bad in [[{'op':'blur','params':{'radius':-1}}],[{'op':'blur','params':{'radius':2,'shape':[]}}],[{'op':'blur','params':{'radius':2,'target':[]}}],[{'op':'grain','params':{'GrainAmount':0,'GrainSeed':.5}}]]:
  with pytest.raises(ValueError):state.step(bad)
  assert state.calls==before
