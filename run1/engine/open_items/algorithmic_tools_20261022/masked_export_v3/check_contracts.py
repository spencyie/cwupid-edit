"""Predeclared mathematical contracts; burner single CPU, no source corpus."""
import copy,json
import cv2
import numpy as np
from ..resolution_v2.context import CanonicalWorkframe,pixel_sha256
from .layers import LayeredExport,MaskBinding,errors
from .native_local import split_native_local


def main():
    cv2.setNumThreads(1);checks=[];evidence={}
    yy,xx=np.indices((768,1024),dtype=np.float32)
    source=np.repeat((.4+.1*xx/1024+.02*np.sin(xx*2*np.pi/64))[...,None],3,axis=2)
    frame=CanonicalWorkframe.from_source(source,source_id='math-v3')
    canonical=frame.canonical_rgb;base=np.clip(canonical+.04,0,1)
    left=np.zeros(source.shape[:2],np.float32);left[:,:600]=.25
    right=np.zeros_like(left);right[:,400:]=.6
    masks=[MaskBinding.from_native(frame,left,'left'),MaskBinding.from_native(frame,right,'right')]
    def run():
        state=LayeredExport(frame,base)
        for i,(binding,change) in enumerate(zip(masks,[.08,-.06])):
            previous=state.native.copy();before=state.canonical
            output,receipt=state.apply_layer(np.clip(before+change,0,1),layer_id=str(i),before_sha256=pixel_sha256(before),mask_binding=binding)
            w=binding.native
            assert np.array_equal(output[w==0],previous[w==0])
            assert np.min(output-previous*(1-w[...,None]))>=-2e-7
            assert np.max(output-(previous*(1-w[...,None])+w[...,None]))<=2e-7
            assert receipt['error_decomposition_max_codes']<.001
            assert np.isfinite(output).all()
        return state
    first,second=run(),run()
    assert np.array_equal(first.native,second.native) and np.array_equal(first.canonical,second.canonical)
    checks.append('ordered overlapping fractional layers: exact prior-layer zero protection, opacity bounds, finite and deterministic full replay')
    evidence['fractional_layers']=first.receipt()
    state=LayeredExport(frame,base);before=state.canonical;pre=state.native.copy()
    _,receipt=state.apply_layer(before+.08,layer_id='quarter',before_sha256=pixel_sha256(before),mask_binding=masks[0])
    desired=.25*.08
    assert abs(float((state.canonical-before)[:,100:200].mean())-desired)<1e-6
    assert receipt['layer_contribution_error']['max_codes']<.01
    checks.append('fractional .25 opacity applied once; .08 unmasked change produces .02 canonical/native contribution')
    for binding in [None,MaskBinding.from_native(frame,np.zeros_like(left),'zero')]:
        state=LayeredExport(frame,base,base_reconstruction='residual');pre=state.native.copy();before=state.canonical
        after=before if binding is None else np.clip(before+.15,0,1)
        output,receipt=state.apply_layer(after,layer_id='zero',before_sha256=pixel_sha256(before),mask_binding=binding)
        assert np.array_equal(output,pre) and np.array_equal(state.canonical,before)
    checks.append('zero operator and zero mask preserve predecessor exactly without repairing inherited error')
    state=LayeredExport(frame,base)
    before_native=state.native.copy();before_canonical=state.canonical.copy()
    for kwargs in [{'before_sha256':'0'*64},{'before_sha256':pixel_sha256(state.canonical),'unmasked_canonical_after':np.full_like(state.canonical,np.nan)},{'before_sha256':pixel_sha256(state.canonical),'tool_receipt':{'bad':float('nan')}}]:
        arguments={'unmasked_canonical_after':state.canonical+.01,'layer_id':'bad',**kwargs}
        try:state.apply_layer(**arguments)
        except ValueError:pass
        else:raise AssertionError('invalid/stale layer accepted')
        assert np.array_equal(state.native,before_native) and np.array_equal(state.canonical,before_canonical) and not state.layers
    checks.append('stale preimage, nonfinite image and invalid receipt fail atomically')
    state.apply_layer(state.canonical+.01,layer_id='once',before_sha256=pixel_sha256(state.canonical))
    try:state.apply_layer(state.canonical+.01,layer_id='once',before_sha256=pixel_sha256(state.canonical))
    except ValueError:pass
    else:raise AssertionError('duplicate layer silently compounded')
    checks.append('duplicate absolute layer id refused')
    external=state.receipt();external['layers'].clear()
    assert len(state.layers)==1
    checks.append('returned receipt mutation cannot erase internal ordered replay history')
    different=CanonicalWorkframe.from_source(source*.8)
    try:masks[0].validate(different)
    except ValueError:pass
    else:raise AssertionError('wrong source accepted')
    try:MaskBinding.from_pair(frame,np.zeros_like(canonical[...,0]),left)
    except ValueError:pass
    else:raise AssertionError('inconsistent mask pair accepted')
    checks.append('source/context and explicit canonical/native pair identities validated')
    for epsilon in [-1e-6,1e-6]:
        state=LayeredExport(frame,base);pre=state.native.copy();before=state.canonical
        result,_=state.apply_layer(before+epsilon,layer_id='near_zero',before_sha256=pixel_sha256(before),mask_binding=masks[0])
        assert errors(result-pre)['max_codes']<.01
    checks.append('signed near-zero layer contribution is continuous on the known finite fixture')
    noninteger=CanonicalWorkframe.from_source(np.full((908,964,3),.5,np.float32))
    all_one=MaskBinding.from_native(noninteger,np.ones((908,964),np.float32),'all_one')
    raw=cv2.resize(np.ones((908,964),np.float32),(512,482),interpolation=cv2.INTER_AREA)
    assert np.array_equal(all_one.canonical,np.clip(raw,0,1))
    assert all_one.canonical.min()>=0 and all_one.canonical.max()<=1
    evidence['all_one_noninteger']={'raw_min':float(raw.min()),'raw_max':float(raw.max()),'raw_pixels_above_one':int(np.count_nonzero(raw>1)),'clipped_mask_max':float(all_one.canonical.max())}
    checks.append('908x964 all-one area mask rounding is clipped before binding/blending')
    for shape in [(2,4096),(4096,2)]:
        thin=np.full((*shape,3),.5,np.float32);ctx=CanonicalWorkframe.from_source(thin)
        binding=MaskBinding.from_native(ctx,np.full(shape,.5,np.float32),'thin')
        assert binding.canonical.shape==ctx.canonical_rgb.shape[:2] and min(binding.canonical.shape)==1
        state=LayeredExport(ctx,ctx.canonical_rgb)
        result,_=state.apply_layer(state.canonical+.02,layer_id='thin',before_sha256=pixel_sha256(state.canonical),mask_binding=binding)
        assert result.shape==thin.shape and np.isfinite(result).all()
    checks.append('thin aspect masks retain one-pixel short side without stretching')
    # Deliberate unattainable coarse-mask target: every canonical cell contains
    # dark selected native pixels and bright protected pixels. Darkening the
    # canonical cell cannot alter protected bright detail to fake consistency.
    value=np.where((xx.astype(int)%2)==0,.1,.9).astype(np.float32)
    hard=np.repeat(value[...,None],3,axis=2);ctx=CanonicalWorkframe.from_source(hard)
    binding=MaskBinding.from_native(ctx,((xx.astype(int)%2)==0).astype(np.float32),'dark-only')
    state=LayeredExport(ctx,ctx.canonical_rgb);pre=state.native.copy()
    output,receipt=state.apply_layer(np.zeros_like(state.canonical),layer_id='infeasible',before_sha256=pixel_sha256(state.canonical),mask_binding=binding)
    assert np.array_equal(output[binding.native==0],pre[binding.native==0])
    assert not receipt['projection']['converged'] and receipt['projection']['infeasible_target_bound']['max_codes']>40
    evidence['infeasible_mask']=receipt
    checks.append('infeasible coarse target reports real bound/residual while preserving protected native detail')
    corr={'group':'MaskGroupBasedCorrections','index':0,'name':'test','active':True,'amount':.7,'sliders':{'LocalDehaze':.4,'LocalExposure2012':.2},'all':{'LocalDehaze':.4,'LocalExposure2012':.2},'curves':{},'masks':[],'range':None,'point_colors':False}
    recipe={'settings':{},'elements':{'MaskGroupBasedCorrections':1},'local':{'corrections':[corr],'tables':{'resource':'retained'}}};original=copy.deepcopy(recipe)
    migration=split_native_local(recipe,native_xmps={'before':b'<native/>','after':b'<native/>'})
    assert recipe==original and migration['legacy_recipe']['local']['corrections'][0]['sliders']=={'LocalExposure2012':.2}
    assert migration['legacy_recipe']['local']['tables']==original['local']['tables'] and migration['targets'][0]['tools'][0]['normalized_action'] is None
    assert 'LocalDehaze' not in migration['legacy_recipe']['local']['corrections'][0]['all']
    try:split_native_local(recipe,native_xmps={'before':b'<native/>','after':b'<native><RetouchAreas>present</RetouchAreas></native>'})
    except ValueError:pass
    else:raise AssertionError('excluded source accepted')
    checks.append('native local migration keeps other controls/resources, preserves source, emits no guessed units, refuses excluded native role')
    print(json.dumps({'passed':len(checks),'checks':checks,'evidence':evidence},indent=2))


if __name__=='__main__':main()
