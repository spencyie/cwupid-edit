"""Reusable mathematical contracts for canonical context and Clarity v2.

Run as: python -m algorithmic_tools_20261022.resolution_v2.check_contracts
No photo corpus, native renderer, API, learned fitting or runtime network needed.
"""
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
from .context import CanonicalWorkframe,fit_shape,reflected_analysis,remove_padding,RECONSTRUCTIONS
from . import clarity_v2
from .aligned_projection import project as aligned_project,AreaAdjointLift


def main():
    cv2.setNumThreads(1);checks=[]
    yy,xx=np.indices((768,1024),dtype=np.float32)
    signal=.35+.15*xx/1024+.025*np.sin(2*np.pi*xx/64)
    image=np.repeat(signal[...,None],3,axis=-1);original=image.copy()
    frame=CanonicalWorkframe.from_source(image,source_id='deterministic-contract')
    assert frame.canonical_rgb.shape==(384,512,3)
    image[0,0]=0
    assert np.array_equal(frame.source_rgb,original)
    checks.append('context owns immutable source snapshot')
    assert not frame.source_rgb.flags.writeable and not frame.canonical_rgb.flags.writeable
    checks.append('source and canonical arrays readonly')
    canonical=frame.canonical_rgb;edited=clarity_v2.process(canonical,75)
    for mode in RECONSTRUCTIONS:
        assert np.array_equal(frame.export(canonical,reconstruction=mode),original)
        assert np.array_equal(frame.export(edited,canonical.shape[:2],reconstruction=mode),edited)
        zero=np.zeros(original.shape[:2],np.float32)
        assert np.array_equal(frame.export(edited,reconstruction=mode,mask=zero),original)
        mask=zero.copy();mask[:,512:]=1
        output,receipt=frame.export(edited,reconstruction=mode,mask=mask,return_receipt=True)
        assert np.array_equal(output[mask==0],original[mask==0])
        assert np.isfinite(output).all() and output.min()>=0 and output.max()<=1
        assert receipt['source_sha256_float32']==frame.source_sha256 and receipt['output_shape']==[768,1024]
        checks.append(f'{mode}: zero identity, canonical exact, protected target mask, finite bounds and receipt')
    residual=frame.export(edited,reconstruction='residual')
    projected,receipt=frame.export(edited,reconstruction='projected_residual',return_receipt=True)
    down=lambda x:cv2.resize(x,(512,384),interpolation=cv2.INTER_AREA)
    assert np.abs(down(projected)-edited).mean()<=np.abs(down(residual)-edited).mean()+1e-7
    assert receipt['projection']['iterations']<=receipt['projection']['iteration_cap']
    checks.append('bounded projection improves the known smooth fixture')
    random=np.random.default_rng(20261022).uniform(0,1,(32,36,3)).astype(np.float32)
    small=cv2.resize(random,(9,8),interpolation=cv2.INTER_AREA)
    target=np.clip((small-.3)/.5,0,1)
    initial=np.clip(random+cv2.resize(target-small,(36,32),interpolation=cv2.INTER_LINEAR),0,1)
    result,receipt=aligned_project(random,initial,small,target)
    assert receipt['converged'] and receipt['iterations']==1
    assert receipt['unresolved_max_codes']<.00255
    checks.append('integer4x area-adjoint headroom has one-step cell means within float tolerance')
    assert np.array_equal(AreaAdjointLift((8,9),(33,37))(np.ones((8,9,3),np.float32)),np.ones((33,37,3),np.float32))
    checks.append('noninteger area-adjoint lift preserves constants')
    # A known midscale sine must gain structure under positive strength and
    # soften under negative strength; edge energy alone is not a photo verdict.
    yy,xx=np.indices((384,512),dtype=np.float32)
    sine=np.repeat((.5+.025*np.sin(2*np.pi*xx/32))[...,None],3,axis=2)
    signal=sine[...,0]-.5
    amplitude=lambda value:float(np.sum((value[...,0]-.5)*signal)/np.sum(signal*signal))
    positive=amplitude(clarity_v2.process(sine,75));negative=amplitude(clarity_v2.process(sine,-75))
    assert positive>1.25 and 0<negative<1
    flat=np.full((384,512,3),.5,np.float32)
    assert np.max(np.abs(clarity_v2.process(flat,100)-flat))*255<.01
    checks.append('known32px sine enhances/softens with signed strength; flat field unchanged')
    for value in (-1e-6,1e-6):
        assert float(np.max(np.abs(clarity_v2.process(canonical,value)-canonical)))*255<.01
    checks.append('signed zero continuity on canonical frame')
    for dtype in (np.float32,np.float64):
        source=original.astype(dtype)
        assert np.array_equal(clarity_v2.apply(source,0),source)
    checks.append('public zero strength exact for float32 and float64')
    for shape in ((2,4096),(4096,2),(5,2048),(2048,5)):
        thin=np.full((*shape,3),.5,np.float32);ctx=CanonicalWorkframe.from_source(thin)
        assert ctx.canonical_rgb.shape[:2]==fit_shape(shape)
        padded,pad=reflected_analysis(ctx.canonical_rgb)
        assert np.array_equal(remove_padding(padded,pad),ctx.canonical_rgb)
        assert min(ctx.canonical_rgb.shape[:2])<32
        result=clarity_v2.process(ctx.canonical_rgb,75)
        assert result.shape==ctx.canonical_rgb.shape and np.isfinite(result).all()
    checks.append('thin frames pad analysis context without stretching image pixels')
    invalid=[('bad output aspect',lambda:frame.view((512,512))),('wrong context source',lambda:frame.assert_view(np.zeros_like(original))),('wrong canonical shape',lambda:frame.export(np.zeros((256,256,3),np.float32))),('bad reconstruction',lambda:frame.export(edited,reconstruction='unknown')),('bad mask shape',lambda:frame.export(edited,mask=np.zeros((1,1),np.float32))),('strength nan',lambda:clarity_v2.process(canonical,np.nan)),('strength above bound',lambda:clarity_v2.process(canonical,101)),('negative rgb',lambda:CanonicalWorkframe.from_source(np.full((3,3,3),-.01,np.float32))),('rgb nan',lambda:clarity_v2.process(np.full((3,3,3),np.nan,np.float32),1)),('noninteger long edge',lambda:CanonicalWorkframe.from_source(original,long_edge=511.5))]
    colored=canonical.copy();colored[...,0]+=.1
    invalid.append(('non-scalar color edit with gain reconstruction',lambda:frame.export(colored,reconstruction='luminance_gain')))
    for name,fn in invalid:
        try:fn()
        except ValueError:checks.append(name+' rejected')
        else:raise AssertionError(name)
    package=Path(__file__).parent
    report={'passed':len(checks),'checks':checks,'sine32_amplitude_gain_at75':positive,'sine32_amplitude_gain_at_minus75':negative,'integer4x_projection_max_codes':receipt['unresolved_max_codes'],'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in package.glob('*.py')},'core_v1_sha256':clarity_v2.CORE_V1_SHA256}
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
