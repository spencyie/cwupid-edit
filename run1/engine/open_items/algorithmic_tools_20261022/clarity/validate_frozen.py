"""Burner-only API, mask, continuity, color and scale checks of frozen Clarity.

Engineering checks establish the stated API/fixture behavior, not SFT/RL or
photographic-quality admission. No Lightroom or learned fitting is used.
"""
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/path/to/lrxm/jpath/clarity_algorithmic_20261022')
sys.path.insert(0,str(ROOT))
import clarity
import run_trials as trials


def main():
    cv2.setNumThreads(1)
    out=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'frozen_validation');out.mkdir(exist_ok=False)
    fixtures=trials.fixtures();sources={r['pid']:r for r in trials.source_rows()}
    ids=['07db7c09_jpeg','00cfba13_jpeg','049ac5ac_jpeg','0abace9c_jpeg','017bcba4_jpeg','0301af4a_jpeg','08a735d3_jpeg','0355bc71_jpeg']
    images={**fixtures,**{pid:trials.read_photo(sources[pid]) for pid in ids}}
    checks=[];colors=[];scale=[];tiny=[];mask_results=[]
    for name,image in images.items():
        assert np.array_equal(clarity.apply(image,0),image)
        central=clarity.apply(image,75)
        assert np.array_equal(central,clarity.apply(image,75))
        assert np.isfinite(central).all() and central.min()>=0 and central.max()<=1
        mask=np.zeros(image.shape[:2],np.float32);mask[:,image.shape[1]//2:]=1
        masked=clarity.apply(image,75,mask=mask)
        assert np.array_equal(masked[mask==0],image[mask==0]) and np.array_equal(masked[mask==1],central[mask==1])
        feather=np.broadcast_to(np.linspace(0,1,image.shape[1],dtype=np.float32),image.shape[:2])
        soft=clarity.apply_masked(image,75,feather)
        assert np.all(soft>=np.minimum(image,central)-1e-7) and np.all(soft<=np.maximum(image,central)+1e-7)
        assert np.array_equal(clarity.apply_masked(image,75,np.zeros_like(mask)),image)
        assert np.array_equal(clarity.apply_masked(image,75,np.ones_like(mask)),central)
        mask_results.append({'source':name,'outside_bit_exact':True,'inside_bit_exact':True,'full_zero_exact':True,'full_one_exact':True,'feather_convex':True})
        strengths=[-100,-75,-50,-25,0,25,50,75,100]
        outputs={v:clarity.apply(image,v) for v in strengths}
        for v,y in outputs.items():
            row={'source':name,'strength':v,**trials.metrics(image,y,name)}
            checks.append(row)
            lab=trials.rr.rgb_to_lab(image);outlab=trials.rr.rgb_to_lab(y)
            chroma=np.hypot(lab[...,1],lab[...,2]);ochroma=np.hypot(outlab[...,1],outlab[...,2]);select=(chroma>5)&(ochroma>5)
            hue=np.abs(np.angle(np.exp(1j*(np.arctan2(outlab[...,2],outlab[...,1])-np.arctan2(lab[...,2],lab[...,1])))))*180/np.pi
            colors.append({'source':name,'strength':v,'hue_change_p95_degrees':float(np.percentile(hue[select],95)) if select.any() else 0.,'hue_change_max_degrees':float(hue[select].max()) if select.any() else 0.,'neutral_chroma_max':float(ochroma[chroma<.01].max()) if (chroma<.01).any() else None,'chroma_change_p95':float(np.percentile(np.abs(ochroma-chroma),95))})
        # Numerical continuity readouts use 0.001 slider steps. The 0.01-code
        # bar is a conservative engineering tolerance for this tiny step.
        for v in (-99.999,-50.,-.001,0.,49.999,99.999):
            a=clarity.apply(image,v);b=clarity.apply(image,min(100.,v+.001));change=float(np.abs(a-b).max()*255)
            assert change<.01
            tiny.append({'source':name,'kind':'strength','at':v,'step':.001,'maximum_change_codes':change})
        if name in ids or name in ('sine_32','step_0.1_0.9','sky','noise_0.00784313725490196'):
            for channel in range(3):
                offset=np.zeros(3,np.float32);offset[channel]=1e-6
                for sign in (-1,1):
                    source=np.clip(image+sign*offset,0,1);y=clarity.apply(source,75);change=float(np.abs(y-central).max()*255)
                    assert change<.01
                    tiny.append({'source':name,'kind':'input','channel':channel,'step':sign*1e-6,'maximum_change_codes':change})
            h,w=image.shape[:2]
            for method,interp in [('nearest',cv2.INTER_NEAREST),('cubic',cv2.INTER_CUBIC)]:
                large=np.clip(cv2.resize(image,(w*2,h*2),interpolation=interp),0,1);processed=clarity.apply(large,75)
                reduced=cv2.resize(processed,(w,h),interpolation=cv2.INTER_AREA);reduced_source=cv2.resize(large,(w,h),interpolation=cv2.INTER_AREA)
                effect_error=(reduced-reduced_source)-(central-image)
                scale.append({'source':name,'method':method,'absolute_mean_codes':float(np.abs(reduced-central).mean()*255),'absolute_max_codes':float(np.abs(reduced-central).max()*255),'effect_mean_codes':float(np.abs(effect_error).mean()*255),'effect_max_codes':float(np.abs(effect_error).max()*255)})
        print('VALIDATED',name,flush=True)
    # Functional monotonicity concerns known sine amplitude, not arbitrary
    # image edge energy or a claim about universal visual preference.
    monotonic=[]
    for fixture in ('sine_8','sine_16','sine_32','sine_64'):
        values=[(r['strength'],r['sine_amplitude_gain']) for r in checks if r['source']==fixture]
        assert all(b[1]>=a[1]-1e-6 for a,b in zip(values,values[1:]))
        assert all(v>0 for _,v in values)
        monotonic.append({'fixture':fixture,'strength_gains':values})
    rejected=0
    for bad in (float('nan'),float('inf'),-101,101):
        try:clarity.apply(fixtures['sky'],bad)
        except ValueError:rejected+=1
    assert rejected==4
    trials.write(out/'metrics.json',checks);trials.write(out/'color.json',colors);trials.write(out/'mask.json',mask_results);trials.write(out/'continuity.json',tiny);trials.write(out/'scale.json',scale)
    # Negative effects and practical strengths on four visually diverse cases.
    pids=['049ac5ac_jpeg','0abace9c_jpeg','07db7c09_jpeg','00cfba13_jpeg'];columns=[-75,-25,0,25,75]
    sheet=Image.new('RGB',(5*256,4*260),'white')
    for i,pid in enumerate(pids):
        image=images[pid]
        for j,v in enumerate(columns):
            rendered=clarity.apply(image,v);sheet.paste(trials.tile(rendered,f'{pid} selected {v:+g}',256,260),(j*256,i*260))
    sheet.save(out/'strength_sheet.jpg',quality=94)
    summary={'version':clarity.VERSION,'default':clarity.DEFAULT,'config':vars(clarity.VARIANTS[clarity.DEFAULT]),'clarity_sha256':trials.sha(ROOT/'clarity.py'),'validation_sha256':trials.sha(__file__),'sources':len(images),'fixtures':len(fixtures),'photos':ids,'zero_identity_and_determinism_passed':True,'mask_checks_passed':len(mask_results),'continuity_checks_passed':len(tiny),'max_strength_step_change_codes':max(r['maximum_change_codes'] for r in tiny if r['kind']=='strength'),'max_tiny_input_change_codes':max(r['maximum_change_codes'] for r in tiny if r['kind']=='input'),'invalid_strength_rejections':rejected,'sine_monotonicity':monotonic,'max_scale_effect_mean_codes':max(r['effect_mean_codes'] for r in scale),'max_scale_effect_max_codes':max(r['effect_max_codes'] for r in scale),'max_photo_hue_p95_degrees':max(r['hue_change_p95_degrees'] for r in colors if r['source'] in ids),'max_photo_hue_degrees':max(r['hue_change_max_degrees'] for r in colors if r['source'] in ids),'completed_at':time.time(),'interpretation':'API and finite functional checks passed; no independent photographic quality study, LR mapping, SFT or RL qualification.'}
    trials.write(out/'summary.json',summary);print('COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':main()
