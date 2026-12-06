"""Bounded projected-residual export trials, native originals and fixed edits."""
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path('/path/to/lrxm/jpath/resolution_v2_20261022')
sys.path.insert(0,str(ROOT))
import run_resolution_trials as trial
from algorithmic_tools_20261022.resolution_v2 import context,clarity_v2,projection


def detail_retention(before,after):
    hp=lambda value:value-cv2.GaussianBlur(value,(0,0),1.,borderType=cv2.BORDER_REFLECT_101)
    a,b=hp(before),hp(after)
    valid=((before>.01)&(before<.99)&(after>.01)&(after<.99)).all(-1)
    return {'highpass_rms_ratio':float(np.sqrt(np.mean(b*b))/max(np.sqrt(np.mean(a*a)),1e-12)),'unclipped_highpass_rms_ratio':float(np.sqrt(np.mean(b[valid]**2))/max(np.sqrt(np.mean(a[valid]**2)),1e-12)) if valid.any() else None,'unclipped_coverage':float(valid.mean())}


def main():
    cv2.setNumThreads(1);out=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'projection_trial_v2');out.mkdir(exist_ok=False)
    modes=sys.argv[2].split(',') if len(sys.argv)>2 else ['residual','projected_residual']
    projected_mode=next(mode for mode in modes if mode!='residual')
    rows=trial.sources();trial.write(out/'scope.json',rows)
    trial.write(out/'identity.json',{'code':{str(p.relative_to(ROOT)):trial.sha(p) for p in (ROOT/'algorithmic_tools_20261022').rglob('*.py')},'runner_sha256':trial.sha(__file__),'iteration_cap':projection.MAX_ITERATIONS,'tolerance_rgb':projection.TOLERANCE_RGB,'edits':['frozen Clarity75','fixed colored contrast: clip((canonical - [0.8,0.9,1.0]*0.4)/0.6,0,1), a deterministic mathematical stress edit, not a fitted dehazer'],'sizes':[1024,'native'],'masks':['none','right-half target-grid binary'],'canonical_action':'one original-native-source canonical512 frame; no independently resized reanalysis'})
    metrics=[];pictures={};native_crops={}
    for row in rows:
        source=trial.rr.read_before(Path(row['before_path']).read_bytes());frame=context.CanonicalWorkframe.from_source(source,source_id=row['pid']);can=frame.canonical_rgb
        edits={'clarity75':clarity_v2.process(can,75),'colored_contrast':np.clip((can-np.array([.8,.9,1.],np.float32)*.4)/.6,0,1)}
        for name,edited in edits.items():
            for size in [1024,'native']:
                shape=source.shape[:2] if size=='native' else context.fit_shape(source.shape[:2],size);base=frame.view(shape)
                for mask_name in ['none','right_half']:
                    mask=None
                    target=edited
                    if mask_name!='none':
                        mask=np.zeros(shape,np.float32);mask[:,shape[1]//2:]=1.
                        coverage=cv2.resize(mask,(can.shape[1],can.shape[0]),interpolation=cv2.INTER_AREA)
                        target=can+coverage[...,None]*(edited-can)
                    for mode in modes:
                        start=time.perf_counter();output,receipt=frame.export(edited,shape,reconstruction=mode,mask=mask,return_receipt=True);seconds=time.perf_counter()-start
                        returned=cv2.resize(output,(can.shape[1],can.shape[0]),interpolation=cv2.INTER_AREA)
                        quantized=trial.rr.to_u8(output).astype(np.float32)/255
                        qreturn=cv2.resize(quantized,(can.shape[1],can.shape[0]),interpolation=cv2.INTER_AREA)
                        if mask is not None:assert np.array_equal(output[mask==0],base[mask==0])
                        assert np.array_equal(frame.export(can,shape,reconstruction=mode,mask=mask),base)
                        metric={'pid':row['pid'],'edit':name,'size':size,'mask':mask_name,'mode':mode,'seconds':seconds,'canonical_float_error':trial.errors(returned-target),'canonical_u8_export_error':trial.errors(qreturn-target),'new_clipped_fraction':float((((output<=0)|(output>=1))&((base>0)&(base<1))).any(-1).mean()),'finite':bool(np.isfinite(output).all()),'zero_exact':True,'mask_zero_exact':True,'native_detail':detail_retention(base,output),'projection':receipt.get('projection'),'export_receipt':receipt}
                        metrics.append(metric)
                        if size=='native' and mask_name=='none' and row['pid'] in ['07db7c09_jpeg','0301af4a_jpeg','049ac5ac_jpeg','08a735d3_jpeg']:
                            key=(row['pid'],name);pictures.setdefault(key,{'target':edited})[mode]=returned
                            h,w=shape;side=min(256,h,w);ys=(h-side)//2;xs=(w-side)//2
                            native_crops.setdefault(key,{'before':base[ys:ys+side,xs:xs+side].copy()})[mode]=output[ys:ys+side,xs:xs+side].copy()
                        print('EXPORT',row['pid'],name,size,mask_name,mode,round(seconds,3),metric['canonical_float_error'],flush=True)
        # Finite zero/one/soft/zero-mask checks use the actual native source.
        mask=np.full(source.shape[:2],.5,np.float32)
        for weight in [np.zeros_like(mask),mask,np.ones_like(mask)]:
            output=frame.export(edits['clarity75'],reconstruction='projected_residual',mask=weight)
            assert np.isfinite(output).all() and output.min()>=0 and output.max()<=1
            if not weight.any():assert np.array_equal(output,source)
        print('PHOTO_COMPLETE',row['pid'],flush=True)
    trial.write(out/'metrics.json',metrics)
    chosen=[('07db7c09_jpeg','clarity75'),('049ac5ac_jpeg','clarity75'),('0301af4a_jpeg','colored_contrast'),('08a735d3_jpeg','colored_contrast')]
    sheet=Image.new('RGB',(5*320,4*250),'white');crop_sheet=Image.new('RGB',(4*280,4*280),'white')
    for i,key in enumerate(chosen):
        p=pictures[key];columns=[(p['target'],'canonical target'),(p['residual'],'residual ->512'),(p[projected_mode],'projected ->512'),(np.clip(.5+8*(p['residual']-p['target']),0,1),'residual error x8'),(np.clip(.5+8*(p[projected_mode]-p['target']),0,1),'projected error x8')]
        for j,(image,label) in enumerate(columns):sheet.paste(trial.tile(image,key[0]+' '+label),(j*320,i*250))
        p=native_crops[key];columns=[(p['before'],'native original'),(p['residual'],'native residual'),(p[projected_mode],'native projected'),(np.clip(.5+8*(p[projected_mode]-p['residual']),0,1),'difference x8')]
        for j,(image,label) in enumerate(columns):crop_sheet.paste(trial.tile(image,key[0]+' '+label,280,280),(j*280,i*280))
    sheet.save(out/'projection_sheet.jpg',quality=94);crop_sheet.save(out/'native_crop_sheet.jpg',quality=94)
    summary={}
    for edit in ['clarity75','colored_contrast']:
        summary[edit]={}
        for mask in ['none','right_half']:
            summary[edit][mask]={}
            for mode in modes:
                sub=[r for r in metrics if r['edit']==edit and r['mask']==mask and r['mode']==mode and r['size']=='native']
                summary[edit][mask][mode]={'n':len(sub),'mean_error_codes':float(np.mean([r['canonical_float_error']['mean_codes'] for r in sub])),'worst_photo_mean_error_codes':max(r['canonical_float_error']['mean_codes'] for r in sub),'max_error_codes':max(r['canonical_float_error']['max_codes'] for r in sub),'mean_u8_error_codes':float(np.mean([r['canonical_u8_export_error']['mean_codes'] for r in sub])),'max_u8_error_codes':max(r['canonical_u8_export_error']['max_codes'] for r in sub),'median_seconds':float(np.median([r['seconds'] for r in sub])),'converged':sum(bool((r.get('projection')or{}).get('converged')) for r in sub),'iteration_counts':[(r.get('projection')or{}).get('iterations') for r in sub],'unclipped_detail_rms_ratios':[r['native_detail']['unclipped_highpass_rms_ratio'] for r in sub]}
    report={'source_count':len(rows),'exports':len(metrics),'iteration_cap':projection.MAX_ITERATIONS,'tolerance_rgb':projection.TOLERANCE_RGB,'summary':summary,'all_zero_mask_and_finite_checks_passed':True,'interpretation':'Deterministic bounded reconstruction; a finite cap or mask constraints may leave residual error; u8 quantization has separate error; no exact commutation or generated content claim.'}
    trial.write(out/'summary.json',report);print('COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':main()
