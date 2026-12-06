"""Frozen root colored-v2 core export checks; no fitting or core mutation.

Run on the isolated burner after run_projection_trials; this runner reuses the
exact native-sidecar scope verification before any source decoding.
"""
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT=Path('/path/to/lrxm/jpath/resolution_v2_20261022')
sys.path.insert(0,str(ROOT))
import run_resolution_trials as trial
from algorithmic_tools_20261022.resolution_v2 import context,clarity_v2
from algorithmic_tools_20261022.colored_v2 import dehaze_v2


def main():
    cv2.setNumThreads(1);out=ROOT/'actual_core_exports_v2';out.mkdir(exist_ok=False)
    modes=['residual','projected_residual','projected_headroom_aligned']
    rows=trial.sources();trial.write(out/'scope.json',rows)
    trial.write(out/'identity.json',{'code':{str(p.relative_to(ROOT)):trial.sha(p) for p in (ROOT/'algorithmic_tools_20261022').rglob('*.py')},'runner_sha256':trial.sha(__file__),'dehaze_version':dehaze_v2.VERSION,'dehaze_config':dehaze_v2.CONFIG,'strength':75,'color':1,'modes':modes,'analysis':'one canonical512 RGB/context from native originals; no reanalysis of exports','mask_target':'canonical before + AREA(target mask)*(canonical edited-before)'})
    metrics=[];crops={};pictures={}
    for row in rows:
        source=trial.rr.read_before(Path(row['before_path']).read_bytes());frame=context.CanonicalWorkframe.from_source(source,source_id=row['pid']);can=frame.canonical_rgb
        started=time.perf_counter();dehazed=dehaze_v2.process(can,75,color=1);core_seconds=time.perf_counter()-started
        edits={'dehaze75':dehazed,'dehaze75_clarity75':clarity_v2.process(dehazed,75)}
        for name,edited in edits.items():
            for mask_name in ['none','right_half']:
                mask=None;target=edited
                if mask_name!='none':
                    mask=np.zeros(source.shape[:2],np.float32);mask[:,source.shape[1]//2:]=1
                    coverage=cv2.resize(mask,(can.shape[1],can.shape[0]),interpolation=cv2.INTER_AREA)
                    target=can+coverage[...,None]*(edited-can)
                for mode in modes:
                    started=time.perf_counter();output,receipt=frame.export(edited,reconstruction=mode,mask=mask,return_receipt=True);seconds=time.perf_counter()-started
                    reduced=cv2.resize(output,(can.shape[1],can.shape[0]),interpolation=cv2.INTER_AREA)
                    assert np.isfinite(output).all() and output.min()>=0 and output.max()<=1
                    if mask is not None:assert np.array_equal(output[mask==0],source[mask==0])
                    quantized=trial.rr.to_u8(output).astype(np.float32)/255
                    metric={'pid':row['pid'],'edit':name,'mask':mask_name,'mode':mode,'seconds':seconds,'dehaze_core_seconds':core_seconds,'error':trial.errors(reduced-target),'u8_error':trial.errors(cv2.resize(quantized,(can.shape[1],can.shape[0]),interpolation=cv2.INTER_AREA)-target),'projection':receipt.get('projection'),'finite':True,'mask_zero_exact':True,'export_receipt':receipt}
                    metrics.append(metric)
                    if row['pid'] in ['07db7c09_jpeg','0301af4a_jpeg','049ac5ac_jpeg','08a735d3_jpeg'] and mask_name=='none' and name=='dehaze75_clarity75':
                        key=row['pid'];pictures.setdefault(key,{'before':can,'target':edited})[mode]=reduced
                        h,w=source.shape[:2];side=min(256,h,w);y=(h-side)//2;x=(w-side)//2
                        crops.setdefault(key,{'before':source[y:y+side,x:x+side]})[mode]=output[y:y+side,x:x+side]
                    print('EXPORT',row['pid'],name,mask_name,mode,round(seconds,3),metric['error'],flush=True)
        print('PHOTO_COMPLETE',row['pid'],flush=True)
    trial.write(out/'metrics.json',metrics)
    summary={}
    for edit in edits:
        summary[edit]={}
        for mask in ['none','right_half']:
            summary[edit][mask]={}
            for mode in modes:
                selected=[r for r in metrics if r['edit']==edit and r['mask']==mask and r['mode']==mode]
                summary[edit][mask][mode]={'n':len(selected),'mean_codes':float(np.mean([r['error']['mean_codes'] for r in selected])),'max_codes':max(r['error']['max_codes'] for r in selected),'u8_mean_codes':float(np.mean([r['u8_error']['mean_codes'] for r in selected])),'u8_max_codes':max(r['u8_error']['max_codes'] for r in selected),'median_seconds':float(np.median([r['seconds'] for r in selected])),'converged':sum(bool((r['projection']or{}).get('converged')) for r in selected),'mse_nonincreasing':all((r['projection']or{}).get('mse_nonincreasing',True) for r in selected)}
    report={'source_count':len(rows),'exports':len(metrics),'summary':summary,'all_finite_and_mask_zero_checks_passed':True,'limits':'No quality selection or fitting of the root core. Reconstruction checks only; clipping, noninteger area overlap, masks and uint8 quantization can leave error.'}
    trial.write(out/'summary.json',report)
    sheet=Image.new('RGB',(5*320,4*250),'white');crop_sheet=Image.new('RGB',(4*280,4*280),'white')
    for i,key in enumerate(pictures):
        p=pictures[key]
        for j,name in enumerate(['before','target',*modes]):sheet.paste(trial.tile(p[name],key+' '+name),(j*320,i*250))
        p=crops[key]
        for j,name in enumerate(['before',*modes]):crop_sheet.paste(trial.tile(p[name],key+' '+name,280,280),(j*280,i*280))
    sheet.save(out/'actual_core_sheet.jpg',quality=94);crop_sheet.save(out/'actual_core_crop_sheet.jpg',quality=94)
    print('COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':main()
