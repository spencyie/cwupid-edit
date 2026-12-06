"""Development-only color-plane sweep and actual-photo comparison sheets."""
import json,os,sys,time,hashlib
from pathlib import Path
import cv2,numpy as np
BASE=Path('/path/to/lrxm/jpath/algorithmic_v2_20261023')
sys.path[:0]=[str(BASE),os.environ['JPATH_OPEN_ITEMS']]
from algorithmic_tools_20261022.colored_v2 import planes
sys.path.insert(0,'/path/to/lrxm/jpath/algorithmic_dehaze_20261022')
import trial as old
from preview import cell
def main():
 cv2.setNumThreads(1);out=BASE/os.environ.get('COLOR_TRIAL_TAG','colored_development');out.mkdir();rows=[];sources=old.fixtures()+old.photos(12,512,0);times=[]
 (out/'manifest.json').write_text(json.dumps({'variants':planes.CONFIGS,'scope':'first12 reused development originals + mathematical fixture, no held-out claims','source_sha':hashlib.sha256(Path(planes.__file__).read_bytes()).hexdigest(),'levels':[25,50,75,100]},indent=2)+'\n')
 for pid,truth in sources:
  for c in range(4):
   x,t,A=old.degrade(truth,c);r={'pid':pid,'condition':c,'candidates':{},'airlight':{}}
   for name in planes.CONFIGS:
    start=time.process_time();a=planes.analyze(x,name);times.append(time.process_time()-start);r['airlight'][name]={'estimated':a['A'].tolist(),'known':A.tolist(),'info':a['airlight_info']}
    for v in [25,50,75,100]:r['candidates'][f'{name}:{v}']=old.metadata(x,planes.apply_analysis(a,v),truth)
   rows.append(r)
  print('PHOTO',len(rows),pid,flush=True)
 summary={}
 for name in planes.CONFIGS:
  summary[name]={}
  for mode in ['fixed75','oracle']:
   vs=[r['candidates'][f'{name}:75'] if mode=='fixed75' else min((r['candidates'][f'{name}:{v}'] for v in [25,50,75,100]),key=lambda p:p['mse']) for r in rows]
   summary[name][mode]={'mean_mse':float(np.mean([p['mse'] for p in vs])),'median_psnr_gain':float(np.median([p['psnr_gain_db'] for p in vs])),'worst_gain':min(p['psnr_gain_db'] for p in vs),'improved':sum(p['psnr_gain_db']>0 for p in vs),'mean_excess_clipping':float(np.mean([p['excess_clip_share'] for p in vs]))}
 (out/'report.json').write_text(json.dumps({'summary':summary,'rows':rows,'analysis_ms_median':1000*float(np.median(times))},indent=2)+'\n')
 pictures=[]
 for pid,x in sources[1:]:
  pictures.append(np.hstack([cell(x,pid+' original')]+[cell(planes.apply(x,75,name),name+' +75') for name in ['neutral','plane_full','plane_significant','plane_significant_ridge']]))
 cv2.imwrite(str(out/'natural_airlight.jpg'),cv2.cvtColor(np.vstack(pictures),cv2.COLOR_RGB2BGR));print('SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
