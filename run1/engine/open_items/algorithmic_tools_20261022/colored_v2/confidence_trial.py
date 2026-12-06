"""Development diagnostic: distinguish low-contrast haze from featureless noise."""
import os,sys,json,time
from pathlib import Path
import cv2,numpy as np
BASE=Path('/path/to/lrxm/jpath/algorithmic_v2_20261023');sys.path[:0]=[str(BASE),os.environ['JPATH_OPEN_ITEMS']]
from algorithmic_tools_20261022.colored_v2 import planes
sys.path.insert(0,'/path/to/lrxm/jpath/algorithmic_dehaze_20261022');import trial as old
from preview import cell
NOISE=[.01,.003,.001]
def change(a,noise):
 c=a['scene_confidence'];v=.01**2*c/max(1-c,1e-12);a=dict(a);a['scene_confidence']=v/(v+noise**2);return a
def main():
 cv2.setNumThreads(1);out=BASE/'confidence_development';out.mkdir();rows=[];pictures=[]
 sources=old.fixtures()+old.photos(12,512,0)
 for pid,truth in sources:
  for c in range(4):
   x,_,_=old.degrade(truth,c);base=planes.analyze(x,'plane_significant');row={'pid':pid,'condition':c,'candidates':{}}
   for n in NOISE:
    a=change(base,n)
    for v in [25,50,75,100]:row['candidates'][f'{n}:{v}']=old.metadata(x,planes.apply_analysis(a,v),truth)
   rows.append(row)
  if pid!='mathematical_colors':pictures.append(np.hstack([cell(truth,pid+' original')]+[cell(planes.apply_analysis(change(planes.analyze(truth,'plane_significant'),n),75),'floor '+str(n)+' +75') for n in NOISE]))
 noise_rows=[];rng=np.random.default_rng(20261023)
 for sigma in [.001,.003,.01]:
  x=np.clip(.5+rng.normal(0,sigma,(384,512,3)),0,1).astype(np.float32);base=planes.analyze(x,'plane_significant')
  for n in NOISE:
   y=planes.apply_analysis(change(base,n),100);noise_rows.append({'input_noise_sigma':sigma,'confidence_floor':n,'output_std_gain':float(y.std()/x.std()),'mean_shift_codes':float(abs(y.mean()-x.mean())*255)})
 summary={}
 for n in NOISE:
  summary[str(n)]={}
  for mode in ['fixed75','oracle']:
   ms=[r['candidates'][f'{n}:75'] if mode=='fixed75' else min((r['candidates'][f'{n}:{v}'] for v in [25,50,75,100]),key=lambda d:d['mse']) for r in rows]
   summary[str(n)][mode]={'mean_mse':float(np.mean([p['mse'] for p in ms])),'median_psnr_gain':float(np.median([p['psnr_gain_db'] for p in ms])),'worst_gain':min(p['psnr_gain_db'] for p in ms),'improved':sum(p['psnr_gain_db']>0 for p in ms)}
 cv2.imwrite(str(out/'natural_confidence.jpg'),cv2.cvtColor(np.vstack(pictures),cv2.COLOR_RGB2BGR));(out/'report.json').write_text(json.dumps({'summary':summary,'rows':rows,'noise':noise_rows},indent=2)+'\n');print('SUMMARY',json.dumps({'summary':summary,'noise':noise_rows}),flush=True)
if __name__=='__main__':main()
