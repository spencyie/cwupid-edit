"""Development-only airlight alternatives. No tuning on the later source group."""
import json,time
from pathlib import Path
import cv2,numpy as np
import operators as op
import trial

CONFIGS={
 'bright_vector':(.98,0.,'bright'),
 'bright_vector_090':(.90,0.,'bright'),
 'bright_neutral_mix':(.98,.5,'bright'),
 'neutral_white':(1.,1.,'bright'),
 'floor_vector':(.98,0.,'floor'),
 'floor_neutral_mix':(.98,.5,'floor'),
 'dual_vector':(.98,0.,'dual'),
}

def analyze(x,name):
 p,mix,kind=CONFIGS[name];a=op.analyze(x,'linear_protected');I=a.image
 A=a.A.copy()
 floor=np.percentile(I.reshape(-1,3),1,axis=0).astype(np.float32)
 floor/=max(float(floor.max()),1e-5)
 if kind=='floor': A=floor
 elif kind=='dual': A=.5*A/max(float(A.max()),1e-5)+.5*floor
 A=A/max(float(A.max()),1e-5)
 A=p*((1-mix)*A+mix)
 h,w=I.shape[:2];scale=min(1.,256/max(h,w));s=cv2.resize(I,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA) if scale<1 else I
 r=max(1,round(.015625*max(s.shape[:2])))
 raw=1-cv2.erode((s/np.maximum(A,1e-5)).min(-1),np.ones((2*r+1,)*2,np.uint8),borderType=cv2.BORDER_REFLECT_101)
 t=op.guided(s@op.YW,np.clip(raw,.08,1),max(2,round(.04*max(s.shape[:2]))),1e-3)
 if scale<1:t=cv2.resize(t,(w,h),interpolation=cv2.INTER_LINEAR)
 a.A=A;a.transmission=np.clip(op.guided(I@op.YW,t,max(1,round(.0078125*max(h,w))),1e-4),.08,1)
 return a

def main():
 cv2.setNumThreads(1);out=trial.ROOT/'trial_v2.json';assert not out.exists();data=trial.fixtures()+trial.photos();rows=[]
 for pid,truth in data:
  for condition in range(4):
   x,_,_=trial.degrade(truth,condition);r={'pid':pid,'condition':condition,'candidates':{}}
   for name in CONFIGS:
    a=analyze(x,name)
    for v in trial.LEVELS:r['candidates'][f'{name}:{v}']=trial.metadata(x,a.apply(v),truth)
   rows.append(r)
 summary={}
 for name in CONFIGS:
  summary[name]={}
  for level in ['75','100','oracle']:
   vs=[min((r['candidates'][f'{name}:{v}'] for v in trial.LEVELS),key=lambda q:q['mse']) if level=='oracle' else r['candidates'][f'{name}:{level}'] for r in rows]
   summary[name][level]={'median_gain_db':float(np.median([v['psnr_gain_db'] for v in vs])),'mean_mse':float(np.mean([v['mse'] for v in vs])),'worst_gain_db':min(v['psnr_gain_db'] for v in vs),'excess_clip_share':float(np.mean([v['excess_clip_share'] for v in vs]))}
 out.write_text(json.dumps({'configs':CONFIGS,'summary':summary,'rows':rows},indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
