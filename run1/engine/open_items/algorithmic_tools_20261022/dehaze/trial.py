"""Functional haze-recovery trials; fixed-strength and oracle-strength reported separately."""
import hashlib,json,sys,time,os
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;OI=Path(os.environ.get('JPATH_OPEN_ITEMS',HERE.parents[1]));sys.path[:0]=[str(OI),str(OI.parent)]
import operators as op
import jpath_fast as fx,jpath_fast_eval as ev,recipe_renderer as rr
from training_scope import native_has_heal_remove
ROOT=Path('/path/to/lrxm/jpath/algorithmic_dehaze_20261022');LEVELS=[25,50,75,100]
YW=op.YW

def resize(x,size):
 h,w=x.shape[:2];k=size/max(h,w);return cv2.resize(x,(round(w*k),round(h*k)),interpolation=cv2.INTER_AREA)
def mse(x,y):return float(np.mean((np.asarray(x,np.float64)-y)**2))
def metadata(x,y,truth):
 e=mse(x,truth);f=mse(y,truth);return {'mse':f,'psnr_gain_db':float(10*np.log10(max(e,1e-12)/max(f,1e-12))),'excess_clip_share':float(np.mean(((y<=1/255)|(y>=254/255))&((truth>2/255)&(truth<253/255))))}
def fixtures():
 yy,xx=np.mgrid[:256,:256].astype(np.float32)/255;colors=np.array([[.02,.08,.03],[.75,.15,.06],[.15,.35,.7],[.02,.02,.02],[.7,.7,.7],[.3,.1,.4]],np.float32);chart=colors[np.minimum((xx*6).astype(int),5)];chart=np.clip(chart*(.6+.4*np.cos(2*np.pi*yy*12)**2)[...,None],0,1);return [('mathematical_colors',op.encode(chart))]
def degrade(x,condition):
 h,w=x.shape[:2];yy,xx=np.mgrid[:h,:w].astype(np.float32);xx/=max(w-1,1);yy/=max(h-1,1)
 if condition==0:t=np.full((h,w),.45,np.float32);A=np.array([.9,.9,.9],np.float32)
 elif condition==1:t=.25+.6*yy;A=np.array([.95,.85,.72],np.float32)
 elif condition==2:t=.2+.65*xx;A=np.array([.72,.85,.98],np.float32)
 else:t=.25+.6*np.clip(np.hypot(xx-.5,yy-.5)*1.4,0,1);A=np.array([.8,.95,.84],np.float32)
 I=op.decode(x)*t[...,None]+A*(1-t[...,None]);return np.clip(op.encode(I),0,1),t,A

def photos(n=12,size=256,offset=0):
 ev.DEV=Path('/path/to/jpath_20261019/DEV_final3');pairs=ev.pairs();pairs=sorted(pairs,key=lambda p:hashlib.sha256((p['pid']+'functional-haze-20261022').encode()).hexdigest())[offset:offset+n];out=[]
 for p in pairs:
  assert not any(native_has_heal_remove((p['dir']/f).read_bytes()) for f in ['preview_before_settings.xmp','preview_after_settings.xmp']);out.append((p['pid'],resize(ev.before512(p['dir']),size)))
 return out

def main():
 cv2.setNumThreads(1);ROOT.mkdir(exist_ok=True);out=ROOT/'trial_v1.json';assert not out.exists();data=fixtures()+photos();F=fx.Fast(fast_dir='/path/to/jpath_20261019/fast/models_cand_wr4_ts_looks');stage=next(s for s in rr.STAGES if s.name=='dehaze');rows=[];sources=[];timings={k:[] for k in op.VARIANTS}
 config={'source_ids':[p for p,x in data],'size':256,'conditions':4,'positive_strengths':LEVELS,'variants':op.VARIANTS,'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'operators.py']},'purpose':'Recover only the known deterministic additional scattering layer. Underlying photos need not be naturally haze-free. Not SFT labels or a learned policy.','selection':'Fixed strength75 and per-image best positive strength (oracle reachable ceiling) are separate. Trial photos0:12 are development. A separate untouched offset12:28 source group will be used after fixed choice.'};(ROOT/'trial_v1_manifest.json').write_text(json.dumps(config,indent=2)+'\n')
 for pid,truth in data:
  sources.append({'pid':pid,'pixels_sha256':hashlib.sha256(truth.tobytes()).hexdigest()})
  for condition in range(4):
   x,t,A=degrade(truth,condition);row={'pid':pid,'condition':condition,'input_mse':mse(x,truth),'known_A_linear':A.tolist(),'candidates':{}}
   # Existing compiled operator, no WB/tone or full-recipe reference target.
   for v in LEVELS:
    y,_=fx._local_group([stage],x,{'Dehaze':v},F);row['candidates'][f'baseline:{v}']=metadata(x,np.clip(y,0,1),truth)
   for name in op.VARIANTS:
    st=time.process_time();analysis=op.analyze(x,name);timings[name].append(1000*(time.process_time()-st));row.setdefault('airlight',{})[name]=analysis.A.tolist()
    for v in LEVELS:row['candidates'][f'{name}:{v}']=metadata(x,analysis.apply(v),truth)
   rows.append(row);print('CASE',len(rows),pid,condition,flush=True)
   (ROOT/'trial_v1_progress.json').write_text(json.dumps({'rows':rows,'sources':sources},indent=2)+'\n')
 summary={}
 for name in ['baseline']+list(op.VARIANTS):
  fixed=[r['candidates'][f'{name}:75'] for r in rows];best=[min((r['candidates'][f'{name}:{v}'] for v in LEVELS),key=lambda q:q['mse']) for r in rows]
  summary[name]={}
  for label,vs in [('fixed75',fixed),('oracle_strength',best)]:summary[name][label]={'median_psnr_gain_db':float(np.median([v['psnr_gain_db'] for v in vs])),'mean_mse':float(np.mean([v['mse'] for v in vs])),'improved':sum(v['psnr_gain_db']>0 for v in vs),'n':len(vs),'worst_psnr_gain_db':min(v['psnr_gain_db'] for v in vs),'mean_excess_clip_share':float(np.mean([v['excess_clip_share'] for v in vs]))}
  if name in timings:summary[name]['analysis_cpu_ms_median']=float(np.median(timings[name]))
 report={'config':config,'summary':summary,'rows':rows,'sources':sources};out.write_text(json.dumps(report,indent=2)+'\n');print('SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
