"""Frozen source-disjoint functional diagnostics and executor composition checks."""
import hashlib,json,os,sys,time
from pathlib import Path
import cv2,numpy as np

BASE=Path('/path/to/lrxm/jpath/algorithmic_package_20261022')
sys.path[:0]=[str(BASE/'integration'),str(BASE),os.environ['JPATH_OPEN_ITEMS']]
import jpath_fast as fx
sys.path.insert(0,'/path/to/lrxm/jpath/algorithmic_dehaze_20261022')
import trial
from algorithmic_tools_20261022 import render
from algorithmic_tools_20261022.renderer import TOOLS
from algorithmic_tools_20261022.dehaze import dehaze as op
from preview import cell

OUT=BASE/'validation_v1b'
LEVELS=[25,50,75,100]
def action(name,v,mask=None):return {'tool':name,'version':TOOLS[name].VERSION,'strength':v,**({'mask':mask} if mask is not None else {})}

def api_checks():
 rng=np.random.default_rng(20261022);x=rng.uniform(.01,.99,(41,57,3)).astype(np.float32);original=x.copy();m=rng.random(x.shape[:2],dtype=np.float32);m[:10]=0;m[-10:]=1;mc=m.copy();results={}
 for name,tool in TOOLS.items():
  y=tool.apply(x,75);masked=tool.apply(x,75,mask=m)
  assert np.array_equal(tool.apply(x,0),x)
  assert np.array_equal(tool.apply(x.astype(np.float64),0),x.astype(np.float64))
  assert np.array_equal(tool.apply(x,75,mask=np.zeros_like(m)),x)
  assert np.array_equal(tool.apply(x,75,mask=np.ones_like(m)),y)
  assert np.array_equal(masked[m==0],x[m==0])
  assert np.array_equal(masked[m==1],y[m==1])
  assert np.max(np.abs(masked-(x+m[...,None]*(y-x)))) < 2e-7
  assert np.array_equal(y,tool.apply(x,75)) and np.array_equal(x,original) and np.array_equal(m,mc)
  continuity=[]
  for s in [-100,-75,-.001,0,50,75,99.999]:
   v=s+.001;y0=tool.apply(x,s);y1=tool.apply(x,v);assert np.isfinite(y0).all() and y0.min()>=0 and y0.max()<=1
   continuity.append(float(np.max(np.abs(y0-y1)))*255)
  input_delta=float(np.max(np.abs(tool.apply(np.clip(x+1e-6,0,1),75)-tool.apply(x,75))))*255
  assert max(continuity)<1 and input_delta<1
  bad=0
  for arg in [np.nan,np.inf,-101,101]:
   try:tool.apply(x,arg)
   except ValueError:bad+=1
  for im in [x*2,x-1,np.full_like(x,np.nan),x[...,0]]:
   try:tool.apply(im,50)
   except ValueError:bad+=1
  assert bad==8
  results[name]={'identity_masks_immutability_determinism':'passed','strength_step_001_max_code':max(continuity),'input_step_1e6_max_code':input_delta,'rejected_invalid_inputs':bad}
 for a in [[{'tool':'heal','version':'none','strength':1}],[{'tool':'dehaze','version':'unversioned','strength':1}],[{'tool':'dehaze','strength':1}]]:
  try:render(x,a)
  except ValueError:pass
  else:raise AssertionError('invalid action accepted')
 a=[action('dehaze',60,m),action('clarity',40,m)];y,r=render(x,a);direct=TOOLS['clarity'].apply(TOOLS['dehaze'].apply(x,60,mask=m),40,mask=m);assert np.array_equal(y,direct)
 assert np.array_equal(y[m==0],x[m==0])
 gray=np.full((32,32,3),.5,np.float32);assert np.array_equal(op.apply(gray,100),gray);assert np.mean(op.apply(gray,-75))>np.mean(gray)
 return results

def summarize(rows):
 result={}
 for name in ['baseline','algorithmic']:
  result[name]={}
  for subset in ['all','neutral_airlight','colored_airlight']:
   rs=[r for r in rows if subset=='all' or (r['condition']==0)==(subset=='neutral_airlight')]
   result[name][subset]={}
   for mode in ['fixed75','oracle_strength']:
    vs=[r['candidates'][f'{name}:75'] if mode=='fixed75' else min((r['candidates'][f'{name}:{v}'] for v in LEVELS),key=lambda p:p['mse']) for r in rs]
    result[name][subset][mode]={'n':len(vs),'median_psnr_gain_db':float(np.median([v['psnr_gain_db'] for v in vs])),'mean_mse':float(np.mean([v['mse'] for v in vs])),'worst_gain_db':min(v['psnr_gain_db'] for v in vs),'improved':sum(v['psnr_gain_db']>0 for v in vs),'mean_excess_clip_share':float(np.mean([v['excess_clip_share'] for v in vs]))}
 return result

def main():
 cv2.setNumThreads(1);OUT.mkdir();sources=[Path(op.__file__),BASE/'algorithmic_tools_20261022/dehaze/operators.py',BASE/'algorithmic_tools_20261022/renderer.py',Path(__file__),BASE/'integration/jpath_fast.py']
 manifest={'frozen_sha256':{str(p.relative_to(BASE)) if p.is_relative_to(BASE) else p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},'protocol':'PROTOCOL.md before source-disjoint check','offset':12,'count':16,'levels':LEVELS,'size':512,'purpose':'Known additional-scattering recovery; not naturally haze-free ground truth or SFT labels; equal strength numbers not equivalent; oracle uses reference.'};(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 checks=api_checks();print('API',json.dumps(checks),flush=True)
 data=trial.photos(16,512,12);manifest['source_ids']=[p for p,x in data];(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 F=fx.Fast(fast_dir='/path/to/jpath_20261019/fast/models_cand_wr4_ts_looks');stage=next(s for s in trial.rr.STAGES if s.name=='dehaze');rows=[];times={'baseline':[],'algorithmic':[]};inputs={}
 for pid,truth in data:
  for condition in range(4):
   x,t,A=trial.degrade(truth,condition);inputs[(pid,condition)]=(truth,x);row={'pid':pid,'condition':condition,'input_mse':trial.mse(x,truth),'candidates':{}}
   for v in LEVELS:
    start=time.process_time();yb,_=fx._local_group([stage],x,{'Dehaze':v},F);times['baseline'].append(1000*(time.process_time()-start))
    start=time.process_time();yn=op.apply(x,v);times['algorithmic'].append(1000*(time.process_time()-start))
    row['candidates'][f'baseline:{v}']=trial.metadata(x,np.clip(yb,0,1),truth);row['candidates'][f'algorithmic:{v}']=trial.metadata(x,yn,truth)
   rows.append(row);print('CASE',len(rows),pid,condition,flush=True)
   (OUT/'progress.json').write_text(json.dumps({'rows':rows},indent=2)+'\n')
 # Real full-recipe adapter checks, on the first new source with fixed settings.
 source=data[0][1];recipe=trial.rr.recipe_from_settings({'Exposure2012':.25,'Contrast2012':15,'Saturation':5})
 baseline,_=fx.render(source,recipe,F);zero,zr=fx.render(source,recipe,F,algorithmic_actions=[action('dehaze',0),action('clarity',0)])
 assert np.array_equal(baseline,zero)
 a=[action('dehaze',60),action('clarity',35)];edited,receipt=fx.render(source,recipe,F,algorithmic_actions=a);carrier=np.clip(baseline,0,1);expected,_=render(carrier,a);assert np.array_equal(edited,baseline+(expected-carrier))
 adapter={'zero_exact_identity':True,'composition_exact':True,'receipt':receipt['algorithmic']}
 summary=summarize(rows);report={'manifest':manifest,'api_checks':checks,'adapter':adapter,'summary':summary,'cpu_ms_median':{k:float(np.median(v)) for k,v in times.items()},'rows':rows}
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 # Include poorest results and spread, retaining full cases/metrics in the report.
 ordered=sorted(rows,key=lambda r:r['candidates']['algorithmic:75']['psnr_gain_db']);chosen=ordered[:2]+ordered[30:32]+ordered[-2:];sheets=[]
 for r in chosen:
  truth,x=inputs[(r['pid'],r['condition'])];b,_=fx._local_group([stage],x,{'Dehaze':75},F)
  sheets.append(np.hstack([cell(truth,r['pid']+' reference'),cell(x,'known haze '+str(r['condition'])),cell(np.clip(b,0,1),'baseline +75'),cell(op.apply(x,75),'algorithmic +75'),cell(op.apply(x,100),'algorithmic +100')]))
 cv2.imwrite(str(OUT/'source_disjoint_sheet.jpg'),cv2.cvtColor(np.vstack(sheets),cv2.COLOR_RGB2BGR))
 natural=[]
 for pid,x in data[:6]:natural.append(np.hstack([cell(x,pid+' original'),cell(op.apply(x,40),'dehaze +40'),cell(op.apply(x,75),'dehaze +75'),cell(op.apply(x,-50),'dehaze -50')]))
 cv2.imwrite(str(OUT/'natural_signed_sheet.jpg'),cv2.cvtColor(np.vstack(natural),cv2.COLOR_RGB2BGR))
 print('SUMMARY',json.dumps({'summary':summary,'cpu_ms_median':report['cpu_ms_median'],'adapter':adapter,'api':checks}),flush=True)
if __name__=='__main__':main()
