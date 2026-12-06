"""Frozen v2 core checks on the remaining12 DEV sources and stronger haze colors."""
import hashlib,json,os,sys,time
from pathlib import Path
import cv2,numpy as np
BASE=Path('/path/to/lrxm/jpath/algorithmic_v2_20261023');sys.path[:0]=[str(BASE),os.environ['JPATH_OPEN_ITEMS']]
from algorithmic_tools_20261022.colored_v2 import dehaze_v2 as new,planes
from algorithmic_tools_20261022.dehaze import dehaze as oldop
from algorithmic_tools_20261022.dehaze.operators import decode,encode
sys.path.insert(0,'/path/to/lrxm/jpath/algorithmic_dehaze_20261022');import trial as old
from preview import cell
OUT=BASE/'colored_frozen_v2';LEVELS=[25,50,75,100];COLORS=[0.,.5,1.]

def degrade(truth,c):
 if c<4:return old.degrade(truth,c)
 h,w=truth.shape[:2];yy,xx=np.mgrid[:h,:w].astype(np.float32);xx/=max(w-1,1);yy/=max(h-1,1)
 As=[[1,.65,.42],[.45,.7,1],[.95,.65,.9],[.65,.65,.65]]
 A=np.asarray(As[c-4],np.float32);t=.25+.55*(.5*xx+.5*yy)
 return np.clip(encode(decode(truth)*t[...,None]+A*(1-t[...,None])),0,1),t,A

def checks():
 rng=np.random.default_rng(811);x=rng.uniform(.01,.99,(43,57,3)).astype(np.float32);original=x.copy();m=rng.random(x.shape[:2],dtype=np.float32);m[:9]=0;m[-9:]=1;mc=m.copy();y=new.process(x,75);z=new.process(x,75,mask=m)
 assert np.array_equal(new.process(x,0),x) and np.array_equal(new.process(x,100,mask=np.zeros_like(m)),x)
 assert np.array_equal(z[m==0],x[m==0]) and np.array_equal(z[m==1],y[m==1]);assert np.max(np.abs(z-(x+m[...,None]*(y-x))))<2e-7
 assert np.array_equal(x,original) and np.array_equal(m,mc) and np.array_equal(y,new.process(x,75))
 curves=[]
 for s in [-100,-75,-.001,0,50,75,99.999]:
  a=new.process(x,s);b=new.process(x,s+.001);curves.append(float(np.max(np.abs(a-b)))*255);assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
 colors=[float(np.max(np.abs(new.process(x,75,c+.00001)-new.process(x,75,c))))*255 for c in [0,.2,.5,.99999]]
 perturb=float(np.max(np.abs(new.process(np.clip(x+1e-6,0,1),75)-new.process(x,75))))*255
 assert max(curves)<1 and max(colors)<1 and perturb<1
 invalid=0
 for s,c in [(np.nan,1),(101,1),(50,np.nan),(50,-.1),(50,1.1)]:
  try:new.process(x,s,c)
  except ValueError:invalid+=1
 assert invalid==5
 flat=np.full((64,64,3),.5,np.float32);assert np.array_equal(new.process(flat,100),flat);assert np.mean(new.process(flat,-75))>np.mean(flat)
 return {'zero_masks_immutability_determinism':'passed','max_strength_step_001_codes':max(curves),'max_color_step_1e5_codes':max(colors),'input_step_1e6_codes':perturb,'rejected_invalid':invalid}

def summary(rows):
 result={}
 for method in ['v1_neutral','v2_neutral','v2_auto','v2_color_oracle']:
  result[method]={}
  for subset in ['all','neutral','colored']:
   rs=[r for r in rows if subset=='all' or ((r['condition'] in [0,7])==(subset=='neutral'))]
   result[method][subset]={}
   for mode in ['fixed75','oracle_strength']:
    vs=[]
    for r in rs:
     if method=='v2_color_oracle':keys=[f'v2:{c}:{v}' for c in COLORS for v in ([75] if mode=='fixed75' else LEVELS)]
     elif method=='v1_neutral':keys=[f'v1:{v}' for v in ([75] if mode=='fixed75' else LEVELS)]
     else:keys=[f'v2:{0. if method=="v2_neutral" else 1.}:{v}' for v in ([75] if mode=='fixed75' else LEVELS)]
     vs.append(min((r['candidates'][k] for k in keys),key=lambda p:p['mse']))
    result[method][subset][mode]={'n':len(vs),'mean_mse':float(np.mean([p['mse'] for p in vs])),'median_psnr_gain':float(np.median([p['psnr_gain_db'] for p in vs])),'worst_gain':min(p['psnr_gain_db'] for p in vs),'improved':sum(p['psnr_gain_db']>0 for p in vs),'mean_excess_clipping':float(np.mean([p['excess_clip_share'] for p in vs]))}
 return result

def main():
 cv2.setNumThreads(1);OUT.mkdir();files=[Path(new.__file__),Path(planes.__file__),Path(__file__)]
 manifest={'frozen_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'source_offset':28,'source_count':12,'conditions':8,'levels':LEVELS,'color_controls':COLORS,'protocol':'PROTOCOL.md','purpose':'Known additional-scattering recovery, not naturally clear ground truth. Oracle color/strength uses target; not learned policy.'};(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 for p in files:(OUT/(p.stem+'_used.py')).write_bytes(p.read_bytes())
 api=checks();print('API',json.dumps(api),flush=True);data=old.photos(12,512,28);manifest['source_ids']=[p for p,x in data];rows=[];timings=[];images={}
 for pid,truth in data:
  for c in range(8):
   x,t,A=degrade(truth,c);row={'pid':pid,'condition':c,'known_A_linear':A.tolist(),'candidates':{}};images[(pid,c)]=(truth,x)
   for v in LEVELS:row['candidates'][f'v1:{v}']=old.metadata(x,oldop.apply(x,v),truth)
   for color in COLORS:
    start=time.process_time();a=new.prepare(x,color);analysis_ms=1000*(time.process_time()-start);row.setdefault('airlight',{})[str(color)]=a.receipt()
    for v in LEVELS:
     start=time.process_time();y=a.apply(v);timings.append(analysis_ms+1000*(time.process_time()-start));row['candidates'][f'v2:{color}:{v}']=old.metadata(x,y,truth)
   rows.append(row)
  print('PHOTO',len(rows),pid,flush=True)
  (OUT/'progress.json').write_text(json.dumps({'rows':rows},indent=2)+'\n')
 report={'manifest':manifest,'summary':summary(rows),'api':api,'cpu_operator_ms_median':float(np.median(timings)),'rows':rows};(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 ordered=sorted(rows,key=lambda r:r['candidates']['v2:1.0:75']['psnr_gain_db']);chosen=ordered[:2]+ordered[46:48]+ordered[-2:];sheets=[]
 for r in chosen:
  truth,x=images[(r['pid'],r['condition'])];sheets.append(np.hstack([cell(truth,r['pid']+' reference'),cell(x,'added haze '+str(r['condition'])),cell(oldop.apply(x,75),'v1 neutral +75'),cell(new.process(x,75),'v2 auto +75'),cell(new.process(x,100),'v2 auto +100')]))
 cv2.imwrite(str(OUT/'recovery_sheet.jpg'),cv2.cvtColor(np.vstack(sheets),cv2.COLOR_RGB2BGR))
 natural=[np.hstack([cell(x,pid+' original'),cell(oldop.apply(x,75),'v1 +75'),cell(new.process(x,75,color=0),'v2 neutral +75'),cell(new.process(x,75),'v2 auto +75')]) for pid,x in data]
 cv2.imwrite(str(OUT/'natural_sheet.jpg'),cv2.cvtColor(np.vstack(natural),cv2.COLOR_RGB2BGR));print('SUMMARY',json.dumps({'summary':report['summary'],'api':api,'cpu_operator_ms_median':report['cpu_operator_ms_median']}),flush=True)
if __name__=='__main__':main()
