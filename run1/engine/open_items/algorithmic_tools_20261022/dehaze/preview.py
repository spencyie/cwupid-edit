"""Review sheets: paired known-scattering diagnostics and unaltered native photos."""
import json
import cv2,numpy as np
import operators as op,trial,trial_v2 as v2

def cell(x,label):
 h,w=x.shape[:2];k=min(320/w,260/h);p=cv2.resize(x,(round(w*k),round(h*k)));y=np.full((290,320,3),245,np.uint8);q=np.clip(np.rint(p*255),0,255).astype(np.uint8);y[27:27+len(q),:q.shape[1]]=q;cv2.putText(y,label,(4,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1,cv2.LINE_AA);return y
def main():
 cv2.setNumThreads(1);data=dict(trial.fixtures()+trial.photos(size=512));F=trial.fx.Fast(fast_dir='/path/to/jpath_20261019/fast/models_cand_wr4_ts_looks');stage=next(s for s in trial.rr.STAGES if s.name=='dehaze')
 old=json.loads((trial.ROOT/'trial_v2.json').read_text());worst=sorted(old['rows'],key=lambda r:r['candidates']['dual_vector:100']['psnr_gain_db'])[:2];med=sorted(old['rows'],key=lambda r:r['candidates']['dual_vector:100']['psnr_gain_db'])[25:27];best=sorted(old['rows'],key=lambda r:r['candidates']['dual_vector:100']['psnr_gain_db'])[-2:];rows=[]
 for r in worst+med+best:
  pid,c=r['pid'],r['condition'];truth=data[pid];x,_,_=trial.degrade(truth,c);a=v2.analyze(x,'dual_vector');b,_=trial.fx._local_group([stage],x,{'Dehaze':100},F)
  rows.append(np.hstack([cell(truth,pid+' reference'),cell(x,'known added haze '+str(c)),cell(np.clip(b,0,1),'baseline +100'),cell(a.apply(90),'physical +90'),cell(a.apply(100),'physical +100')]))
 cv2.imwrite(str(trial.ROOT/'known_haze_sheet.jpg'),cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR))
 rows=[]
 for pid,x in list(data.items())[1:]:
  a=v2.analyze(x,'dual_vector');b,_=trial.fx._local_group([stage],x,{'Dehaze':75},F)
  rows.append(np.hstack([cell(x,pid+' original'),cell(np.clip(b,0,1),'baseline +75'),cell(a.apply(75),'physical +75'),cell(a.apply(90),'physical +90'),cell(a.apply(100),'physical +100')]))
 cv2.imwrite(str(trial.ROOT/'unaltered_photo_sheet.jpg'),cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR))
if __name__=='__main__':main()
