"""Bounded analytic calibration to same-domain Lightroom JPEG effects, never new targets."""
from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np
from scipy.optimize import least_squares
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P.parent)]
from range_v4.normalization_initial import normalised_lab
from range_v4.development import families,HERE
from range_v2.decoder import area_distance
from range_check import mask_metrics
import range_masks as rm

def predict(x,m,p):
 x=x*np.exp(p[:3])+p[3:6]
 if m['sample_type']==0:d=np.linalg.norm(x-np.array(m['points'][0][:3]),axis=-1)
 else:d=area_distance(x,m['areas'][0]['comps'])
 t=np.clip(1-d/(.2+.8*m['amount']),0,1)
 return (t*t*(3-2*t))**np.exp(p[6])

def summarise(samples,p,split):
 out=[]
 for x,m,raw,jpg,wt,fid,spl in samples:
  if split!='all' and spl!=split:continue
  pred=predict(x,m,p);v=np.ones(len(raw),bool)
  out.append(dict(family=fid,sample_type=m['sample_type'],candidate=mask_metrics(pred,raw,v),lightroom=mask_metrics(jpg,raw,v),vs_jpg=mask_metrics(pred,jpg,v)))
 summary={}
 for name,typ in [('overall',None),('point',0),('area',1)]:
  rows=[r for r in out if typ is None or r['sample_type']==typ];summary[name]={'masks':len(rows)}
  for method in ['candidate','lightroom','vs_jpg']:
   summary[name][method]={k:float(np.median([r[method][k] for r in rows if r[method][k] is not None])) for k in ['corr','iou','mae']}
   summary[name][method]['family_mae']=float(np.mean([np.mean([r[method]['mae'] for r in rows if r['family']==f]) for f in {r['family'] for r in rows}]))
 return summary

def main():
 manifest=json.loads((HERE/'development_manifest.json').read_text());splits={r['family']:r['split'] for r in manifest['families']};assert len(splits)==95
 configs=[dict(stats_width=w,rgb_stretch=s,clip_fraction=1/4096) for w,s in itertools.product([64,128,192,256],[False,'linear','prophoto'])];samples=[[] for n in configs]
 for f in families():
  ms=[rm.parse(r['xml']) for r in f['rows']];counts={i:sum(m['sample_type']==i for m in ms) for i in [0,1]}
  for n,ss in zip(configs,samples):
   x=normalised_lab(f['before'],**n)
   for r,m in zip(f['rows'],ms):
    ix=np.flatnonzero(r['valid'])[::192];wt=1/np.sqrt(max(len(ix)*counts[m['sample_type']],1));ss.append((x.reshape(-1,3)[ix],m,r['raw'].ravel()[ix],r['jpg'].ravel()[ix],wt,f['family'],splits[f['family']]))
 print('features ready',len(samples[0]),flush=True);out=[]
 for i,(n,ss) in enumerate(zip(configs,samples)):
  p0=np.zeros(7)
  def fun(p):return np.r_[np.concatenate([(predict(x,m,p)-jpg)*wt for x,m,raw,jpg,wt,fid,spl in ss if spl=='fit']),.01*p]
  fit=least_squares(fun,p0,max_nfev=60,bounds=([np.log(.7)]*3+[-.2]*3+[np.log(.6)],[np.log(1.4)]*3+[.2]*3+[np.log(1.5)]),loss='soft_l1',f_scale=.03)
  row=dict(index=i,normalisation=n,scale=np.exp(fit.x[:3]).tolist(),offset=fit.x[3:6].tolist(),response_gamma=float(np.exp(fit.x[6])),width_base=.2,width_amount=.8,objective='same-domain Lightroom JPEG effects; family/type balanced, 7 parameters',validation=summarise(ss,fit.x,'val'),all_development=summarise(ss,fit.x,'all'))
  out.append(row);(HERE/'candidates.json').write_text(json.dumps(out,indent=2)+'\n');print(i,n,'val',row['validation'],flush=True)
if __name__=='__main__':main()
