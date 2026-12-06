"""Bounded analytic development calibration. Never imports or opens fresh test renders."""
import sys,json,copy,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.optimize import least_squares
from PIL import Image
import range_masks as legacy
from range_check import evaluation_families,mask_metrics
from normalization import colour_coords
from decoder import area_distance
from common import SSD
HERE=Path(__file__).parent;CACHE=SSD/'range_v2/development_cache';CACHE.mkdir(exist_ok=True)

def prepare(fresh=False):
 if fresh:
  from fresh_benchmark import families
  iterator=families('dev');prefix='fresh'
 else:iterator=itertools.chain(evaluation_families('dev'),evaluation_families('test'));prefix='old'
 for f in iterator:
  arrays={'before':f['before']};meta=[]
  for i,r in enumerate(f['rows']):
   arrays[f'raw{i}']=r['raw'];arrays[f'jpg{i}']=r['jpg'];arrays[f'valid{i}']=r['valid'];meta.append({'xml':r['xml'],'job':r['job']})
  arrays['metadata']=json.dumps(meta);np.savez_compressed(CACHE/f'{prefix}_{f["family"]}.npz',**arrays)
  print('cached',prefix,f['family'],flush=True)

def families():
 for p in sorted(CACHE.glob('*.npz')):
  z=np.load(p);meta=json.loads(str(z['metadata']));rows=[{**m,'raw':z[f'raw{i}'],'jpg':z[f'jpg{i}'],'valid':z[f'valid{i}']} for i,m in enumerate(meta)]
  yield {'family':p.stem,'before':z['before'],'rows':rows}

def predict(x,m,p):
 coords=x*np.exp(p[:3])+p[3:6]
 ds=[np.linalg.norm(coords-np.asarray(pt[:3]),axis=-1) for pt in m['points']]
 ds += [area_distance(coords,a['comps'],1.) for a in m['areas']]
 d=np.minimum.reduce(ds);width=np.exp(p[6])+m['amount']*np.exp(p[7]);t=np.clip(1-d/width,0,1)
 return t*t*(3-2*t)

def run():
 fs=list(families());assert len(fs)>=29
 candidates=[]
 # Calibration searches small normalization alternatives; family balancing prevents repeated edits dominating.
 for method,stretch,pct in itertools.product(['lab','lut'],[False,True,'linear'],[[0,100],[.5,99.5]]):
  n=dict(method=method,rgb_stretch=stretch,lab_stretch=True,equalise=True,pct=pct)
  if method=='lab':n['space']='d50'
  candidates.append(n)
 outcomes=[]
 for n in candidates:
  samples=[]
  for f in fs:
   x=colour_coords(f['before'],n)
   for r in f['rows']:
    ix=np.flatnonzero(r['valid'])[::96];samples.append((x.reshape(-1,3)[ix],legacy.parse(r['xml']),r['raw'].ravel()[ix],r['jpg'].ravel()[ix],1/np.sqrt(len(ix)*len(f['rows'])),f['family']))
  # Fit to native JPEG selection first; raw labels are used for development selection only.
  p0=np.r_[np.zeros(6),np.log([.2,.8])]
  fit=least_squares(lambda p:np.concatenate([(predict(x,m,p)-jpg)*wt for x,m,raw,jpg,wt,fid in samples]),p0,max_nfev=65,
    bounds=([-1]*3+[-.5]*3+[-4,-2],[1]*3+[.5]*3+[0,1]),loss='soft_l1',f_scale=.01)
  errs={};jerrs={}
  for x,m,raw,jpg,wt,fid in samples:
   pred=predict(x,m,fit.x);errs.setdefault(fid,[]).append(float(np.mean(abs(pred-raw))));jerrs.setdefault(fid,[]).append(float(np.mean(abs(pred-jpg))))
  fm=float(np.mean([np.mean(v) for v in errs.values()]));jm=float(np.mean([np.mean(v) for v in jerrs.values()]))
  p=fit.x;config={'normalisation':n,'kernel':'cubic','scale':np.exp(p[:3]).tolist(),'offset':p[3:6].tolist(),'width_base':float(np.exp(p[6])),'width_amount':float(np.exp(p[7])),'radius_scale':1.}
  out={'config':config,'raw_family_mae':fm,'jpeg_family_mae':jm,'families':len(fs),'per_family_mae':errs};outcomes.append(out)
  print(json.dumps({k:v for k,v in out.items() if k!='per_family_mae'}),flush=True)
 outcomes.sort(key=lambda v:v['raw_family_mae']);(HERE/'development_selection.json').write_text(json.dumps(outcomes,indent=2)+'\n')
 (HERE/'model.json').write_text(json.dumps(outcomes[0]['config'],indent=2)+'\n')
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare(len(sys.argv)>2 and sys.argv[2]=='fresh')
 else:run()
