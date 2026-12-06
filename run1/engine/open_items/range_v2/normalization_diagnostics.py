import sys,itertools,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import range_masks as legacy
from normalization import colour_coords
HERE=Path(__file__).parent
files=sorted(HERE.glob('tomography_????????.npz'));out=[]
for p in files:
 z=np.load(p);v=z['valid']&(z['error']<.015)&np.isfinite(z['coords']).all(-1);src=z['source'];truth=z['coords'];res=[]
 for method,stretch,lab,eq in itertools.product(['lab','lut'],[False,True,'linear'],[False,True],[False,True]):
  n=dict(method=method,rgb_stretch=stretch,lab_stretch=lab,equalise=eq)
  if method=='lab':n['space']='d50'
  x=colour_coords(src,n);err=np.mean(abs(x[v]-truth[v]),axis=0)
  res.append({'normalisation':n,'mae':err.tolist(),'total':float(err.mean())})
 res.sort(key=lambda r:r['total']);out.append({'group':p.stem,'n':int(v.sum()),'results':res})
 print(p.stem,'n',v.sum(),'TRUTH RANGE',np.percentile(truth[v],[0,1,50,99,100],axis=0),flush=True)
 for r in res[:6]:print(r,flush=True)
(HERE/'normalization_diagnostics.json').write_text(json.dumps(out,indent=2))
