"""Analytic proxy-path transport calibration on old development families only."""
import json,itertools
import numpy as np
from scipy.optimize import least_squares
import fit
from normalization import colour_coords
from range_check import mask_metrics
fs=[f for f in fit.families() if f['family'].startswith('old_')];out=[]
for stretch,mode in itertools.product([False,True,'linear'],['legacy','mid']):
 n=dict(method='lab',rgb_stretch=stretch,lab_stretch=True,equalise=True,pct=[0,100],space='d50',cdf_mode=mode)
 samples=[]
 for f in fs:
  x=colour_coords(f['before'],n)
  for r in f['rows']:
   ix=np.flatnonzero(r['valid'])[::96];samples.append((x.reshape(-1,3)[ix],fit.legacy.parse(r['xml']),r['raw'].ravel()[ix],r['jpg'].ravel()[ix],1/np.sqrt(len(ix)*len(f['rows'])),f['family']))
 for objective in ['raw','blend']:
  p0=np.r_[np.zeros(6),np.log([.2,.8])]
  def residual(p):
   return np.concatenate([(fit.predict(x,m,p)-(raw if objective=='raw' else .5*(raw+jpg)))*wt for x,m,raw,jpg,wt,fid in samples])
  result=least_squares(residual,p0,max_nfev=70,bounds=([-1]*3+[-.5]*3+[-4,-2],[1]*3+[.5]*3+[0,1]),loss='soft_l1',f_scale=.01)
  p=result.x;c={'normalisation':n,'kernel':'cubic','scale':np.exp(p[:3]).tolist(),'offset':p[3:6].tolist(),'width_base':float(np.exp(p[6])),'width_amount':float(np.exp(p[7])),'radius_scale':1.}
  met=[]
  for x,m,raw,jpg,wt,fid in samples:met.append({'family':fid,**mask_metrics(fit.predict(x,m,p),raw,np.ones(len(raw),bool))})
  score={k:float(np.median([r[k] for r in met if r[k] is not None])) for k in ['corr','iou','mae']};fm=float(np.mean([np.mean([r['mae'] for r in met if r['family']==fid]) for fid in set(r['family'] for r in met)]))
  v={'config':c,'objective':objective,'family_mae':fm,'summary':score};out.append(v);print(json.dumps(v),flush=True)
(fit.HERE/'transport_candidates.json').write_text(json.dumps(out,indent=2)+'\n')
