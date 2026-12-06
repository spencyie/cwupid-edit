"""Bounded analytic diagnostics on already rendered development charts."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.optimize import least_squares
import range_chart as rc,range_decode as rd,range_masks as rm
from common import SSD
from PIL import Image
HERE=Path(__file__).parent
r,rows=rd.chart_data('XR1');_,extra=rd.chart_data('XR2S');rows+=extra
rec=json.loads((SSD/'out/XR1_manifest_receipts.json').read_text())
im=np.asarray(Image.open(rec['XR1_000_noop.jpg']['output']).convert('RGB'))
ids=np.where(np.logical_and.reduce([np.isfinite(t[3]) for t in rows]))[0][::8]
# Fit point rows only: isolate coordinate transform from area geometry.
rows=[t for t in rows if t[4]==0]
cc=np.repeat(np.stack([t[1] for t in rows]),len(ids),axis=0);aa=np.repeat([t[2] for t in rows],len(ids))
yy=np.concatenate([t[3][ids] for t in rows]);out=[]
for space in ['srgb','d50','prophoto']:
 for eq in [True,False]:
  norm=dict(space=space,rgb_stretch=False,lab_stretch=False,equalise=eq)
  x=rc.read_patches(rm.normalised_lab(im,**norm)*255);xx=np.tile(x[ids],(len(rows),1))
  for kind in ['cubic_distance','cubic_squared','gauss','power_distance']:
   def pred(p):
    coords=xx*np.exp(p[:3])+p[3:6];d2=np.sum((coords-cc)**2,axis=-1)
    width=np.exp(p[6])+np.exp(p[7])*aa**np.exp(p[8]);u=d2/width**2
    if kind=='gauss':return np.exp(-u/2)
    u=u**(.5 if kind=='cubic_distance' else np.exp(p[9]) if kind=='power_distance' else 1)
    t=np.maximum(1-u,0);return t*t*(3-2*t)
   fit=least_squares(lambda p:pred(p)-yy,[0]*6+[-3,0,0,0],bounds=([-1]*3+[-.5]*3+[-8,-5,-2,-2],[1]*3+[.5]*3+[1,2,2,2]),max_nfev=90)
   o=dict(space=space,equalise=eq,kernel=kind,rmse=float(np.sqrt(np.mean(fit.fun**2))),p=fit.x.tolist());out.append(o);print(json.dumps(o),flush=True)
(HERE/'chart_point_diagnostics.json').write_text(json.dumps(out,indent=2))
