import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.optimize import least_squares
import range_chart as rc,range_decode as rd,range_masks as rm
z=np.load(Path(__file__).parent/'latent_chart.npz');v=(z['error']<.003)&(abs(z['constraint'])<.005)&(z['width']>.57)&(z['width']<.62);ids=z['ids'][v];x=z['coords'][v]
r,rows=rd.chart_data('XR1');rows=[t for t in rows if t[4]>0];w=rd.calibrated_weights(r)
for row in rows:
 name,c,amount,y,rad,hl=row
 d=x-c;d[:,0]=np.maximum(abs(d[:,0])-hl,0)
 pred=lambda width: (lambda t:t*t*(3-2*t))(np.clip(1-np.maximum(np.linalg.norm(d,axis=-1)-rad,0)/width,0,1))
 fit=least_squares(lambda p:pred(np.exp(p[0]))-y[ids],[-1.5]);print(name,'width',np.exp(fit.x[0]),'mae',np.mean(abs(fit.fun)),'meantruth',np.nanmean(y))
for method in ['ball','cylinder','per_l']:
 def pred(p):
  c=np.array(rc.LAVENDER);L=x[:,0];lnear=np.clip(L,c[0,0],c[-1,0]);ab=np.stack([np.interp(lnear,c[:,0],c[:,j]) for j in [1,2]],-1);r=np.interp(lnear,c[:,0],c[:,3])*np.exp(p[1]);dl=abs(L-lnear)*np.exp(p[2]);dab=np.maximum(np.linalg.norm(x[:,1:]-ab,axis=-1)-r,0)
  d=rm.tube_distance(x,c,np.exp(p[1])) if method=='ball' else np.sqrt(dl**2+dab**2) if method=='cylinder' else np.maximum(dl,dab)
  t=np.clip(1-d/np.exp(p[0]),0,1);return t*t*(3-2*t)
 fit=least_squares(lambda p:pred(p)-w['area_lav_grey'][ids],[-1,0,0],bounds=([-6,-3,-3],[2,3,3]))
 print('LAV',method,np.exp(fit.x),np.sqrt(np.mean(fit.fun**2)),np.mean(w['area_lav_grey'][ids]))
