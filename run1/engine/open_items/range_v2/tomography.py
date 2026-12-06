"""Recover colour coordinates from independent chart probes, without fitting photo-test outputs."""
import sys,json,itertools,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
import range_chart as rc
from range_decode import calibrated_weights
from common import SSD
from xtools_data import open_rgb
HERE=Path(__file__).parent

def group_data(group):
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];jobs=[j for j in jobs if j['group']==group]
 rec=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());assert all(j['job'] in rec for j in jobs)
 r={};shape=None
 for j in jobs:
  item=rec[j['job']]
  for key,h in [('source','source_sha256'),('output','sha256')]:assert hashlib.sha256(Path(item[key]).read_bytes()).hexdigest()==item[h]
  im=open_rgb(item['output']);im.load()
  if group=='chart':r[j['variant']]=rc.read_patches(np.asarray(im))
  else:
   im=im.resize((384,round(384*im.height/im.width)),Image.Resampling.LANCZOS);shape=(im.height,im.width)
   r[j['variant']]=np.array(im).reshape(-1,3)/255
 source=open_rgb(jobs[0]['path'])
 if group!='chart':source=source.resize((shape[1],shape[0]),Image.Resampling.LANCZOS)
 return r,np.array(source),shape

def invert(centres,weights,width=None):
 """Weighted linear trilateration after analytically inverting the cubic falloff."""
 c=np.asarray(centres);y=np.asarray(weights);grid=np.linspace(0,1,10001);ks=(1-grid)**2*(1+2*grid)
 u=np.interp(np.nan_to_num(y),ks[::-1],grid[::-1]);valid=(y>.025)&(y<.975)&np.isfinite(y)
 coords=[];ws=[];errs=[];validout=[]
 for i in range(y.shape[1]):
  ok=valid[:,i];cc=c[ok];uu=u[ok,i];n=len(cc)
  if n<5:
   coords.append([np.nan]*3);ws.append(np.nan);errs.append(np.nan);validout.append(False);continue
  if width is None:
   A=np.c_[-2*cc,np.ones(n),-uu*uu];b=-np.sum(cc*cc,axis=-1)
  else:
   A=np.c_[-2*cc,np.ones(n)];b=width**2*uu*uu-np.sum(cc*cc,axis=-1)
  p,_,rank,_=np.linalg.lstsq(A,b,rcond=None)
  w=(np.sqrt(p[-1]) if p[-1]>0 else np.nan) if width is None else width
  coords.append(p[:3]);ws.append(w);errs.append(np.sqrt(np.mean((A@p-b)**2)));validout.append(rank==A.shape[1] and np.isfinite(w))
 return np.array(coords),np.array(ws),np.array(errs),np.array(validout)

def run_chart():
 r,src,shape=group_data('chart');w=calibrated_weights(r);cs=list(itertools.product([.2,.5,.8],repeat=3))
 x,width,e,v=invert(cs,np.stack([w[f'point_{i}'] for i in range(len(cs))]))
 good=v&(e<.004)&(width>.7)&(width<1)
 wm=float(np.median(width[good]));x,_,e,v=invert(cs,np.stack([w[f'point_{i}'] for i in range(len(cs))]),wm)
 print('CHART width',wm,'good',v.sum(),'error',np.nanpercentile(e,[50,90,99]),flush=True)
 np.savez_compressed(HERE/'tomography_chart.npz',coords=x,width=wm,error=e,valid=v,source=src)
 return wm

def run_photo(group,width):
 r,src,shape=group_data(group);w=calibrated_weights(r);cs=list(itertools.product([.25,.75],repeat=3))
 x,_,e,v=invert(cs,np.stack([w[f'point_{i}'] for i in range(len(cs))]),width)
 np.savez_compressed(HERE/f'tomography_{group}.npz',coords=x.reshape(*shape,3),width=width,error=e.reshape(shape),valid=v.reshape(shape),source=src)
 print(group,'valid',float(v.mean()),'error',np.nanpercentile(e,[50,90,99]),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='chart':run_chart()
 else:
  width=float(np.load(HERE/'tomography_chart.npz')['width'])
  for group in ['051907ac','561ab1d9','3f8b4e7a']:run_photo(group,width)
