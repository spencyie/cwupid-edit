"""Development candidates for per-image normalization; LUT derives solely from chart measurements."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from functools import lru_cache
import range_masks as legacy
@lru_cache(maxsize=1)
def lut():return np.load(Path(__file__).with_name('chart_coordinate_lut.npy'))
def colour_coords(rgb,normalisation):
 n=dict(normalisation);method=n.pop('method','lab')
 if method=='lab':
  cdf_mode=n.pop('cdf_mode','legacy');bins=n.pop('cdf_bins',101)
  if cdf_mode=='legacy':return legacy.normalised_lab(rgb,**n)
  eq=n.pop('equalise',True);coords=legacy.normalised_lab(rgb,**n,equalise=False)
  if eq:
   y=coords[...,0];h,e=np.histogram(y,bins=bins,range=(0,1));cdf=np.cumsum(h).astype(float)
   if cdf_mode in ('zero','mid_zero'):cdf=(cdf-cdf[0])/max(cdf[-1]-cdf[0],1)
   else:cdf/=max(cdf[-1],1)
   edges=e[1:]
   if cdf_mode.startswith('mid'):edges=(e[:-1]+e[1:])/2
   coords[...,0]=np.interp(y,edges,cdf)
  return coords
 x=np.asarray(rgb,float)/255
 stretch=n.get('rgb_stretch',False);pct=n.get('pct',[0,100])
 if stretch=='linear':x=np.where(x>.04045,((x+.055)/1.055)**2.4,x/12.92)
 if stretch:
  lo,hi=np.percentile(x,pct,axis=(0,1));x=np.clip((x-lo)/np.maximum(hi-lo,1e-6),0,1)
 if stretch=='linear':x=np.where(x>.0031308,1.055*x**(1/2.4)-.055,12.92*x)
 coords=np.stack([map_coordinates(lut()[...,c],(x*16).transpose(2,0,1),order=1,mode='nearest') for c in range(3)],-1)
 if n.get('lab_stretch'):
  lo,hi=np.percentile(coords,pct,axis=(0,1));coords=(coords-lo)/np.maximum(hi-lo,1e-6)
 if n.get('equalise'):
  y=coords[...,0];h,e=np.histogram(y,101,range=(0,1));cdf=(np.cumsum(h)-.5*h)/h.sum();coords[...,0]=np.interp(y,(e[1:]+e[:-1])/2,cdf)
 return coords
