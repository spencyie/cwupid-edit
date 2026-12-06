"""Research v2 colour-range decoder; qualification is recorded in results.json.

Legacy v1 remains frozen alongside this module. V2 fixes area cross-section geometry.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import range_masks as legacy

def area_distance(coords,components,radius_scale=1.):
 """Distance to the cross-section at clamped L, with a separate L end-cap distance.

Measured on independent chart coordinates: choose the section by L, interpolate a,b,r,
then combine outside-disc distance and outside-L distance. Nearest swept balls are wrong.
"""
 c=np.asarray(components,float)
 if np.any(np.diff(c[:,0])<=0):raise ValueError('Area component luminances must be strictly increasing')
 l=coords[...,0];q=np.clip(l,c[0,0],c[-1,0]);a=np.interp(q,c[:,0],c[:,1]);b=np.interp(q,c[:,0],c[:,2]);r=np.interp(q,c[:,0],c[:,3])*radius_scale
 dab=np.maximum(np.hypot(coords[...,1]-a,coords[...,2]-b)-r,0)
 return np.hypot(l-q,dab)

def model_space(rgb,config):
 if __package__:
  from .normalization import colour_coords
 else:
  from normalization import colour_coords
 return colour_coords(rgb,config['normalisation'])*np.asarray(config.get('scale',[1,1,1]))+np.asarray(config.get('offset',[0,0,0]))

def selection_from_coords(m,coords,config):
 ds=[np.linalg.norm(coords-np.asarray(p[:3]),axis=-1) for p in m['points']]
 ds += [area_distance(coords,a['comps'],config.get('radius_scale',1)) for a in m['areas']]
 d=np.minimum.reduce(ds);width=config['width_base']+m['amount']*config['width_amount']
 if m['areas']:width*=config.get('area_width_scale',1.)
 if not np.isfinite(width) or width<=0:raise ValueError('Invalid smoothing width')
 t=np.clip(1-d/width,0,1)
 return t*t*(3-2*t)

def weight_map(xml,rgb,config=None,*,invert=False):
 if config is None:config=json.loads(Path(__file__).with_name('model.json').read_text())
 rgb=np.asarray(rgb)
 if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or min(rgb.shape[:2])==0:raise ValueError('Expected nonempty HxWx3 uint8 sRGB')
 m=legacy.parse(xml);coords=model_space(rgb,config);w=selection_from_coords(m,coords,config)
 return (1-w if invert else w).astype(np.float32)
