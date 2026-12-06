"""Identify a compact polynomial colour transform from measured chart coordinates.

Analytic least-squares calibration only, using 17^3 chart patches; no neural training.
"""
import sys,json,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.interpolate import NearestNDInterpolator
from scipy.ndimage import map_coordinates
from skimage.color import rgb2lab
import range_chart as rc
HERE=Path(__file__).parent
z=np.load(HERE/'tomography_chart.npz');t=z['coords'][:17**3];v=z['valid'][:17**3]&np.isfinite(t).all(1)&(z['error'][:17**3]<.008)
rgb=rc.grid_colours()/255
for degree in [2,3,4,5]:
 terms=[p for p in itertools.product(range(degree+1),repeat=3) if sum(p)<=degree]
 feat=np.stack([np.prod(rgb**p,axis=-1) for p in terms],-1)
 # deterministic 20% colour-patch interpolation check (not photo qualification).
 train=v&(np.arange(len(v))%5!=0);test=v&~train
 coef=np.linalg.lstsq(feat[train],t[train],rcond=1e-7)[0]
 print('poly',degree,'test rmse',np.sqrt(np.mean((feat[test]@coef-t[test])**2,axis=0)),flush=True)
# LUT: fill only unobservable/dark patches by nearest measured patch, explicitly recorded.
filled=t.copy();filled[~v]=NearestNDInterpolator(rgb[v],t[v])(rgb[~v])
np.save(HERE/'chart_coordinate_lut.npy',filled.reshape(17,17,17,3).astype(np.float32))
print('LUT valid',int(v.sum()),'filled',int((~v).sum()),flush=True)
