"""Fit small colour-transform hypotheses to independently trilaterated chart coordinates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.optimize import least_squares
from skimage.color import rgb2lab,xyz2lab,rgb2hsv
import range_chart as rc
z=np.load(Path(__file__).parent/'latent_chart.npz');v=(z['error']<.003)&(abs(z['constraint'])<.005)&(z['width']>.57)&(z['width']<.62)
ids=z['ids'][v];target=z['coords'][v];rgb=np.r_[rc.grid_colours(),np.array(list(rc.PROBES.values()))][ids]/255
M=np.array([[.4360747,.3850649,.1430804],[.2225045,.7168786,.0606169],[.0139322,.0971045,.7141733]])
for gamma in [.45,1,1.5,1.8,2,2.2,2.4,3]:
 for matrix in [False,True]:
  lab=xyz2lab(rgb**gamma@M.T,illuminant='D50');n=np.c_[lab,np.ones(len(lab))]
  if matrix:
   p=np.linalg.lstsq(n,target,rcond=None)[0];pred=n@p
  else:
   ps=[np.linalg.lstsq(n[:,[i,3]],target[:,i],rcond=None)[0] for i in range(3)];pred=np.stack([n[:,[i,3]]@ps[i] for i in range(3)],-1)
  print(gamma,matrix,np.sqrt(np.mean((pred-target)**2,axis=0)))
print('samples')
for c in [(64,64,64),(128,128,128),(191,191,191),(255,0,0),(0,128,255)]:
 k=np.argmin(np.sum((rgb*255-c)**2,axis=1));print(rgb[k],target[k],rgb2lab(rgb[k][None]))
