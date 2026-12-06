import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from skimage.color import rgb2lab,rgb2hsv
import range_chart as rc
z=np.load(Path(__file__).parent/'latent_chart.npz');v=(z['error']<.003)&(abs(z['constraint'])<.005)&(z['width']>.57)&(z['width']<.62);ids=z['ids'][v];t=z['coords'][v,0]
im=np.array(Image.open('/path/to/lr_x_20261018/range_v2_jobs/XR3_chart_00_noop.jpg').convert('RGB'))[::4,::4]/255
colors=np.r_[rc.grid_colours(),np.array(list(rc.PROBES.values()))]/255
for gamma in [1,1.8,2.2,2.4]:
 for coeff in [[.2126,.7152,.0722],[.2225,.7169,.0606],[.288,.7119,.0001],[1/3,1/3,1/3]]:
  y=im**gamma@coeff;x=colors[ids]**gamma@coeff
  # Mid-CDF, rather than right-edge CDF, for discrete masses.
  sort=np.sort(y.ravel());cdf=(np.searchsorted(sort,x,side='left')+np.searchsorted(sort,x,side='right'))/(2*len(sort))
  print(gamma,coeff[0],float(np.mean(abs(cdf-t))),float(np.sqrt(np.mean((cdf-t)**2))))
