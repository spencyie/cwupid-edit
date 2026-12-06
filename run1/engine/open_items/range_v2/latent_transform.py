import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.optimize import least_squares
from skimage.color import xyz2lab
import range_chart as rc
z=np.load(Path(__file__).parent/'latent_chart.npz');v=(z['error']<.003)&(abs(z['constraint'])<.005)&(z['width']>.57)&(z['width']<.62)
ids=z['ids'][v][::3];target=z['coords'][v][::3];rgb=np.r_[rc.grid_colours(),np.array(list(rc.PROBES.values()))][ids]/255
M=np.array([[.4360747,.3850649,.1430804],[.2225045,.7168786,.0606169],[.0139322,.0971045,.7141733]])
for name,m in [('srgb',M),('prophoto',np.array([[.7976749,.1351917,.0313534],[.2880402,.7118741,.0000857],[0,0,.82521]])),('identity',np.eye(3))]:
 for gamma in [1,1.8,2.2,3]:
  lab=xyz2lab(rgb**gamma@m.T,illuminant='D50');ps=[np.linalg.lstsq(np.c_[lab[:,i],np.ones(len(rgb))],target[:,i],rcond=None)[0] for i in range(3)];pred=np.stack([lab[:,i]*ps[i][0]+ps[i][1] for i in range(3)],-1)
  print(name,gamma,np.sqrt(np.mean((pred-target)**2,axis=0)))
# Fit common physically structured RGB->XYZ matrix, gamma, Lab exponent, two scales and offsets.
def pred(p):
 xyz=rgb**np.exp(p[9])@p[:9].reshape(3,3).T
 f=np.maximum(xyz,1e-8)**np.exp(p[10]);ab=np.c_[f[:,0]-f[:,1],f[:,1]-f[:,2]]
 return ab*np.exp(p[11:13])+p[13:15]
p0=np.r_[(M/np.array([.96422,1,.82521])[:,None]).ravel(),np.log(2.2),np.log(1/3),np.log([2,1]),[.5,.5]]
fit=least_squares(lambda p:(pred(p)-target[:,1:]).ravel(),p0,max_nfev=200,bounds=([0]*9+[0,-2,-2,-2,0,0],[2]*9+[1.6,0,4,4,1,1]))
print('free matrix rmse',np.sqrt(np.mean(fit.fun**2)),fit.x.tolist())
(Path(__file__).parent/'latent_transform_fit.json').write_text(json.dumps({'p':fit.x.tolist(),'rmse':float(np.sqrt(np.mean(fit.fun**2)))},indent=2))
