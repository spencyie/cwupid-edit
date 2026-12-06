"""Visualize already-completed development tomography; does not change inference."""
import sys,json
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2])]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.color import xyz2lab
from range_v4.normalization import M50
from common import SSD
import range_chart as rc
z=np.load(SSD/'range_v4/tomography_identity.npz');v=z['valid']&(z['error']<.01)&np.isfinite(z['coords']).all(-1)
src=rc.read_patches(z['source']);lin=np.where(src>.04045,((src+.055)/1.055)**2.4,src/12.92);naive=(xyz2lab(lin@M50.T,illuminant='D50')+[0,128,128])/[100,256,256]
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for i,ax in enumerate(axes):
 ax.scatter(z['coords'][v,i],naive[v,i],s=2,c='#aaaaaa',alpha=.35,label='Ordinary Lab')
 ax.scatter(z['coords'][v,i],z['predicted'][v,i],s=2,c='#176c96',alpha=.45,label='Recovered transform')
 ax.plot([0,1],[0,1],color='#222222',lw=.7);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Lightroom recovered coordinate',ylabel='Predicted coordinate',title=['L','a','b'][i]);ax.set_aspect('equal')
axes[0].legend(markerscale=3,loc='upper left',fontsize=8)
fig.suptitle('Identity-normalization chart: fixed upstream transform, 4,775 usable patches')
fig.savefig(SSD/'range_v4/identity_coordinate_check.png',dpi=140)
