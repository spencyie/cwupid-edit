"""Development normalization: robust preview statistics and a smoothed luminance CDF.

The 32-bin curve and four (1/4,1/2,1/4) smoothing passes were identified in
Lightroom 15.6 and checked using exported RangeMaskMapInfo on old probes.
Source-domain conversion and preview sampling still require qualification.
"""
import numpy as np
from PIL import Image
from skimage.color import xyz2lab

M50=np.array([[.4360747,.3850649,.1430804],[.2225045,.7168786,.0606169],[.0139322,.0971045,.7141733]])
MPRO=np.array([[.7976749,.1351917,.0313534],[.2880402,.7118741,.0000857],[0,0,.82521]])

def equalisation_curve(L):
    v=np.clip(np.asarray(L).ravel(),0,1)
    # The native histogram excludes exactly one; endpoints are fixed separately.
    h,_=np.histogram(v[v<1],32,range=(0,1))
    cdf=np.cumsum(h)/max(len(v)-1,1)
    knots=np.r_[0,(np.arange(32)+.5)/32,1]
    values=np.r_[0,cdf,1]
    grid=np.linspace(0,1,33)
    for _ in range(4):
        y=np.interp(grid,knots,values)
        y[1:-1]=.25*y[:-2]+.5*y[1:-1]+.25*y[2:]
        y[[0,-1]]=[0,1]
        knots,values=grid,y
    return knots,np.clip(values,0,1)

def normalised_lab(rgb,stats_width=192,rgb_stretch=False,clip_fraction=1/4096):
    im=Image.fromarray(np.asarray(rgb,np.uint8));w=min(im.width,stats_width)
    small=np.asarray(im.resize((w,max(1,round(w*im.height/im.width))),Image.Resampling.LANCZOS))
    full=np.asarray(rgb,dtype=float)/255;sm=small.astype(float)/255
    def linear(x):return np.where(x>.04045,((x+.055)/1.055)**2.4,x/12.92)
    full=linear(full)@M50.T;sm=linear(sm)@M50.T
    pct=[clip_fraction*100,100-clip_fraction*100]
    if rgb_stretch:
        matrix=MPRO if rgb_stretch=='prophoto' else M50
        full=full@np.linalg.inv(matrix).T;sm=sm@np.linalg.inv(matrix).T
        lo,hi=np.percentile(sm,pct,axis=(0,1));span=np.maximum(hi-lo,1e-8)
        full=np.clip((full-lo)/span,0,1)@matrix.T;sm=np.clip((sm-lo)/span,0,1)@matrix.T
    full=xyz2lab(full,illuminant='D50');sm=xyz2lab(sm,illuminant='D50')
    lo,hi=np.percentile(sm,pct,axis=(0,1));span=np.maximum(hi-lo,1e-6)
    full=np.clip((full-lo)/span,0,1);sm=np.clip((sm-lo)/span,0,1)
    full[...,0]=np.interp(full[...,0],*equalisation_curve(sm[...,0]))
    return full
