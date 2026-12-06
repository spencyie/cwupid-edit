"""Lightroom colour-range working-space normalization, reconstructed from probes.

RGB is converted to linear ProPhoto without sRGB gamut clipping, then the ACR3
base tone is undone while preserving hue. Preview RGB limits, Lab limits, and
a 32-bin CDF smoothed four times define the image-dependent colour coordinates.
"""
import numpy as np
from PIL import Image
from skimage.color import xyz2lab
from range_v4.tone import inverse_tone
from range_v4.normalization_initial import equalisation_curve
M50=np.array([[.4360747,.3850649,.1430804],[.2225045,.7168786,.0606169],[.0139322,.0971045,.7141733]])
MS=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
MP3=np.array([[.4865709,.2656677,.1982173],[.2289746,.6917385,.0792869],[0,.0451134,1.0439444]])
MPRO=np.array([[.7976749,.1351917,.0313534],[.2880402,.7118741,.0000857],[0,0,.82521]])

def working_rgb(rgb,colour_space='srgb'):
    x=np.asarray(rgb,dtype=np.float64)/255
    lin=np.where(x>.04045,((x+.055)/1.055)**2.4,x/12.92)
    if colour_space=='srgb':matrix=M50
    elif colour_space=='display_p3':matrix=M50@np.linalg.inv(MS)@MP3
    else:raise ValueError('Supported input profiles: sRGB and Display P3')
    return inverse_tone(lin@matrix.T@np.linalg.inv(MPRO).T)

def thumbnail(rgb,max_side=192,method='BILINEAR'):
    im=Image.fromarray(np.asarray(rgb,np.uint8));factor=min(1,max_side/max(im.size));size=tuple(max(1,round(v*factor)) for v in im.size)
    return np.asarray(im.resize(size,getattr(Image.Resampling,method)))

def normalised_lab(rgb,stats_width=192,rgb_stretch='prophoto',clip_fraction=0,*,colour_space='srgb',statistics_rgb=None,method='BILINEAR'):
    # stats_width is retained as a config key but now means maximum side.
    if rgb_stretch!='prophoto':raise ValueError('The recovered working space is linear ProPhoto')
    small=thumbnail(rgb,stats_width,method) if statistics_rgb is None else np.asarray(statistics_rgb)
    full=working_rgb(rgb,colour_space);sm=working_rgb(small,colour_space)
    pct=[clip_fraction*100,100-clip_fraction*100]
    lo,hi=np.percentile(sm,pct,axis=(0,1));span=np.maximum(hi-lo,1e-8)
    full=np.clip((full-lo)/span,0,1);sm=np.clip((sm-lo)/span,0,1)
    full=xyz2lab(full@MPRO.T,illuminant='D50');sm=xyz2lab(sm@MPRO.T,illuminant='D50')
    lo,hi=np.percentile(sm,pct,axis=(0,1));span=np.maximum(hi-lo,1e-6)
    full=np.clip((full-lo)/span,0,1);sm=np.clip((sm-lo)/span,0,1)
    full[...,0]=np.interp(full[...,0],*equalisation_curve(sm[...,0]))
    return full
