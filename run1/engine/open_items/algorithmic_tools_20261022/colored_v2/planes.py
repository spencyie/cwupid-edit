"""Independent local color-plane atmospheric chromaticity experiments.

Physical relation: a shaded constant-reflectance patch traces a line; the plane
through that line and the RGB origin contains atmospheric light. A regularized
3x3 solve combines plane normals, continuously favoring neutral when ambiguous.
This is an independently written experimental prior, not a vendor algorithm.
"""
import cv2
import numpy as np
from ..dehaze.operators import decode,encode,guided,_input,YW

# PLACEHOLDER engineering choices for functional color trials, not Adobe values.
CONFIGS={
 'neutral':(0.,.02),
 'plane_weak':(.35,.01),
 'plane_mid':(.65,.01),
 'plane_full':(1.,.01),
 'plane_regularized':(1.,.05),
 'plane_lightprior':(1.,.002),
 'plane_significant':(1.,.01,.08),
 'plane_significant_soft':(1.,.01,.12),
 'plane_significant_ridge':(1.,.05,.08),
}

def airlight(image,regularization=.01):
 h,w=image.shape[:2];k=min(1.,160/max(h,w));small=cv2.resize(image,(max(9,round(w*k)),max(9,round(h*k))),interpolation=cv2.INTER_AREA) if k<1 else image
 patches=np.lib.stride_tricks.sliding_window_view(small,(7,7),axis=(0,1))[::4,::4].reshape(-1,3,49).transpose(0,2,1)
 means=patches.mean(1);d=patches-means[:,None,:];cov=np.einsum('npi,npj->nij',d,d)/49
 values,vectors=np.linalg.eigh(cov);v=vectors[:,:,-1]
 normal=np.cross(means,v);nn=np.sum(normal*normal,axis=1);normal/=np.sqrt(nn[:,None]+1e-12)
 # A line must have reliable variation and a meaningful offset from the origin.
 linearity=(values[:,-1]-values[:,-2])/np.maximum(values[:,-1],1e-8)
 offset=nn/(nn+.003**2);variation=values[:,-1]/(values[:,-1]+.002**2)
 weight=linearity**4*offset*variation
 C=np.einsum('n,ni,nj->ij',weight,normal,normal)/(weight.sum()+1e-8)
 # Neutral ridge removes eigenvector/sign switches and makes weak evidence fade.
 target=np.ones(3);direction=np.linalg.solve(C+regularization*np.eye(3),target)
 direction=np.maximum(direction,.1);direction/=direction.max()
 eig=np.linalg.eigvalsh(C);confidence=float((eig[1]-eig[0])/(eig[1]+.01))
 return direction.astype(np.float32),{'plane_eigenvalues':eig.tolist(),'confidence':confidence,'effective_patches':float(weight.sum()),'patches':len(weight)}

def analyze(rgb,variant='plane_mid',airlight_rgb=None):
 original=_input(rgb);I=decode(original);config=CONFIGS[variant];mix,reg=config[:2]
 if airlight_rgb is None:
  estimate,info=airlight(I,reg)
  if len(config)>2:
   chroma=float(np.max(1-estimate));mix*=chroma**2/(chroma**2+config[2]**2)
  A=1-mix*(1-estimate)
 else:
  A=np.asarray(airlight_rgb,np.float32)
  if A.shape!=(3,) or not np.isfinite(A).all() or A.min()<.1 or A.max()>1:raise ValueError('airlight must be three linear values in [.1,1]')
  info={'explicit_airlight':True}
 h,w=I.shape[:2];k=min(1.,256/max(h,w));small=cv2.resize(I,(max(1,round(w*k)),max(1,round(h*k))),interpolation=cv2.INTER_AREA) if k<1 else I
 r=max(1,round(.015625*max(small.shape[:2])))
 dark=cv2.erode((small/A).min(-1),np.ones((2*r+1,)*2,np.uint8),borderType=cv2.BORDER_REFLECT_101)
 guide=small@YW;raw=np.clip(1-dark,.08,1);t=guided(guide,raw,max(2,round(.04*max(small.shape[:2]))),1e-3)
 if k<1:t=cv2.resize(t,(w,h),interpolation=cv2.INTER_LINEAR)
 t=np.clip(guided(I@YW,t,max(1,round(.0078125*max(h,w))),1e-4),.08,1)
 low=cv2.GaussianBlur(guide,(0,0),max(1.,.02*max(guide.shape)),borderType=cv2.BORDER_REFLECT_101);var=float(np.var(low,dtype=np.float64));confidence=var/(var+.01**2)
 return {'rgb':original,'linear':I,'A':A,'transmission':t,'scene_confidence':confidence,'airlight_info':info}

def apply_analysis(a,strength):
 strength=float(strength)
 if not np.isfinite(strength) or not -100<=strength<=100:raise ValueError('strength outside[-100,100]')
 if strength==0:return a['rgb'].copy()
 I,A,t=a['linear'],a['A'],a['transmission']
 if strength>0:
  u=(1-(1-strength/100)**1.5)*a['scene_confidence'];t=np.maximum(1-.98*u*(1-t),.08)
  bound=np.where(I<A,(A-I)/np.maximum(A-.03*I,1e-6),0).max(-1);t=np.maximum(t,bound)
  J=(I-A)/t[...,None]+A
 else:
  t=1-.72*(-strength/100)*(.25+.75*(1-t));J=I*t[...,None]+A*(1-t[...,None])
 out=np.clip(encode(J),0,1).astype(np.float32)
 if strength>0 and np.ptp(a['rgb'],axis=(0,1)).max()==0:return a['rgb'].copy()
 return out

def apply(rgb,strength,variant='plane_mid',airlight_rgb=None):
 return apply_analysis(analyze(rgb,variant,airlight_rgb),strength)
