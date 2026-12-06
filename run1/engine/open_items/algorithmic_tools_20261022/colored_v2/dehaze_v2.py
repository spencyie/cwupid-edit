"""Colored physical Dehaze, canonical core and explicit source-bound export.

Independent color-plane/DCP/guided math. Versions and normalized training units
are defined by TRAINING_RENDERER_MIGRATION_20261023 decisions1–4.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from . import planes
from ..resolution_v2.context import CanonicalWorkframe,rgb_input,mask_input,reflected_analysis,remove_padding

VERSION='algorithmic-dehaze/20261023-color-plane-v2'
CONFIG='plane_significant'
CONFIDENCE_NOISE=.003
# PLACEHOLDER chosen on reused development sources: ridge.01, chroma shrink.08.
# color0 is neutral; color1 uses the conservative automatic estimate. This
# separate control addresses the ambiguity between haze color and scene light.

def _strength(value):
 value=float(value)
 if not np.isfinite(value) or not -100<=value<=100:raise ValueError('strength must be finite in[-100,100]')
 return value

def _color(value):
 value=float(value)
 if not np.isfinite(value) or not 0<=value<=1:raise ValueError('color must be finite in[0,1]')
 return value

@dataclass
class Prepared:
 image:np.ndarray
 analysis:dict
 padding:tuple
 color:float

 def apply(self,strength,mask=None):
  strength=_strength(strength);m=None if mask is None else mask_input(mask,self.image.shape[:2])
  if strength==0 or (m is not None and not m.any()):return self.image.copy()
  output=remove_padding(planes.apply_analysis(self.analysis,strength),self.padding)
  if m is not None:
   w=m[...,None];blend=self.image+w*(output-self.image);output=np.where(w==0,self.image,np.where(w==1,output,blend))
  return output

 def receipt(self):
  return {'version':VERSION,'color':self.color,'airlight_linear_rgb':self.analysis['A'].tolist(),'estimate':self.analysis['airlight_info'],'analysis_padding':list(self.padding),'config':CONFIG,'scene_confidence_floor':CONFIDENCE_NOISE}

def prepare(canonical_rgb,color=1.):
 image=rgb_input(canonical_rgb);color=_color(color)
 padded,padding=reflected_analysis(image,minimum=32)
 # Reuse plane math for the candidate estimate, then independently refine the
 # transmission for the requested color mix. Every slider value uses the same
 # image analysis, avoiding strength-dependent membership/gate changes.
 estimate,info=planes.airlight(planes.decode(padded),.01)
 chroma=float(np.max(1-estimate));significance=chroma**2/(chroma**2+.08**2)
 automatic=1-significance*(1-estimate)
 A=1-color*(1-automatic)
 analysis=planes.analyze(padded,CONFIG,airlight_rgb=np.clip(A,.1,1))
 previous=analysis['scene_confidence'];variance=.01**2*previous/max(1-previous,1e-12)
 analysis['scene_confidence']=variance/(variance+CONFIDENCE_NOISE**2)
 analysis['airlight_info']={'automatic':info,'automatic_airlight_linear_rgb':automatic.tolist(),'mix':color}
 return Prepared(image.copy(),analysis,padding,color)

def process(canonical_rgb,strength,color=1.,mask=None):
 strength=_strength(strength);color=_color(color);image=rgb_input(canonical_rgb)
 if mask is not None:mask_input(mask,image.shape[:2])
 if strength==0:return np.asarray(canonical_rgb).copy()
 return prepare(image,color).apply(strength,mask)

def apply(rgb_float01,strength,color=1.,mask=None,context=None,reconstruction='residual'):
 image=rgb_input(rgb_float01);strength=_strength(strength);color=_color(color)
 weight=None if mask is None else mask_input(mask,image.shape[:2])
 if context is not None:context.assert_view(image)
 if strength==0:return np.asarray(rgb_float01).copy()
 frame=CanonicalWorkframe.from_source(image) if context is None else context
 edited=process(frame.canonical_rgb,strength,color)
 return frame.export(edited,image.shape[:2],reconstruction=reconstruction,mask=weight)
