"""Public source-only quadrilateral warp; independent of native recipe geometry."""
import math
import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import rgb_input,pixel_sha256

VERSION='public-source-quad/20261023-v5'
IDENTITY=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]
# PLACEHOLDER: explicit engineering conditioning limit; no owner spec supplies
# a numeric limit. It guards the normalized double solve, not outcome quality.
MAX_CONDITION=1e10
ROUNDING=64*np.finfo(np.float64).eps
BAND_PIXELS=2**18  # Memory bound only; no change to per-pixel mathematics.


class GeometryInvalid(ValueError):
 def __init__(self,code,message):self.code=code;super().__init__(code+': '+message)


class GeometryUnsupported(GeometryInvalid):pass


def normalize_quad(value):
 if not isinstance(value,(list,tuple)) or len(value)!=4:raise GeometryInvalid('quad_shape','four ordered source corners required')
 result=[]
 for point in value:
  if not isinstance(point,(list,tuple)) or len(point)!=2:raise GeometryInvalid('quad_shape','each corner needs x,y')
  row=[]
  for number in point:
   if type(number) not in (int,float) or not math.isfinite(number) or not 0<=number<=1:raise GeometryInvalid('quad_coordinate','finite source coordinates in[0,1] required')
   row.append(float(number))
  result.append(row)
 p=np.asarray(result,np.float64);edges=np.roll(p,-1,axis=0)-p
 cross=edges[:,0]*np.roll(edges,-1,axis=0)[:,1]-edges[:,1]*np.roll(edges,-1,axis=0)[:,0]
 if np.all(cross < -ROUNDING):raise GeometryUnsupported('reflection_unsupported','quad winding must preserve source orientation')
 if not np.all(cross > ROUNDING):raise GeometryInvalid('quad_convexity','ordered corners must be strictly convex and nondegenerate')
 return result


def mapping(quad):
 quad=normalize_quad(quad);a=[];b=[]
 for (x,y),(u,v) in zip(IDENTITY,quad):
  a.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
 a=np.asarray(a,np.float64);condition=float(np.linalg.cond(a))
 if not math.isfinite(condition) or condition>MAX_CONDITION:raise GeometryInvalid('quad_condition','normalized projective solve exceeds declared condition limit')
 try:h=np.r_[np.linalg.solve(a,np.asarray(b,np.float64)),1.].reshape(3,3)
 except np.linalg.LinAlgError as error:raise GeometryInvalid('quad_singular','projective mapping is singular') from error
 denominators=np.asarray([h[2]@[x,y,1] for x,y in IDENTITY])
 if not np.isfinite(h).all() or np.min(denominators)<=ROUNDING:raise GeometryInvalid('quad_pole','projective pole touches output canvas')
 return quad,h,condition


def warp_rgb(source,quad):
 source=rgb_input(source);quad,h,condition=mapping(quad);height,width=source.shape[:2]
 identity=quad==IDENTITY
 if identity:output=source.copy()
 else:
  output=np.empty_like(source);x=(np.arange(width,dtype=np.float64)+.5)/width
  band=max(1,BAND_PIXELS//width)
  for start in range(0,height,band):
   stop=min(height,start+band);y=(np.arange(start,stop,dtype=np.float64)[:,None]+.5)/height
   denominator=h[2,0]*x+h[2,1]*y+h[2,2]
   u=(h[0,0]*x+h[0,1]*y+h[0,2])/denominator;v=(h[1,0]*x+h[1,1]*y+h[1,2])/denominator
   tolerance=8*np.finfo(np.float64).eps*condition
   if not np.isfinite(u).all() or not np.isfinite(v).all() or min(float(u.min()),float(v.min())) < -tolerance or max(float(u.max()),float(v.max())) > 1+tolerance:
    raise GeometryInvalid('quad_sampling','mapping left the declared source')
   # Pixel-center bilinear interpolation in encoded RGB. Clamp source indices,
   # so every contributing sample comes from an existing input pixel.
   sx=np.clip(u,0,1)*width-.5;sy=np.clip(v,0,1)*height-.5
   ix=np.floor(sx).astype(np.int64);iy=np.floor(sy).astype(np.int64)
   fx=(sx-ix)[...,None];fy=(sy-iy)[...,None]
   x0=np.clip(ix,0,width-1);x1=np.clip(ix+1,0,width-1);y0=np.clip(iy,0,height-1);y1=np.clip(iy+1,0,height-1)
   top=source[y0,x0]*(1-fx)+source[y0,x1]*fx;bottom=source[y1,x0]*(1-fx)+source[y1,x1]*fx
   output[start:stop]=top*(1-fy)+bottom*fy
 if not np.isfinite(output).all() or output.min()<0 or output.max()>1:raise GeometryInvalid('quad_output','invalid warped RGB')
 receipt={'version':VERSION,'quad':quad,'identity_exact':identity,'original_source_sha256_float32':pixel_sha256(source),
  'transformed_source_sha256_float32':pixel_sha256(output),'original_shape':list(source.shape[:2]),'transformed_shape':list(output.shape[:2]),
  'mapping':{'direction':'normalized output edge coordinates to normalized original source edge coordinates','derived_matrix':h.tolist()},
  'condition':condition,'condition_limit':MAX_CONDITION,'sampling':'float64 source-coordinate solve; pixel-center encoded-RGB bilinear; clamped indices of existing source pixels',
  'canvas':'same native dimensions/aspect; no target-derived resize','reflection_supported':False,'out_of_input_synthesis':False,
  'native_geometry_payload':False,'memory_band_pixels':BAND_PIXELS}
 receipt['mapping_sha256']=digest(receipt['mapping']);digest(receipt)
 return output,receipt
