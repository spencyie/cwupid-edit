"""Policy-expressible source-coordinate masks; no hidden raster payloads.

JOINT_TARGET_FIT_PROTOCOL_20261023 §§2,4: geometry/payload limits are engineering
PLACEHOLDER choices, shared by actual policy execution and the inverse fitter.
"""
import copy
import cv2
import numpy as np
from action_units_v2.contract import canonical,digest,number
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256

VERSION='policy-mask-geometry/20261023-v3'
MAX_MASKS=16
MAX_POINTS=1024
MAX_CALLS=128
MAX_PROGRAM_BYTES=32768
MAX_DEPTH=4
KINDS=('linear','radial','brush','polygon','luminance','color','combine')

def _point(value,name='point'):
 if not isinstance(value,(list,tuple)) or len(value)!=2:raise ValueError(name+' needs two coordinates')
 return [number(v,-2,3,name) for v in value]

def validate(spec,depth=0):
 if depth>MAX_DEPTH or not isinstance(spec,dict):raise ValueError('mask geometry depth/object invalid')
 kind=spec.get('kind')
 if kind not in KINDS:raise ValueError('mask kind has no policy implementation')
 out={'kind':kind};allowed={'kind','invert','opacity'}
 if 'invert' in spec:
  if type(spec['invert']) is not bool:raise ValueError('mask invert must be boolean')
  out['invert']=spec['invert']
 if 'opacity' in spec:out['opacity']=number(spec['opacity'],0,1,'mask opacity')
 if kind=='linear':
  allowed|={'zero','full'};out.update(zero=_point(spec['zero']),full=_point(spec['full']))
 elif kind=='radial':
  allowed|={'center','radius','angle','feather'};out['center']=_point(spec['center'])
  radius=spec['radius']
  if not isinstance(radius,(list,tuple)) or len(radius)!=2:raise ValueError('radial radius needs two axes')
  out['radius']=[number(v,.0001,4,'radius') for v in radius]
  out['angle']=number(spec.get('angle',0),-180,180,'angle');out['feather']=number(spec.get('feather',.5),0,1,'feather')
 elif kind=='polygon':
  allowed|={'points','feather'}
  if not isinstance(spec.get('points'),list) or not 3<=len(spec['points'])<=MAX_POINTS:raise ValueError('polygon needs3..1024 points')
  out['points']=[_point(p) for p in spec['points']];out['feather']=number(spec.get('feather',0),0,.25,'feather')
 elif kind=='brush':
  allowed|={'dabs'}
  if not isinstance(spec.get('dabs'),list) or not 1<=len(spec['dabs'])<=MAX_POINTS:raise ValueError('brush needs1..1024 dabs')
  out['dabs']=[]
  for dab in spec['dabs']:
   if not isinstance(dab,dict) or set(dab)-{'point','radius','opacity','hardness','erase'}:raise ValueError('invalid brush dab')
   if 'erase' in dab and type(dab['erase']) is not bool:raise ValueError('erase must be boolean')
   out['dabs'].append({'point':_point(dab['point']),'radius':number(dab['radius'],.0001,2,'radius'),'opacity':number(dab.get('opacity',1),0,1,'dab opacity'),'hardness':number(dab.get('hardness',.5),0,1,'hardness'),'erase':dab.get('erase',False)})
 elif kind=='luminance':
  allowed|={'range'};values=spec.get('range')
  if not isinstance(values,list) or len(values)!=4:raise ValueError('luminance range needs four ordered values')
  out['range']=[number(v,0,1,'luminance') for v in values]
  if out['range']!=sorted(out['range']):raise ValueError('luminance range must be ordered')
 elif kind=='color':
  allowed|={'point','rgb','radius','softness'}
  if ('point' in spec)==('rgb' in spec):raise ValueError('color mask requires one source point or explicit RGB')
  if 'point' in spec:out['point']=[number(v,0,1,'source point') for v in _point(spec['point'])]
  else:
   if not isinstance(spec['rgb'],list) or len(spec['rgb'])!=3:raise ValueError('color RGB needs three values')
   out['rgb']=[number(v,0,1,'color RGB') for v in spec['rgb']]
  out['radius']=number(spec.get('radius',20),.01,150,'Lab radius');out['softness']=number(spec.get('softness',.5),0,1,'softness')
 elif kind=='combine':
  allowed|={'components'};components=spec.get('components')
  if not isinstance(components,list) or not 1<=len(components)<=MAX_MASKS:raise ValueError('invalid mask components')
  out['components']=[]
  for c in components:
   if not isinstance(c,dict) or set(c)!={'mode','spec'} or c['mode'] not in {'add','subtract','intersect'}:raise ValueError('invalid mask combination')
   out['components'].append({'mode':c['mode'],'spec':validate(c['spec'],depth+1)})
 if set(spec)-allowed:raise ValueError('unknown mask fields: '+str(sorted(set(spec)-allowed)))
 return out

def point_count(spec):
 kind=spec['kind']
 if kind=='polygon':return len(spec['points'])
 if kind=='brush':return len(spec['dabs'])
 if kind=='combine':return sum(point_count(c['spec']) for c in spec['components'])
 return 2 if kind in {'linear','radial'} else 1

def definitions(calls):
 if not isinstance(calls,(list,tuple)) or len(calls)>MAX_CALLS or len(canonical(calls))>MAX_PROGRAM_BYTES:raise ValueError('policy program exceeds action/payload bound')
 masks={};body=[];started=False
 for call in calls:
  if not isinstance(call,dict) or set(call)!={'op','params'} or not isinstance(call['op'],str) or not isinstance(call['params'],dict):raise ValueError('calls need exactly string op and object params')
  if call['op']=='mask':
   if started:raise ValueError('mask definitions must precede edit calls')
   p=call['params'];name=p.get('name')
   if set(p)!={'name','spec'} or not isinstance(name,str) or not name or len(name)>64 or name in masks:raise ValueError('mask needs unique nonempty name and geometry')
   masks[name]=validate(p['spec'])
  else:started=True;body.append(copy.deepcopy(call))
 if len(masks)>MAX_MASKS or sum(point_count(s) for s in masks.values())>MAX_POINTS:raise ValueError('policy mask/point bound exceeded')
 return masks,body

def rasterize(spec,shape,source_rgb=None):
 """Rasterize an already-validated spec; coordinates refer to original source."""
 H,W=map(int,shape);kind=spec['kind']
 if kind in {'linear','radial','brush'}:
  yy,xx=np.mgrid[:H,:W].astype(np.float32);xx+=.5;yy+=.5
 if kind=='linear':
  zx,zy=spec['zero'];fx,fy=spec['full'];dx=(fx-zx)*W;dy=(fy-zy)*H;n=dx*dx+dy*dy
  t=np.zeros((H,W),np.float32) if n<1e-12 else np.clip(((xx-zx*W)*dx+(yy-zy*H)*dy)/n,0,1)
  mask=t*t*(3-2*t)
 elif kind=='radial':
  cx,cy=spec['center'];rx,ry=spec['radius'];a=np.deg2rad(spec['angle']);x=xx-cx*W;y=yy-cy*H
  rho=np.hypot((x*np.cos(a)+y*np.sin(a))/(rx*W),(-x*np.sin(a)+y*np.cos(a))/(ry*H));f=spec['feather']
  mask=(rho<=1).astype(np.float32) if f==0 else np.clip((1-rho)/max(f,1e-6),0,1);mask=mask*mask*(3-2*mask)
 elif kind=='polygon':
  mask=np.zeros((H,W),np.float32);points=np.rint(np.asarray(spec['points'])*[W,H]-.5).astype(np.int32)
  cv2.fillPoly(mask,[points],1)
  if spec['feather']>0:mask=cv2.GaussianBlur(mask,(0,0),max(.01,spec['feather']*max(H,W)),borderType=cv2.BORDER_CONSTANT)
 elif kind=='brush':
  mask=np.zeros((H,W),np.float32)
  for d in spec['dabs']:
   cx,cy=d['point'];cx*=W;cy*=H;r=d['radius']*max(H,W)
   x0=max(0,int(np.floor(cx-r)));x1=min(W,int(np.ceil(cx+r)));y0=max(0,int(np.floor(cy-r)));y1=min(H,int(np.ceil(cy+r)))
   if x0>=x1 or y0>=y1:continue
   rho=np.hypot(xx[y0:y1,x0:x1]-cx,yy[y0:y1,x0:x1]-cy)/r;hard=d['hardness']
   weight=(rho<=1).astype(np.float32) if hard==1 else np.clip((1-rho)/max(1-hard,1e-6),0,1);weight=weight*weight*(3-2*weight)*d['opacity']
   patch=mask[y0:y1,x0:x1];mask[y0:y1,x0:x1]=patch*(1-weight) if d['erase'] else patch+weight*(1-patch)
 elif kind in {'luminance','color'}:
  if source_rgb is None or source_rgb.shape[:2]!=(H,W):raise ValueError('range masks require actual source at target geometry')
  lab=cv2.cvtColor(np.asarray(source_rgb,np.float32),cv2.COLOR_RGB2LAB)
  if kind=='luminance':
   a,b,c,d=spec['range'];x=lab[...,0]/100
   lo=(x>=a).astype(np.float32) if a==b else np.clip((x-a)/(b-a),0,1)
   hi=(x<=d).astype(np.float32) if c==d else np.clip((d-x)/(d-c),0,1);mask=np.minimum(lo,hi)
  else:
   if 'point' in spec:
    x,y=spec['point'];color=source_rgb[min(H-1,round(y*(H-1))),min(W-1,round(x*(W-1)))]
   else:color=np.asarray(spec['rgb'],np.float32)
   center=cv2.cvtColor(np.asarray(color,np.float32).reshape(1,1,3),cv2.COLOR_RGB2LAB)[0,0]
   distance=np.linalg.norm(lab-center,axis=-1);r=spec['radius'];soft=spec['softness']
   mask=(distance<=r).astype(np.float32) if soft==0 else np.clip((r-distance)/max(r*soft,1e-6),0,1)
 elif kind=='combine':
  mask=None
  for c in spec['components']:
   value=rasterize(c['spec'],shape,source_rgb)
   if mask is None:mask=value if c['mode']!='subtract' else 1-value
   elif c['mode']=='add':mask=1-(1-mask)*(1-value)
   elif c['mode']=='subtract':mask*=1-value
   else:mask*=value
 if spec.get('invert',False):mask=1-mask
 return np.asarray(np.clip(mask*spec.get('opacity',1),0,1),np.float32)

class MaskRegistry:
 """Canonical masks are reductions of explicit native source geometry."""
 def __init__(self,frame,specs):
  self.frame=frame;self.specs={name:validate(s) for name,s in specs.items()};self._canonical={};self.receipts={}
 def native(self,name,shape=None):
  if name not in self.specs:raise ValueError('unresolved policy mask')
  mask=rasterize(self.specs[name],self.frame.source_rgb.shape[:2],self.frame.source_rgb)
  if shape is not None and tuple(shape)!=mask.shape:mask=cv2.resize(mask,(int(shape[1]),int(shape[0])),interpolation=cv2.INTER_AREA if max(shape)<max(mask.shape) else cv2.INTER_LINEAR)
  return np.asarray(np.clip(mask,0,1),np.float32)
 def canonical(self,name):
  if name not in self._canonical:
   native=self.native(name);shape=self.frame.canonical_rgb.shape[:2]
   method=cv2.INTER_AREA if max(shape)<max(native.shape) else cv2.INTER_LINEAR
   mask=cv2.resize(native,(shape[1],shape[0]),interpolation=method) if native.shape!=shape else native.copy()
   # INTER_AREA can overshoot unity by one float32 ulp on noninteger ratios.
   # Match MaskBinding.from_native exactly before either blend or hashing.
   mask=np.asarray(np.clip(mask,0,1),np.float32);mask.setflags(write=False)
   self._canonical[name]=mask
   self.receipts[name]={'mask_version':VERSION,'spec_sha256':digest(self.specs[name]),'canonical_mask_sha256':pixel_sha256(mask),'native_mask_sha256':pixel_sha256(native),'native_shape':list(native.shape),'canonical_shape':list(mask.shape),'source_sha256':self.frame.source_sha256,'definition':self.specs[name]}
  return self._canonical[name]
 def receipt(self):
  for name in self.specs:self.canonical(name)
  return copy.deepcopy(self.receipts)
