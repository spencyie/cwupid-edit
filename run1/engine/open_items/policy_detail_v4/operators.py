"""Actionable filtering of existing pixels, with explicit independent units.

No model, inpainting, generated scene content, or native-raster action is used.
Sources and limits are documented in README.md. Values are our policy controls,
not a claim of equivalence to Lightroom slider magnitudes.
"""
import cv2
import numpy as np
from action_units_v2.contract import number
from algorithmic_tools_20261022.resolution_v2.context import rgb_input,mask_input

VERSION='policy-detail-primitives/20261024-v5-original-nr-controls'
OPS=('nr_luminance','nr_colour','sharpen','blur','grain')
DEFAULTS={'LuminanceSmoothing':0,'ColorNoiseReduction':0,'LuminanceNoiseReductionDetail':50,'LuminanceNoiseReductionContrast':0,'ColorNoiseReductionDetail':50,'ColorNoiseReductionSmoothness':50,'Sharpness':0,'SharpenRadius':1,'SharpenDetail':25,'SharpenEdgeMasking':0,
          'GrainAmount':0,'GrainSize':25,'GrainFrequency':50,'GrainSeed':0,'radius':0,'shape':'gaussian','boost':0}

def _lab_delta(x,before,after):
 old=cv2.cvtColor(before,cv2.COLOR_LAB2RGB);new=cv2.cvtColor(after,cv2.COLOR_LAB2RGB)
 return np.asarray(np.clip(x+(new-old),0,1),np.float32)

def _blur_linear(x,radius,shape,boost,selection):
 # radius is expressed in pixels on a 512-long-edge frame. Native execution
 # scales its optical footprint; projection separately pins the preview.
 if radius==0:return x.copy()
 linear=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4).astype(np.float32)
 if boost:
  light=linear.max(axis=-1);t=np.clip((light-.6)/.4,0,1);t=t*t*(3-2*t)
  linear*=1+3*boost*t[...,None]
 if shape=='gaussian':
  def filt(a):return cv2.GaussianBlur(a,(0,0),max(radius,.001),borderType=cv2.BORDER_REFLECT_101)
 elif shape=='disk':
  extent=max(1,int(np.ceil(radius+.5)));yy,xx=np.mgrid[-extent:extent+1,-extent:extent+1]
  kernel=np.clip(radius+.5-np.hypot(xx,yy),0,1).astype(np.float32);kernel/=kernel.sum()
  def filt(a):return cv2.filter2D(a,-1,kernel,borderType=cv2.BORDER_REFLECT_101)
 else:raise ValueError('unsupported independent blur kernel')
 if selection is None:out=filt(linear)
 else:
  # Normalized convolution excludes protected foreground colors from the
  # background filter. Selection chooses samples; output opacity is applied
  # once by the common layer executor, outside this unmasked operator.
  weight=mask_input(selection,x.shape[:2]);denominator=filt(weight)
  out=filt(linear*weight[...,None])/np.maximum(denominator[...,None],1e-7)
  out=np.where((denominator>1e-7)[...,None],out,linear)
 out=np.clip(out,0,1)
 return np.asarray(np.where(out<=.0031308,12.92*out,1.055*out**(1/2.4)-.055),np.float32)

def apply(x,op,params,*,selection=None,native=False):
 x=rgb_input(x);p={**DEFAULTS,**params};p.pop('target',None)
 if op not in OPS:raise ValueError('unknown independent detail primitive')
 if op=='blur':
  radius=number(p['radius'],0,32,'canonical blur radius')
  shape=p['shape']
  if not isinstance(shape,str) or shape not in {'gaussian','disk'}:raise ValueError('invalid blur kernel')
  boost=number(p['boost'],0,1,'blur light boost')
  return _blur_linear(x,radius*max(x.shape[:2])/512,shape,boost,selection)
 key={'nr_luminance':'LuminanceSmoothing','nr_colour':'ColorNoiseReduction','sharpen':'Sharpness','grain':'GrainAmount'}[op]
 value=number(p[key],0,150 if op=='sharpen' else 100,key)
 if value==0:return x.copy()
 lab=cv2.cvtColor(np.ascontiguousarray(x),cv2.COLOR_RGB2LAB);changed=lab.copy()
 if op=='nr_luminance':
  # Core 18.2: native slider positions are represented directly, with explicitly
  # independent filtering semantics. Higher detail protects fine luminance
  # differences; contrast protects larger local differences from smoothing.
  detail=number(p['LuminanceNoiseReductionDetail'],0,100,'luminance NR detail')
  contrast=number(p['LuminanceNoiseReductionContrast'],0,100,'luminance NR contrast')
  smooth=cv2.bilateralFilter(np.ascontiguousarray(lab[...,0]),7,12.*2**((50-detail)/25),2.,borderType=cv2.BORDER_REFLECT_101)
  if contrast:
   delta=smooth-lab[...,0];protection=np.exp(-np.abs(delta)*(contrast/100)/2.)
   smooth=lab[...,0]+protection*delta
  changed[...,0]+=np.float32(value/100)*(smooth-lab[...,0])
 elif op=='nr_colour':
  detail=number(p['ColorNoiseReductionDetail'],0,100,'colour NR detail')
  smoothness=number(p['ColorNoiseReductionSmoothness'],0,100,'colour NR smoothness')
  smooth=cv2.bilateralFilter(lab,7,22.*2**((50-detail)/25),1.+smoothness/50,borderType=cv2.BORDER_REFLECT_101)
  changed[...,1:]+=np.float32(value/100)*(smooth[...,1:]-lab[...,1:])
 elif op=='sharpen':
  radius=number(p['SharpenRadius'],.5,3,'sharpen radius');detail=number(p['SharpenDetail'],0,100,'sharpen detail');masking=number(p['SharpenEdgeMasking'],0,100,'sharpen edge masking')
  plane=np.ascontiguousarray(lab[...,0]);smooth=cv2.GaussianBlur(plane,(0,0),radius,borderType=cv2.BORDER_REFLECT_101)
  threshold=.5+detail*.095;effect=2*(value/100)*threshold*np.tanh((plane-smooth)/threshold)
  if masking:
   gradient=np.hypot(cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3))/8
   cutoff=masking*.04;effect*=np.clip((gradient-cutoff)/(cutoff+.05),0,1)
  changed[...,0]+=effect
 else:
  size=number(p['GrainSize'],0,100,'grain size');frequency=number(p['GrainFrequency'],0,100,'grain frequency');seed=number(p['GrainSeed'],0,2147483647,'grain seed')
  if seed!=int(seed):raise ValueError('grain seed must be an integer')
  noise=np.random.default_rng(int(seed)).standard_normal(x.shape[:2],dtype=np.float32)
  sigma=.15+size*.018;coarse=cv2.GaussianBlur(noise,(0,0),sigma,borderType=cv2.BORDER_REFLECT_101)
  field=(frequency/100)*noise+(1-frequency/100)*coarse
  field-=field.mean();field/=max(float(field.std()),1e-7)
  luminance=np.clip(lab[...,0]/100,0,1);amplitude=4*(value/100)*(.3+.7*np.sin(np.pi*luminance))
  changed[...,0]+=field*amplitude
 return _lab_delta(x,lab,changed)

def receipt(op,params,*,native=False):
 return {'version':VERSION,'tool':op,'parameters':dict(params),'domain':'original pixels filtered algorithmically; independent policy units',
         'native':bool(native),'preview':'actual canonical filtering; never an identity surrogate',
         'detail_scale':'NR/sharpen/grain fixed pixel footprint at each actual grid; blur radius scales with frame long edge',
         'limitations':['blur uses finite explicit mask layers; no automatic depth, hidden mask or unknown occluded content','procedural grain is deterministic for source grid and seed; does not reproduce native random realization']}
