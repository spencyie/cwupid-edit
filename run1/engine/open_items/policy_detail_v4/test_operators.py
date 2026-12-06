import cv2
import numpy as np
import pytest
from .operators import apply

def test_all_detail_amounts_have_exact_zero_and_finite_real_effect():
 rng=np.random.default_rng(7);x=np.clip(.5+rng.normal(0,.04,(64,96,3)),0,1).astype(np.float32)
 for op,key in [('nr_luminance','LuminanceSmoothing'),('nr_colour','ColorNoiseReduction'),('sharpen','Sharpness'),('grain','GrainAmount'),('blur','radius')]:
  assert np.array_equal(x,apply(x,op,{key:0}))
  params={key:70 if op!='blur' else 4}
  a=apply(x,op,params);b=apply(x,op,params)
  assert np.array_equal(a,b) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1 and not np.array_equal(a,x)

def test_luminance_and_color_noise_are_actually_reduced():
 rng=np.random.default_rng(8);truth=np.full((96,128,3),.5,np.float32)
 noise=rng.normal(0,.03,truth.shape[:2]).astype(np.float32);luma=np.clip(truth+noise[...,None],0,1)
 output=apply(luma,'nr_luminance',{'LuminanceSmoothing':100})
 assert np.mean((output-truth)**2)<.35*np.mean((luma-truth)**2)
 chroma=np.clip(truth+rng.normal(0,.02,truth.shape).astype(np.float32),0,1)
 before=cv2.cvtColor(chroma,cv2.COLOR_RGB2LAB);after=cv2.cvtColor(apply(chroma,'nr_colour',{'ColorNoiseReduction':100}),cv2.COLOR_RGB2LAB)
 assert np.var(after[...,1:])<.5*np.var(before[...,1:])

def test_original_nr_subcontrols_have_real_deterministic_effects():
 rng=np.random.default_rng(18);x=np.clip(.5+rng.normal(0,.08,(64,96,3)),0,1).astype(np.float32)
 for op,amount,keys in [('nr_luminance','LuminanceSmoothing',['LuminanceNoiseReductionDetail','LuminanceNoiseReductionContrast']),
                       ('nr_colour','ColorNoiseReduction',['ColorNoiseReductionDetail','ColorNoiseReductionSmoothness'])]:
  for key in keys:
   low=apply(x,op,{amount:80,key:0});high=apply(x,op,{amount:80,key:100})
   assert np.isfinite(high).all() and not np.array_equal(low,high)
   assert np.array_equal(high,apply(x,op,{amount:80,key:100}))

def test_blur_normalized_region_excludes_protected_foreground_colors():
 x=np.zeros((64,128,3),np.float32);x[:,:64,0]=1;x[:,64:,2]=1
 mask=np.zeros(x.shape[:2],np.float32);mask[:,64:]=1
 output=apply(x,'blur',{'radius':16},selection=mask)
 assert output[:,64:,0].max()<1e-5 and output[:,64:,2].min()>.999
 plain=apply(x,'blur',{'radius':16});assert plain[:,64:68,0].mean()>.1

def test_blur_uses_linear_light_and_grain_seed_is_real_control():
 x=np.zeros((64,64,3),np.float32);x[32,32]=1
 y=apply(x,'blur',{'radius':8,'shape':'disk'})
 linear=np.where(y<=.04045,y/12.92,((y+.055)/1.055)**2.4)
 assert abs(float(linear[...,0].sum())-1)<.001
 x=np.full((64,64,3),.5,np.float32)
 a=apply(x,'grain',{'GrainAmount':50,'GrainSeed':1});b=apply(x,'grain',{'GrainAmount':50,'GrainSeed':2})
 assert not np.array_equal(a,b)
 with pytest.raises(ValueError):apply(x,'grain',{'GrainAmount':50,'GrainSeed':1.5})
