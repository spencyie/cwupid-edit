"""Contract and numerical invariants, independent of qualification photographs."""
import sys,unittest,json
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2])]
import numpy as np
from range_v4.tone import inverse_tone
from range_v4.normalization import equalisation_curve,working_rgb,normalised_lab
from range_v4.decoder import weight_map,area_distance
from range_chart import points
from range_v4.geometry import orient
from PIL import Image
class Contracts(unittest.TestCase):
 def test_all_exif_orientations(self):
  x=np.arange(6,dtype=np.uint8).reshape(2,3);im=Image.fromarray(x)
  methods=[None,Image.Transpose.FLIP_LEFT_RIGHT,Image.Transpose.ROTATE_180,Image.Transpose.FLIP_TOP_BOTTOM,Image.Transpose.TRANSPOSE,Image.Transpose.ROTATE_270,Image.Transpose.TRANSVERSE,Image.Transpose.ROTATE_90]
  for o,m in enumerate(methods,1):
   out=np.asarray(im if m is None else im.transpose(m))
   for y in range(2):
    for x0 in range(3):
     u,v=orient(o,(x0+.5)/3,(y+.5)/2);self.assertEqual(out[int(v*out.shape[0]),int(u*out.shape[1])],x[y,x0])
 def test_tone_monotone_neutral(self):
  x=np.repeat(np.linspace(0,1,256)[:,None],3,axis=1);y=inverse_tone(x)
  self.assertTrue(np.all(np.diff(y,axis=0)>=0));np.testing.assert_array_equal(y[:,0],y[:,1]);np.testing.assert_allclose(y[[0,-1]],[np.zeros(3),np.ones(3)])
 def test_tone_hue(self):
  x=np.array([[.1,.3,.7],[.8,.2,.5]]);y=inverse_tone(x)
  np.testing.assert_allclose((y-y.min(-1)[:,None])/np.ptp(y,axis=-1)[:,None],(x-x.min(-1)[:,None])/np.ptp(x,axis=-1)[:,None],atol=1e-12)
 def test_cdf(self):
  for v in [np.zeros(1),np.ones(20),np.linspace(0,1,1000),np.full(20,.4)]:
   x,y=equalisation_curve(v);self.assertEqual(len(x),33);self.assertEqual(y[0],0);self.assertEqual(y[-1],1);self.assertTrue(np.all(np.diff(y)>=-1e-12))
 def test_profile(self):
  x=np.array([[[255,0,0],[0,255,0]]],np.uint8);self.assertGreater(np.max(abs(working_rgb(x,'display_p3')-working_rgb(x,'srgb'))),.01)
  with self.assertRaises(ValueError):working_rgb(x,'unknown')
 def test_constant_and_inversion(self):
  xml=points([(.5,.5,.5,.5,.5)],.8);x=np.full((9,12,3),128,np.uint8);a=weight_map(xml,x);b=weight_map(xml,x,invert=True)
  self.assertEqual(a.dtype,np.float32);self.assertTrue(np.isfinite(a).all());self.assertTrue(((a>=0)&(a<=1)).all());np.testing.assert_allclose(a+b,1)
 def test_invalid_input(self):
  with self.assertRaises(ValueError):weight_map(points([(.5,.5,.5,.5,.5)],.8),np.zeros((2,2,3),float))
if __name__=='__main__':unittest.main()
