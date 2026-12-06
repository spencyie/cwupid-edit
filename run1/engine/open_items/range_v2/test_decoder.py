import unittest
import numpy as np
import decoder

class AreaCrossSectionTests(unittest.TestCase):
 def test_luminance_caps_are_discs_not_balls(self):
  c=[[.2,.5,.5,.1],[.8,.5,.5,.1]]
  xyz=np.array([[.1,.5,.5],[.9,.5,.5],[.1,.8,.5],[.5,.55,.5]])
  np.testing.assert_allclose(decoder.area_distance(xyz,c),[.1,.1,np.hypot(.1,.2),0],atol=1e-12)
 def test_section_chosen_by_luminance_not_nearest_centre(self):
  c=[[0,0,0,.1],[1,1,0,.1]]
  self.assertAlmostEqual(float(decoder.area_distance(np.array([[.5,0,0]]),c)[0]),.4)
 def test_radius_interpolates_at_luminance(self):
  c=[[0,.5,.5,.02],[1,.5,.5,.12]]
  self.assertAlmostEqual(float(decoder.area_distance(np.array([[.5,.7,.5]]),c)[0]),.13)
 def test_repeated_or_decreasing_luminance_rejected(self):
  for c in [[[0,0,0,.1],[0,1,0,.1]],[[1,0,0,.1],[0,1,0,.1]]]:
   with self.assertRaises(ValueError):decoder.area_distance(np.zeros((1,3)),c)
 def test_single_component_has_finite_disc_caps(self):
  np.testing.assert_allclose(decoder.area_distance(np.array([[.4,.5,.5],[.5,.7,.5]]),[[.5,.5,.5,.1]]),[.1,.1])
 def test_monotone_radius_expansion(self):
  rng=np.random.default_rng(414);x=rng.random((1000,3));c=[[.2,.4,.6,.02],[.5,.6,.4,.15],[.8,.4,.6,.03]]
  self.assertTrue(np.all(decoder.area_distance(x,c,1.5)<=decoder.area_distance(x,c,1)))

if __name__=='__main__':unittest.main()
