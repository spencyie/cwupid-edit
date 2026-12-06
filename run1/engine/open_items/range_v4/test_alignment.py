"""Lossless orientation must preserve pointwise marker effects and valid pixels."""
from pathlib import Path
import sys,unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2])]
import numpy as np
from PIL import Image
from range_check import effect_weight
from range_v4.control_alignment import TRANSFORMS
class Equivariance(unittest.TestCase):
 def test_all_lossless_transforms_preserve_effect(self):
  rng=np.random.default_rng(40018);before=rng.integers(30,240,(17,23,3),dtype=np.uint8);full=(before*.4).astype(np.uint8);alpha=rng.random((17,23,1));masked=(before*(1-.6*alpha)).astype(np.uint8);weight,valid=effect_weight(masked,before,full)
  def change(a,m):
   im=Image.fromarray(a)
   return np.asarray(im if m is None else im.transpose(m))
  for name,method in TRANSFORMS.items():
   with self.subTest(transform=name):
    w,v=effect_weight(change(masked,method),change(before,method),change(full,method));np.testing.assert_allclose(w,change(weight.astype(np.float32),method),atol=1e-7);np.testing.assert_array_equal(v,change(valid.astype(np.uint8),method).astype(bool))
if __name__=='__main__':unittest.main()
