"""Source-only dense native global base; inherited protected detail layers.

JOINT_TARGET_FIT_PROTOCOL_20261023 §§2,4,5: fixed public actions, original-bound
native export and explicit canonical action frame. This optional v6 changes only
the native base algorithm; it introduces no target pixels or learned residual.
"""
import copy
import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.masked_export_v3.layers import immutable,project_contribution
from algorithmic_tools_20261022.resolution_v2.context import rgb_input,pixel_sha256,resize
from policy_detail_v4.exports import DetailExport

VERSION='native-global-base-export/20261023-v6'


class NativeBaseExport(DetailExport):
 """Initialize a valid layered state through an explicit dense-base factory.

 The caller supplies an actual source-only native legacy result lazily. Smaller
 preview grids and residual mode retain the inherited export, explicitly bound
 as fallback in the receipt. Later local/new/detail layers remain inherited.
 """
 def __init__(self,frame,legacy_canonical,output_shape=None,reconstruction='projected_headroom_aligned',base_receipt=None,*,native_base,projector=None):
  self._projector=projector or project_contribution
  canonical=rgb_input(legacy_canonical)
  if canonical.shape!=frame.canonical_rgb.shape:raise ValueError('legacy base must match exact canonical source grid')
  shape=frame._shape(output_shape)
  if reconstruction not in {'residual','projected_headroom_aligned'}:raise ValueError('unsupported v6 reconstruction')
  contract={'version':VERSION,'algorithm':'actual full-native legacy global output then canonical contribution projection',
   'source_sha256_float32':frame.source_sha256,'canonical_source_sha256_float32':frame.canonical_sha256,
   'dense_evaluation_shape':list(frame.source_rgb.shape[:2]),'output_shape':list(shape),
   'canonical_input_unchanged':True,'target_pixels_used':False}
  if shape==frame.canonical_rgb.shape[:2]:
   output=canonical.copy();contract.update(status='exact canonical grid; dense native evaluation unnecessary',projection=None)
  elif reconstruction!='projected_headroom_aligned' or any(a<b for a,b in zip(shape,canonical.shape[:2])):
   super().__init__(frame,canonical,shape,reconstruction=reconstruction,base_receipt=base_receipt,projector=self._projector)
   contract.update(status='declared inherited fallback: residual mode or output below canonical grid',projection=None)
   self.base_receipt['native_base']=contract;digest(self.base_receipt);return
  else:
   dense,actual_receipt=native_base()
   dense=rgb_input(dense)
   if dense.shape!=frame.source_rgb.shape:raise ValueError('actual native global candidate must match original native source grid')
   original=frame.view(shape);candidate=resize(dense,shape)
   if np.array_equal(dense,frame.source_rgb) and np.array_equal(canonical,frame.canonical_rgb):
    output=original;projection=None;status='exact identity on both grids'
   else:
    output,projection=self._projector(original,candidate,canonical-frame.canonical_rgb,None,canonical.shape[:2])
    status='actual full-native globals then bounded canonical contribution projection'
   contract.update(status=status,projection=projection,actual_native_global_sha256_float32=pixel_sha256(dense),
    actual_native_global_receipt=copy.deepcopy(actual_receipt),output_grid_candidate_sha256_float32=pixel_sha256(candidate))
  self.frame=frame;self.shape=shape;self.reconstruction=reconstruction
  self.canonical=immutable(canonical);self.native=immutable(output);self.layers=[];self._ids=set()
  self.base_receipt={'role':'source-only v6 native legacy global base before local/new/detail layers',
   'canonical_sha256_float32':pixel_sha256(canonical),'native_sha256_float32':pixel_sha256(output),
   'export':frame.export_receipt(canonical,shape,reconstruction,output_rgb=output),
   'caller':copy.deepcopy(base_receipt),'native_base':contract}
  digest(self.base_receipt)

 def receipt(self):
  result=super().receipt();result.update(version=VERSION,native_base_version=VERSION)
  return result
