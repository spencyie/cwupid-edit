"""Pinned byte decoding for SFT/RL: explicit orientation and ICC→8-bit sRGB."""
import io
from pathlib import Path
import numpy as np
from PIL import Image,ImageCms,ImageOps

VERSION='training-source-decode/20261023-srgb-v1'

def decode_srgb(source):
 raw=source if isinstance(source,(bytes,bytearray)) else Path(source).read_bytes()
 image=Image.open(io.BytesIO(raw));icc=image.info.get('icc_profile');image=ImageOps.exif_transpose(image).convert('RGB')
 if icc:
  profile=ImageCms.ImageCmsProfile(io.BytesIO(icc));description=ImageCms.getProfileDescription(profile).strip()
  if 'sRGB' not in description:
   if 'Display P3' in description:
    # The existing renderer's measured input convention, with orientation now
    # explicit for both source and target; PROJECT uses clipped8-bit sRGB.
    from xtools_data import P3_TO_SRGB
    x=np.asarray(image,np.float64)/255;linear=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)@P3_TO_SRGB.T;linear=np.clip(linear,0,1);encoded=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
    return np.rint(encoded*255).astype(np.float32)/255
   image=ImageCms.profileToProfile(image,profile,ImageCms.createProfile('sRGB'),outputMode='RGB')
 return np.asarray(image,np.float32)/255
