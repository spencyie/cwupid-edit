"""Frozen copy of established ICC-to-sRGB evaluation input conversion."""
import io
import numpy as np
from PIL import Image

_SRGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_P3_2XYZ = np.array([[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869], [0.0, 0.0451134, 1.0439444]])
P3_TO_SRGB = np.linalg.inv(_SRGB2XYZ) @ _P3_2XYZ          # both D65


def open_rgb(src):
    """8-bit sRGB. The corpus before JPEGs carry a Display P3 ICC profile (Lightroom's exports are sRGB); reading
    them as sRGB, as PIL's convert('RGB') does, misstates their colours by ~1-2.5 dE (before_jpeg_is_display_p3 note)."""
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    icc = im.info.get('icc_profile'); im = im.convert('RGB')
    if not icc: return im
    from PIL import ImageCms
    desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    if 'sRGB' in desc: return im
    if 'Display P3' in desc:
        u = np.asarray(im, np.float64) / 255
        lin = np.where(u > 0.04045, ((u + 0.055) / 1.055) ** 2.4, u / 12.92) @ P3_TO_SRGB.T
        lin = np.clip(lin, 0, 1); e = np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)
        return Image.fromarray(np.clip(np.round(e * 255), 0, 255).astype(np.uint8))
    return ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile('sRGB'), outputMode='RGB')


