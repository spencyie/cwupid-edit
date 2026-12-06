"""Colour-managed image loading for the tone networks (tone_net_pack.py, tone_net.py, tone_net_eval.py, tone_net_fresh.py).

The corpus before JPEGs carry an embedded Display P3 ICC profile; Lightroom's exports (no-op and slider renders) are
sRGB. PIL's convert('RGB') ignores the profile and reads P3 values as sRGB (side-session note
before_jpeg_is_display_p3_20261018.md: before vs no-op gap at 384 px 1.1-2.5 mean |dLab| as read, ~0.6-0.8 converted).
open_rgb mirrors xtools_data.open_rgb exactly (same matrices and branches; numpy + PIL only, so it also runs on the GPU
worker, which has no scikit-image). manage=False is the legacy read every pack before tone_pack_cm_20261018 used."""
import io
import numpy as np
from PIL import Image

_SRGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_P3_2XYZ = np.array([[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869], [0.0, 0.0451134, 1.0439444]])
P3_TO_SRGB = np.linalg.inv(_SRGB2XYZ) @ _P3_2XYZ          # both D65


def profile_name(im):
    """Embedded ICC profile description of a PIL image, or None."""
    icc = im.info.get('icc_profile')
    if not icc: return None
    from PIL import ImageCms
    return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()


def open_rgb(src, manage=True):
    """8-bit sRGB PIL image from a path, bytes or an open PIL image. Display P3 -> sRGB analytically (sRGB TRC decode,
    linear 3x3, clip to [0, 1], encode); any other non-sRGB profile through lcms; no profile or an sRGB profile as is.
    manage=False: convert('RGB') only (the as-read legacy behaviour)."""
    im = src if isinstance(src, Image.Image) else Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    icc = im.info.get('icc_profile'); im = im.convert('RGB')
    if not manage or not icc: return im
    from PIL import ImageCms
    desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    if 'sRGB' in desc: return im
    if 'Display P3' in desc:
        u = np.asarray(im, np.float64) / 255
        lin = np.where(u > 0.04045, ((u + 0.055) / 1.055) ** 2.4, u / 12.92) @ P3_TO_SRGB.T
        lin = np.clip(lin, 0, 1); e = np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)
        return Image.fromarray(np.clip(np.round(e * 255), 0, 255).astype(np.uint8))
    return ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile('sRGB'), outputMode='RGB')
