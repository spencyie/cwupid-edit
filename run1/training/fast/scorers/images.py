"""Image handling shared by the two scorers. numpy and PIL are imported only when a function is called.

Two facts about the project's images decide everything here.

1. Our renders hold their source photo's colour encoding and carry no colour profile. Most corpus photos are
   Display P3. Cwupid was scored on 18 Nov on 8-bit sRGB made by open_items/icc_srgb.open_rgb from the source
   photo's own profile; the compliance judge was trained and qualified on the stored render files read as they
   are, with no colour conversion (judge/data.py: ``Image.open(...).convert('RGB')``).
2. Both the 18 Nov Cwupid scoring and the judge's examples read 512-pixel renders stored as JPEG quality 95
   written by OpenCV (judge/generate.py, BoxEnv.save). ``jpeg_roundtrip`` repeats that step for a caller that
   holds a render in memory and wants the pixels the stored file would have given.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OPEN_ITEMS = REPO / 'engine/open_items'
IMAGE_SUFFIXES = ('.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.bmp')
STORED_JPEG_QUALITY = 95          # judge/generate.py BoxEnv.save: cv2.IMWRITE_JPEG_QUALITY, 95
ENCODINGS = ('srgb', 'display_p3')


def load_icc_srgb(open_items=None):
    """The project's colour-managed reader, open_items/icc_srgb.py, loaded by path (git blob a3c30fd8, the same
    file on this branch and on claude/editor-labels-20261115, where the 18 Nov scoring took it from)."""
    import importlib.util
    path = Path(open_items or OPEN_ITEMS) / 'icc_srgb.py'
    if not path.is_file():
        raise FileNotFoundError('icc_srgb.py is not in %s' % path.parent)
    spec = importlib.util.spec_from_file_location('scorers_icc_srgb', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_uint8(pixels):
    """Height x width x 3 pixels as 8-bit values. Floats are taken as 0 to 1 and rounded the way the renders
    were stored (BoxEnv.save: ``(clip(image, 0, 1) * 255 + 0.5).astype(uint8)``); 8-bit input passes through."""
    import numpy as np
    array = np.asarray(pixels)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError('an image must be height x width x 3, got shape %s' % (array.shape,))
    array = array[..., :3]
    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError('an image must hold floats from 0 to 1 or 8-bit values, got %s' % array.dtype)
    if not np.isfinite(array).all():
        raise ValueError('an image holds a value that is not finite')
    return (np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def jpeg_roundtrip(rgb8, quality: int = STORED_JPEG_QUALITY):
    """8-bit RGB pixels after being written as a JPEG and read back: written by OpenCV as BoxEnv.save writes
    it, read by PIL as both scorers' loaders read it. Needs opencv; a different encoder would not give the
    stored bytes, so there is no fallback."""
    import io

    import cv2
    import numpy as np
    from PIL import Image
    ok, data = cv2.imencode('.jpg', np.ascontiguousarray(np.asarray(rgb8)[:, :, ::-1]),
                            [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError('jpeg encode failed')
    with Image.open(io.BytesIO(data.tobytes())) as image:
        return np.asarray(image.convert('RGB'))


def display_p3_to_srgb8(rgb8, icc_srgb):
    """8-bit Display P3 pixels as 8-bit sRGB: the Display P3 branch of icc_srgb.open_rgb (its lines 36 to 39),
    for pixels in memory that carry no profile to hand that function. Uses that module's own matrix."""
    import numpy as np
    u = np.asarray(rgb8, np.float64) / 255
    lin = np.where(u > 0.04045, ((u + 0.055) / 1.055) ** 2.4, u / 12.92) @ icc_srgb.P3_TO_SRGB.T
    lin = np.clip(lin, 0, 1)
    e = np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)
    return np.clip(np.round(e * 255), 0, 255).astype(np.uint8)


def stored_pixels(pixels, jpeg_quality=None):
    """8-bit pixels of an image held in memory, optionally through the stored-file JPEG step."""
    rgb8 = to_uint8(pixels)
    return rgb8 if jpeg_quality is None else jpeg_roundtrip(rgb8, jpeg_quality)


def list_images(folder):
    """Every image file under a folder, sorted, as (id, path): the id is the path relative to the folder."""
    folder = Path(folder)
    found = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                   and not p.name.startswith('.'))
    return [(str(p.relative_to(folder)), p) for p in found]
