"""Clarity v2: a canonical core and explicit shared-context reconstruction.

The remapping family/strength profile is retained from frozen v1. V2 changes
spatial/context semantics, removes thin-frame stretching, and separates the
canonical action result from a documented export reconstruction.
"""
from pathlib import Path
import hashlib
import numpy as np
from ..clarity import clarity as v1
from .context import CanonicalWorkframe, rgb_input, mask_input, reflected_analysis, remove_padding

VERSION = 'algorithmic-clarity/20261022-canonical-v2'
CORE_V1_SHA256 = '203f2e1a5d1793e339e852aa9a8ea7dc2b8a2fb120ed6e551ff64cd23fa7b8ba'
DEFAULT_RECONSTRUCTION = 'residual'


def _strength(value):
    value = float(value)
    if not np.isfinite(value) or not -100 <= value <= 100:
        raise ValueError('strength must be finite in [-100,100]')
    return value


def process(canonical_rgb, strength, mask=None):
    image = rgb_input(canonical_rgb)
    strength = _strength(strength)
    weight = None if mask is None else mask_input(mask, image.shape[:2])
    if strength == 0:
        return np.asarray(canonical_rgb).copy()
    if hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest() != CORE_V1_SHA256:
        raise RuntimeError('frozen Clarity v1 reference bytes changed')
    config = v1.VARIANTS['llf_008_strong']
    y = image @ np.array([.2126, .7152, .0722], np.float32)
    padded, padding = reflected_analysis(y)
    delta = remove_padding(v1._local_laplacian_delta(padded, config), padding)
    tone_weight = np.maximum(0., 4. * y * (1. - y)) ** config.midtone
    amount = strength / 100. * config.gain * (1. if strength > 0 else .6)
    target_y = np.maximum(0., y + amount * tone_weight * delta)
    gain = 1. + (target_y - y) / np.maximum(y, 1e-6)
    gain = np.minimum(gain, 1. / np.maximum(image.max(-1), 1e-6))
    output = np.clip(image * gain[..., None], 0, 1).astype(np.float32)
    if weight is not None:
        weight = weight[..., None]
        blended = image + weight * (output - image)
        output = np.where(weight == 0, image, np.where(weight == 1, output, blended))
    return output


def apply(rgb_float01, strength, mask=None, context=None, reconstruction=DEFAULT_RECONSTRUCTION):
    image = rgb_input(rgb_float01)
    strength = _strength(strength)
    weight = None if mask is None else mask_input(mask, image.shape[:2])
    if context is not None:
        context.assert_view(image)
    if strength == 0:
        return np.asarray(rgb_float01).copy()
    frame = CanonicalWorkframe.from_source(image) if context is None else context
    edited = process(frame.canonical_rgb, strength)
    return frame.export(edited, image.shape[:2], reconstruction=reconstruction, mask=weight)
