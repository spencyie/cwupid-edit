"""Versioned non-generative local-contrast operators, independent of LR slider units.

API: apply(rgb_float01, strength, mask=None), strength in [-100, 100].
Zero strength and mask-zero pixels are exact identity.
This is an experimental alternative, not an implicit replacement or SFT relabel.

Local-Laplacian algorithm references: Paris/Hasinoff/Kautz 2011 and Aubry et al.
2014. The implementation is written independently using NumPy/OpenCV pyramids;
the public Halide implementation was inspected for algorithm/provenance only.
See SOURCES.md and NOTICE_HALIDE.txt for the inspected source/license record.
All numerical choices below are exploratory design choices, not vendor facts.
"""
from dataclasses import dataclass
import cv2
import numpy as np

VERSION = 'algorithmic-clarity/20261022-local-laplacian-v1'


@dataclass(frozen=True)
class Config:
    algorithm: str = 'local_laplacian'
    sigma: float = .12
    anchors: int = 16
    gain: float = 1.2
    midtone: float = .7
    edge_guard: bool = False


VARIANTS = {
    'llf_012': Config(),
    'llf_008': Config(sigma=.08),
    'llf_018': Config(sigma=.18),
    'llf_012_soft': Config(gain=.8),
    'llf_008_strong': Config(sigma=.08, gain=2.),
    'llf_010_strong': Config(sigma=.10, gain=1.8),
    'llf_008_dense': Config(sigma=.08, gain=2., anchors=24),
    'guided_mid': Config(algorithm='guided', gain=1.4),
    'guided_protected': Config(algorithm='guided', gain=1.4, edge_guard=True),
}
DEFAULT = 'llf_008_strong'


def _pyramid(image, levels=6):
    result = [image]
    for _ in range(levels - 1):
        result.append(cv2.pyrDown(result[-1], borderType=cv2.BORDER_REFLECT_101))
    return result


def _up(image, target):
    return cv2.pyrUp(image, dstsize=(target.shape[1], target.shape[0]), borderType=cv2.BORDER_DEFAULT)


def _local_laplacian_delta(y, config):
    """Anchor-sampled local remapping, restricted to midscale Laplacian bands."""
    pyramid = _pyramid(y)
    delta_bands = [np.zeros_like(level) for level in pyramid]
    step = 1. / (config.anchors - 1)
    # Finest noise/sharpening band and coarsest global tone band stay untouched.
    band_weights = (0., .65, 1., .8, .35, 0.)
    for anchor in np.linspace(0., 1., config.anchors):
        difference = y - np.float32(anchor)
        remapping = difference * np.exp(-.5 * (difference / config.sigma) ** 2)
        remapped = _pyramid(remapping)
        for level, weight in enumerate(band_weights[:-1]):
            if not weight:
                continue
            interpolation = np.maximum(0., 1. - np.abs(pyramid[level] - anchor) / step)
            band = remapped[level] - _up(remapped[level + 1], remapped[level])
            delta_bands[level] += np.float32(weight) * interpolation * band
    delta = delta_bands[-1]
    for level in range(len(delta_bands) - 2, -1, -1):
        delta = _up(delta, delta_bands[level]) + delta_bands[level]
    return delta


def _guided(y, radius, epsilon):
    size = (2 * radius + 1, 2 * radius + 1)
    box = lambda image: cv2.boxFilter(image, -1, size, borderType=cv2.BORDER_REFLECT_101)
    mean = box(y)
    variance = np.maximum(0., box(y * y) - mean * mean)
    a = variance / (variance + epsilon)
    b = mean * (1. - a)
    return box(a) * y + box(b)


def _guided_delta(y, config):
    fine = cv2.GaussianBlur(y, (0, 0), .8, borderType=cv2.BORDER_REFLECT_101)
    layers = [fine, _guided(fine, 4, .035 ** 2), _guided(fine, 16, .07 ** 2), _guided(fine, 48, .12 ** 2)]
    delta = .3 * (layers[0] - layers[1]) + .8 * (layers[1] - layers[2]) + .45 * (layers[2] - layers[3])
    if config.edge_guard:
        kernel = np.ones((31, 31), np.uint8)
        span = cv2.dilate(fine, kernel) - cv2.erode(fine, kernel)
        delta *= 1. / (1. + (span / .3) ** 6)
    return .12 * np.tanh(delta / .12)


def apply_variant(rgb_float01, strength, variant=DEFAULT):
    image = np.asarray(rgb_float01)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
        raise ValueError('expected HxWx3 RGB with both dimensions >=2')
    if not np.isfinite(image).all() or np.min(image) < 0 or np.max(image) > 1:
        raise ValueError('expected finite RGB in [0,1]')
    strength = float(strength)
    if not np.isfinite(strength) or not -100 <= strength <= 100:
        raise ValueError('strength must be finite and in [-100,100]')
    if strength == 0:
        return image.copy()
    config = VARIANTS[variant]
    image = np.asarray(image, np.float32)
    y = image @ np.array([.2126, .7152, .0722], np.float32)
    scale = 512. / max(y.shape)
    shape = (max(32, round(y.shape[1] * scale)), max(32, round(y.shape[0] * scale)))
    working = cv2.resize(y, shape, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC) if scale != 1 else y
    delta = _local_laplacian_delta(working, config) if config.algorithm == 'local_laplacian' else _guided_delta(working, config)
    if delta.shape != y.shape:
        delta = cv2.resize(delta, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)
    tone_weight = np.maximum(0., 4. * y * (1. - y)) ** config.midtone
    amount = strength / 100. * config.gain * (1. if strength > 0 else .6)
    target_y = np.maximum(0., y + amount * tone_weight * delta)
    gain = target_y / np.maximum(y, 1e-6)
    # One scalar per pixel retains RGB chromaticity; common gain cap avoids
    # individual-channel clipping and hue shifts at saturated bright colors.
    gain = np.minimum(gain, 1. / np.maximum(image.max(-1), 1e-6))
    return np.clip(image * gain[..., None], 0., 1.).astype(np.float32)


def apply(rgb_float01, strength, mask=None):
    if mask is not None:
        return apply_masked(rgb_float01, strength, mask)
    return apply_variant(rgb_float01, strength, DEFAULT)


def apply_masked(rgb_float01, strength, mask_float01):
    """Blend the full-context effect with a finite HxW mask in [0,1].

    Mask zero pixels are exactly preserved; mask one pixels exactly equal apply.
    The mask controls the applied effect, not the image used as local context.
    """
    image = np.asarray(rgb_float01)
    processed = apply(image, strength)
    mask = np.asarray(mask_float01, np.float32)
    if mask.shape != image.shape[:2] or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise ValueError('expected finite HxW mask in [0,1]')
    mask = mask[..., None]
    result = image + mask * (processed - image)
    return np.where(mask == 0, image, np.where(mask == 1, processed, result))
