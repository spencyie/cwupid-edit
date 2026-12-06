"""One immutable source/context, one canonical action frame, explicit export.

All dimensions and reconstruction choices here are our versioned engineering
semantics. They do not describe Adobe internals or imply exact nonlinear
commutation between a full-resolution export and a downsampled action frame.
"""
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import cv2
import numpy as np

VERSION = 'canonical-workframe/20261022-v2'
CANONICAL_LONG_EDGE = 512
RECONSTRUCTIONS = ('residual', 'luminance_gain', 'projected_residual',
                   'projected_headroom_nearest', 'projected_headroom_linear',
                   'projected_headroom_aligned', 'projected_headroom_split_linear')


def rgb_input(image):
    value = np.asarray(image)
    if value.ndim != 3 or value.shape[2] != 3 or min(value.shape[:2]) < 1:
        raise ValueError('expected HxWx3 RGB with nonempty spatial dimensions')
    if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError('expected finite RGB in [0,1]')
    return np.asarray(value, np.float32)


def mask_input(mask, shape):
    value = np.asarray(mask, np.float32)
    if value.shape != tuple(shape) or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError('expected finite target-grid HxW mask in [0,1]')
    return value


def pixel_sha256(image):
    return hashlib.sha256(np.ascontiguousarray(image, np.float32).tobytes()).hexdigest()


def fit_shape(shape, long_edge=CANONICAL_LONG_EDGE):
    height, width = map(int, shape)
    if min(height, width, int(long_edge)) < 1:
        raise ValueError('spatial dimensions and long_edge must be positive')
    ratio = int(long_edge) / max(height, width)
    # Pixel rounding is recorded; never force a minimum width/height by stretch.
    return max(1, round(height * ratio)), max(1, round(width * ratio))


def resize(image, shape):
    shape = tuple(map(int, shape))
    if image.shape[:2] == shape:
        return image.copy()
    interpolation = cv2.INTER_AREA if max(shape) < max(image.shape[:2]) else cv2.INTER_CUBIC
    return np.clip(cv2.resize(image, (shape[1], shape[0]), interpolation=interpolation), 0, 1)


def resize_field(field_value, shape):
    if field_value.shape[:2] == tuple(shape):
        return field_value.copy()
    # Signed effects and multiplicative fields must not be clipped as RGB.
    interpolation = cv2.INTER_AREA if max(shape) < max(field_value.shape[:2]) else cv2.INTER_LINEAR
    return cv2.resize(field_value, (int(shape[1]), int(shape[0])), interpolation=interpolation)


def reflected_analysis(image, minimum=32):
    """Pad short axes for pyramids, retaining original image pixel spacing."""
    height, width = image.shape[:2]
    pad_h, pad_w = max(0, minimum - height), max(0, minimum - width)
    top, left = pad_h // 2, pad_w // 2
    padding = (top, pad_h - top, left, pad_w - left)
    padded = cv2.copyMakeBorder(image, *padding, borderType=cv2.BORDER_REFLECT_101)
    return padded, padding


def remove_padding(image, padding):
    top, bottom, left, right = padding
    return image[top:image.shape[0] - bottom if bottom else None,
                 left:image.shape[1] - right if right else None]


@dataclass(frozen=True)
class CanonicalWorkframe:
    source_rgb: np.ndarray = field(repr=False)
    canonical_rgb: np.ndarray = field(repr=False)
    source_id: str | None
    source_sha256: str
    canonical_sha256: str
    long_edge: int

    @classmethod
    def from_source(cls, original_rgb, long_edge=CANONICAL_LONG_EDGE, source_id=None):
        if not isinstance(long_edge, (int, np.integer)) or long_edge < 1:
            raise ValueError('long_edge must be a positive integer')
        source = np.array(rgb_input(original_rgb), copy=True, order='C')
        shape = fit_shape(source.shape[:2], long_edge)
        canonical = np.array(resize(source, shape), np.float32, copy=True, order='C')
        source_sha, canonical_sha = pixel_sha256(source), pixel_sha256(canonical)
        source.flags.writeable = False
        canonical.flags.writeable = False
        return cls(source, canonical, source_id, source_sha, canonical_sha, int(long_edge))

    def receipt(self):
        source_shape = self.source_rgb.shape[:2]
        canonical_shape = self.canonical_rgb.shape[:2]
        return {'version': VERSION, 'source_id': self.source_id,
                'source_shape': list(source_shape), 'canonical_shape': list(canonical_shape),
                'source_sha256_float32': self.source_sha256,
                'canonical_sha256_float32': self.canonical_sha256,
                'canonical_long_edge': self.long_edge,
                'canonical_resampling': 'OpenCV area for downsample; cubic with [0,1] clip for upscale; exact source copy when same shape',
                'coordinate_mapping': 'full-frame pixel-center resize; no crop, rotation, stretching or hidden minimum short side',
                'pixel_rounding': 'nearest integer shape; minimum one pixel',
                'source_was_upscaled_for_analysis': max(source_shape) < self.long_edge,
                'preview_grids': 'at/below canonical size, resize canonical source unless exact native-source shape',
                'export_reconstruction_options': list(RECONSTRUCTIONS)}

    def _shape(self, shape):
        if shape is None:
            return self.source_rgb.shape[:2]
        if len(shape) != 2:
            raise ValueError('output_shape must be (height,width)')
        height, width = map(int, shape)
        if min(height, width) < 1:
            raise ValueError('output shape must be positive')
        source_h, source_w = self.source_rgb.shape[:2]
        if abs(height * source_w - width * source_h) > max(source_h, source_w):
            raise ValueError('output shape must retain the source aspect ratio within pixel rounding')
        return height, width

    def view(self, output_shape=None):
        shape = self._shape(output_shape)
        if shape == self.source_rgb.shape[:2]:
            return self.source_rgb.copy()
        if shape == self.canonical_rgb.shape[:2]:
            return self.canonical_rgb.copy()
        origin = self.canonical_rgb if max(shape) <= self.long_edge else self.source_rgb
        return resize(origin, shape)

    def assert_view(self, image):
        value = rgb_input(image)
        expected = self.view(value.shape[:2])
        if not np.array_equal(value, expected):
            raise ValueError('image is not this context source/view; rebind from the actual source or use context.view()')

    def export_receipt(self, edited_canonical, output_shape=None, reconstruction='residual', mask=None, output_rgb=None):
        edited = rgb_input(edited_canonical)
        if edited.shape != self.canonical_rgb.shape:
            raise ValueError('canonical shape mismatch')
        if reconstruction not in RECONSTRUCTIONS:
            raise ValueError('unknown reconstruction')
        shape = self._shape(output_shape)
        weight = None if mask is None else mask_input(mask, shape)
        receipt = {**self.receipt(), 'context_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'edited_canonical_sha256_float32': pixel_sha256(edited),
                   'output_shape': list(shape), 'requested_reconstruction': reconstruction,
                   'effective_reconstruction': 'exact canonical output' if shape == self.canonical_rgb.shape[:2] else reconstruction,
                   'effect_resampling': 'area when reducing; bilinear when enlarging; source RGB is never stretched to a minimum short side',
                   'zero_effect': bool(np.array_equal(edited, self.canonical_rgb)),
                   'noncommutation': 'native residual clipping or common-gain/source covariance can change a downsampled export; canonical action output is authoritative'}
        if weight is not None:
            receipt['mask'] = {'grid': 'target output', 'shape': list(shape), 'sha256_float32': pixel_sha256(weight), 'mean': float(weight.mean())}
        if output_rgb is not None:
            output = rgb_input(output_rgb)
            if output.shape[:2] != shape:
                raise ValueError('output receipt shape mismatch')
            receipt['output_sha256_float32'] = pixel_sha256(output)
        return receipt

    def export(self, edited_canonical, output_shape=None, reconstruction='residual', mask=None, return_receipt=False):
        edited = rgb_input(edited_canonical)
        if edited.shape != self.canonical_rgb.shape:
            raise ValueError('edited image must match the exact canonical workframe shape')
        if reconstruction not in RECONSTRUCTIONS:
            raise ValueError('unknown reconstruction')
        shape = self._shape(output_shape)
        base = self.view(shape)
        weight = None if mask is None else mask_input(mask, shape)
        if np.array_equal(edited, self.canonical_rgb):
            output = base
        elif shape == self.canonical_rgb.shape[:2]:
            output = edited.copy()
        elif reconstruction != 'luminance_gain':
            difference = resize_field(edited - self.canonical_rgb, shape)
            output = np.clip(base + difference, 0, 1)
        else:
            coefficients = np.array([.2126, .7152, .0722], np.float32)
            before_y = self.canonical_rgb @ coefficients
            after_y = edited @ coefficients
            cross = np.cross(self.canonical_rgb, edited)
            if np.max(np.abs(cross)) > 2e-5 or np.any((before_y < 1e-7) & (after_y > 1e-5)):
                raise ValueError('luminance_gain requires a common-RGB-scalar canonical edit; use residual for colored edits')
            # The additive regularizer preserves exact unity at zero change.
            gain = (after_y + 1e-4) / (before_y + 1e-4)
            gain = resize_field(gain, shape)
            gain = np.minimum(gain, 1. / np.maximum(base.max(-1), 1e-6))
            output = np.clip(base * gain[..., None], 0, 1)
        if weight is not None:
            weight_rgb = weight[..., None]
            blended = base + weight_rgb * (output - base)
            output = np.where(weight_rgb == 0, base, np.where(weight_rgb == 1, output, blended))
        projection = None
        if reconstruction.startswith('projected_'):
            if np.array_equal(edited, self.canonical_rgb):
                projection = {'iterations': 0, 'status': 'exact zero-effect shortcut; identity takes precedence over view resampling'}
            elif max(shape) <= self.long_edge:
                projection = {'iterations': 0, 'status': 'canonical/preview grid; ordinary residual reconstruction'}
            else:
                if reconstruction == 'projected_residual':
                    from .projection import project
                    output, projection = project(base, output, self.canonical_rgb, edited, weight)
                elif reconstruction in ('projected_headroom_aligned', 'projected_headroom_split_linear'):
                    from .aligned_projection import project
                    interpolation = 'aligned' if reconstruction.endswith('aligned') else 'linear'
                    output, projection = project(base, output, self.canonical_rgb, edited, weight, interpolation)
                else:
                    from .headroom_projection import project
                    interpolation = 'nearest' if reconstruction.endswith('nearest') else 'linear'
                    output, projection = project(base, output, self.canonical_rgb, edited, weight, interpolation)
        output = np.asarray(output, np.float32)
        if return_receipt:
            receipt = self.export_receipt(edited, shape, reconstruction, mask, output)
            if projection is not None:
                receipt['projection'] = projection
            return output, receipt
        return output
