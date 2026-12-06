"""V-stage observations from the actual sampled v9 structural prefix.

Adopted Round 13 §2: V sees summaries of rasters actually sampled in G.
No hand-built replacement rasterizer, target image or photometric action is used.
"""
import copy
import math
import numpy as np
from action_units_v2 import digest
from action_units_v2.contract import require_sha
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_colour_v9.runtime import ColourNativeRenderer
from policy_masks_v3 import definitions
from policy_symbols_v1.binding import ALIASES

RECIPE = 'actual-v9-mask-moments/1'
_CONSTRUCT = object()
FEATURES = ('mean', 'mean_square', 'centroid_x', 'centroid_y', 'variance_x', 'variance_y',
    'covariance_xy', 'box_left', 'box_top', 'box_right', 'box_bottom', 'mean_edge_difference')


def moments(mask):
    """Deterministic view features; original masks/numbers remain untouched."""
    if (type(mask) is not np.ndarray or mask.dtype != np.float32 or mask.ndim != 2
            or min(mask.shape) <= 0 or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1):
        raise ValueError('actual finite bounded canonical float32 mask required')
    value = mask.astype(np.float64); h, w = value.shape
    y, x = np.mgrid[:h, :w]; x = (x+.5)/w; y = (y+.5)/h
    mass = value.sum(); cx = cy = vx = vy = cov = 0.
    if mass > 0:
        cx = float((value*x).sum()/mass); cy = float((value*y).sum()/mass)
        vx = float((value*(x-cx)**2).sum()/mass); vy = float((value*(y-cy)**2).sum()/mass)
        cov = float((value*(x-cx)*(y-cy)).sum()/mass)
    rows, cols = np.nonzero(value > 0)
    box = [float(cols.min()/w), float(rows.min()/h), float((cols.max()+1)/w), float((rows.max()+1)/h)] if len(rows) else [0.]*4
    # Include the image boundary as zero exterior; recipe identity freezes this
    # implementation choice without claiming it is the production summary head.
    padded = np.pad(value, 1)
    edge = float((np.abs(np.diff(padded, axis=0)).sum()+np.abs(np.diff(padded, axis=1)).sum())/(h*w))
    return [float(value.mean()), float(np.square(value).mean()), cx, cy, vx, vy, cov, *box, edge]


class RasterObservation:
    """Literal receipt/features, checked again before decoder consumption.

    Hashes provide integrity in the trusted process, not source authentication.
    Construct through observe_rasters; complete policy identity also owns code.
    """
    def __init__(self, body, *, _construct=None):
        if _construct is not _CONSTRUCT: raise ValueError('observe actual v9 rasters through observe_rasters')
        self._body = copy.deepcopy(body); self._sha = digest(body)

    @property
    def body(self): return copy.deepcopy(self._body)

    @property
    def sha256(self): return self._sha

    def verify(self, *, source_sha256, structural_program_sha256):
        require_sha(source_sha256, 'source'); require_sha(structural_program_sha256, 'sampled structural program')
        if (digest(self._body) != self._sha or self._body['recipe'] != RECIPE
                or self._body['source_sha256'] != source_sha256
                or self._body['structural_program_sha256'] != structural_program_sha256
                or self._body['feature_names'] != list(FEATURES)):
            raise ValueError('actual sampled-mask observation/source/recipe changed')
        seen = set()
        for row in self._body['masks']:
            slot = row['slot']; values = row['features']; native = row['runtime_receipt']
            if (type(slot) is not int or not 0 <= slot < len(ALIASES) or slot in seen
                    or row['name'] != ALIASES[slot] or len(values) != len(FEATURES)
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                    or row['canonical_mask_sha256'] != native['canonical_mask_sha256']
                    or native['source_sha256'] != self._body['transformed_source_sha256']):
                raise ValueError('incomplete or inconsistent actual mask observation')
            seen.add(slot)
        if [r['slot'] for r in self._body['masks']] != sorted(seen):
            raise ValueError('raster slots must retain actual sorted-target order')
        return copy.deepcopy(self._body)


def observe_rasters(renderer, source_rgb, structural_calls, *, expected_renderer_sha256):
    """Use a fresh exact v9 context, including its original-source warp path.

    The caller supplies only actual S/T/G mask definitions and optional warp.
    No V photometric values, offline target or existing mutable episode context
    are admitted. This function performs real raster work, so corpus use is AWS.
    """
    if type(renderer) is not ColourNativeRenderer or digest(renderer.identity) != expected_renderer_sha256:
        raise ValueError('exact frozen v9 renderer identity required')
    if (type(source_rgb) is not np.ndarray or source_rgb.dtype != np.float32 or source_rgb.ndim != 3
            or source_rgb.shape[-1] != 3 or min(source_rgb.shape[:2]) <= 0 or not np.isfinite(source_rgb).all()):
        raise ValueError('immutable finite original float32 RGB required without implicit conversion')
    if type(structural_calls) is not list or any(type(c) is not dict or c.get('op') not in ('mask', 'warp') for c in structural_calls):
        raise ValueError('sampled mask/warp prefix only; no photometric values or target')
    before = digest(structural_calls); source_before = pixel_sha256(source_rgb)
    context = renderer.prepare(source_rgb, source_id='decoder-sampled-geometry:'+before)
    _, receipt = context.render(copy.deepcopy(structural_calls))
    specs, body = definitions(receipt['model_calls'])
    if any(c['op'] != 'warp' for c in body): raise RuntimeError('structural observation applied a photometric action')
    registry = context._registry(specs)
    runtimes = registry.receipt()  # Materialize each actual native/canonical mask once.
    rows = []
    for name in sorted(specs):
        if name not in ALIASES: raise ValueError('bind original mask names to fixed slots before neural use')
        mask = registry.canonical(name)
        runtime = runtimes[name]
        rows.append({'name': name, 'slot': ALIASES.index(name), 'features': moments(mask),
            'canonical_mask_sha256': pixel_sha256(mask), 'runtime_receipt': runtime})
    if (pixel_sha256(source_rgb) != source_before or digest(structural_calls) != before
            or digest(renderer.identity) != expected_renderer_sha256):
        raise ValueError('source/program/runtime changed while observing actual masks')
    packet = {'recipe': RECIPE, 'feature_names': list(FEATURES), 'source_sha256': source_before,
        'structural_program_sha256': before, 'renderer_sha256': expected_renderer_sha256,
        'transformed_source_sha256': context.frame.source_sha256,
        'normalized_structural_program_sha256': receipt['program_sha256'],
        'masks': rows, 'geometry_receipt': receipt.get('geometry'),
        'source_coordinate_frame': receipt['mask_coordinate_frame']}
    result = RasterObservation(packet, _construct=_CONSTRUCT)
    result.verify(source_sha256=source_before, structural_program_sha256=before)
    return result
