"""Reference-aware color-breakup veto, separate from target/style similarity.

Uses source/target chromatic detail as an allowance, not generic smoothness.
No model-selected masks or crops. A large intentional black background cannot
dilute the maximum fixed-tile affected fraction. This is a narrow engineering
screen, not a replacement for the selected FLIP/LPIPS or semantic rewards.
"""
import copy
from collections import OrderedDict
import cv2
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256, resize
from .policy import POLICY, identity


class ArtifactRejected(ValueError):
    def __init__(self, report):
        self.report = copy.deepcopy(report)
        super().__init__('artifact guard: native/preview chromatic detail breakup refused')


def _rgb(value):
    a = np.asarray(value, np.float32)
    if a.ndim != 3 or a.shape[-1] != 3 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError('artifact guard needs finite sRGB [0,1] arrays')
    return a


def _feature(rgb):
    lab = rgb2lab(rgb)
    chroma = np.ascontiguousarray(lab[..., 1:], np.float32)
    high = chroma-cv2.GaussianBlur(chroma, (0, 0), POLICY['artifact']['sigma'])
    return lab, np.linalg.norm(high, axis=-1)


class ArtifactReference:
    """Trusted offline reference, kept outside the source-only renderer."""
    def __init__(self, source, target):
        source = _rgb(source); target = _rgb(target)
        if source.shape != target.shape: raise ValueError('artifact reference must use aligned same-grid endpoints')
        self.source = source.copy(); self.target = target.copy()
        self.source.setflags(write=False); self.target.setflags(write=False)
        self.source_sha256 = pixel_sha256(source); self.target_sha256 = pixel_sha256(target)
        self._views = OrderedDict()

    def _view(self, shape):
        shape = tuple(shape)
        if shape not in self._views:
            source = self.source if shape == self.source.shape[:2] else resize(self.source, shape)
            target = self.target if shape == self.target.shape[:2] else resize(self.target, shape)
            _, source_high = _feature(source); target_lab, target_high = _feature(target)
            self._views[shape] = (target_lab, np.maximum(source_high, target_high))
            if len(self._views) > 2: self._views.popitem(last=False)
        self._views.move_to_end(shape)
        return self._views[shape]

    def check(self, output):
        output = _rgb(output); policy = POLICY['artifact']
        target_lab, allowance = self._view(output.shape[:2])
        output_lab, output_high = _feature(output)
        distance = deltaE_ciede2000(output_lab, target_lab)
        excess = np.maximum(output_high-allowance, 0)
        flagged = (excess > policy['chroma_excess']) & (distance > policy['target_de00'])
        h, w = flagged.shape; size = policy['tile_size']; tiles = []
        for y in range(0, h, size):
            for x in range(0, w, size):
                tile = flagged[y:y+size, x:x+size]
                if tile.size < policy['tile_min_pixels']: continue
                tiles.append((float(tile.mean()), int(tile.sum()), x, y, tile.shape[1], tile.shape[0]))
        eligible = [tile for tile in tiles if tile[1] >= policy['minimum_flag_pixels']]
        worst = max(eligible or tiles, default=(0., 0, 0, 0, w, h))
        passed = not any(tile[0] > policy['tile_flag_fraction'] for tile in eligible)
        report = {'version': identity()['version'], 'safety_identity_sha256': identity()['sha256'],
            'passed': bool(passed), 'positive_learning_eligible': bool(passed),
            'native_assessed': output.shape == self.target.shape, 'shape': list(output.shape),
            'source_sha256': self.source_sha256, 'target_sha256': self.target_sha256,
            'output_sha256': pixel_sha256(output), 'flagged_pixel_fraction': float(flagged.mean()),
            'worst_tile_fraction': worst[0], 'worst_tile_flagged_pixels': worst[1],
            'worst_tile_xywh': list(worst[2:]), 'mean_de00': float(distance.mean(dtype=np.float64)),
            'scope': 'reference-aware chromatic high-frequency excess; not full photographic quality',
            'generic_smoothing_reward': False, 'policy_mask_used': False}
        report['sha256'] = digest(report)
        return report


def constrain_advantages(advantages, assessments, *, output_sha256):
    """Apply AFTER group normalization; failed/missing checks get no positive credit.

    The caller keeps negative learning signal. No weights or arbitrary positive
    reward scale is invented. An assessment must cover the actual native final.
    """
    a = np.asarray(advantages, np.float64)
    if a.ndim != 1 or len(a) != len(assessments) or not np.isfinite(a).all():
        raise ValueError('finite one-dimensional advantages and matching assessments required')
    if len(output_sha256) != len(a): raise ValueError('actual output hashes required')
    result = a.copy()
    for i, report in enumerate(assessments):
        if not isinstance(report, dict): raise ValueError('actual native artifact assessment required')
        bare = copy.deepcopy(report); stored = bare.pop('sha256', None)
        if (stored != digest(bare) or report.get('safety_identity_sha256') != identity()['sha256']
                or report.get('native_assessed') is not True or report.get('output_sha256') != output_sha256[i]):
            raise ValueError('current bound native artifact assessment required')
        if report.get('passed') is not True: result[i] = min(result[i], 0.)
    return result
