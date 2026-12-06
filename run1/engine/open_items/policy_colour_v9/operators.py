"""Expose archived fixed local operators; no parameter or target fitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import jpath_fast as jf
import jpath_masks as jm


def load(folder):
    folder = Path(folder)
    # Bind the exact previously archived model, not an arbitrary replacement.
    expected = '7bbd9f69160f25785b84f4e8f3f4683ba72106a04d86c8f94afa4d5ddebf3941'
    raw = (folder/'local_manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('original local colour model manifest differs')
    model = jm.LocalModel(folder)  # Verifies numeric payload hashes against manifest.
    return model, {'manifest_sha256': expected,
        'files': {n: hashlib.sha256((folder/n).read_bytes()).hexdigest()
                  for n in ('local_ops.npz','local_geometry.json')},
        'local_operator_code_sha256': hashlib.sha256(Path(jm.__file__).read_bytes()).hexdigest()}


def apply(image, op, p, model):
    x = np.asarray(image, np.float32)
    if op == 'local_hue':
        value = p['LocalHue'] * p['CorrectionAmount']
        if value == 0: return x.copy()
        levels, deltas = model.ladder('LocalHue')
        limit = min(-levels[0], levels[-1])
        steps = max(1, int(np.ceil(abs(value)/limit - 1e-6)))
        value /= steps
        i = int(np.clip(np.searchsorted(levels, value, 'right')-1, 0, len(levels)-2))
        t = (value-levels[i])/(levels[i+1]-levels[i])
        identity = jf._jo().identity().astype(np.float32)
        # Match the retained pixelwise operator's interpolation of output pixels.
        y = x.copy()
        for _ in range(steps):
            a = y if levels[i] == 0 else jf.lut_image(y, (identity+deltas[i]).astype(np.float32))
            b = y if levels[i+1] == 0 else jf.lut_image(y, (identity+deltas[i+1]).astype(np.float32))
            y = np.clip((1-t)*a+t*b, 0, 1).astype(np.float32)
        return y
    if op != 'local_toning': raise ValueError('unknown local colour operator')
    if p['LocalToningSaturation'] == 0 or p['CorrectionAmount'] == 0: return x.copy()
    full = np.clip(x + jm.toning_delta(x, p['LocalToningHue'], p['LocalToningSaturation'], model), 0, 1)
    return np.clip(jm.blend_linear(x, full, p['CorrectionAmount']), 0, 1).astype(np.float32)
