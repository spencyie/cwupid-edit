"""Execute an explicit action sequence, with a receipt for every tool version.

These strengths are NOT native CRS/Lightroom units. Existing Lightroom XMPs
are never translated implicitly. See ALGORITHMIC_TOOL_DIRECTION_20261022 #3.
"""
import hashlib
import time
import numpy as np
from .dehaze import dehaze
from .clarity import clarity

VERSION = 'algorithmic-tools/20261022-v1'
TOOLS = {'dehaze':dehaze,'clarity':clarity}


def render(rgb_float01, actions):
    """Apply ordered {tool,strength,version,mask?} actions to finite sRGB [0,1].

    Mask arrays are HxW, finite [0,1], and use full-image analysis context.
    Both tool and exact version are required to prevent silent relabeling.
    The caller owns order; a common order is dehaze then clarity.
    """
    x = dehaze._input(rgb_float01)
    if not isinstance(actions,(list,tuple)):
        raise ValueError('actions must be an ordered list')
    prepared=[]
    # Validate all actions before doing any image work.
    for action in actions:
        if not isinstance(action,dict) or set(action)-{'tool','strength','version','mask'}:
            raise ValueError('action keys must be tool,strength,version,mask?')
        if not {'tool','strength','version'} <= set(action):
            raise ValueError('action requires tool,strength,version')
        tool=TOOLS.get(action['tool'])
        if tool is None or action['version'] != tool.VERSION:
            raise ValueError('unsupported tool or algorithm version')
        strength=float(action['strength'])
        if not np.isfinite(strength) or not -100 <= strength <= 100:
            raise ValueError('strength must be finite in [-100,100]')
        mask=action.get('mask')
        if mask is not None:
            mask=np.asarray(mask,np.float32)
            if mask.shape!=x.shape[:2] or not np.isfinite(mask).all() or mask.min()<0 or mask.max()>1:
                raise ValueError('mask must match HxW and be finite in [0,1]')
        prepared.append((action['tool'],tool,strength,mask))
    x=x.copy();log=[]
    for name,tool,strength,mask in prepared:
        start=time.perf_counter();x=tool.apply(x,strength,mask=mask)
        row={'tool':name,'version':tool.VERSION,'strength':strength,'seconds':time.perf_counter()-start}
        if mask is not None:
            row['mask']={'shape':list(mask.shape),'sha256_float32':hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),'coverage_mean':float(mask.mean()),'context':'full image; effect blended by mask'}
        log.append(row)
    return x,{'backend':VERSION,'actions':log,'units':'algorithmic strength, not native Lightroom units'}
