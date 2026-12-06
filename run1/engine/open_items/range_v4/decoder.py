"""Recovered colour-range normalization and independently measured area geometry."""
import json
from pathlib import Path
import numpy as np
import range_masks as legacy
from range_v2.decoder import area_distance
from range_v4.normalization import normalised_lab
from range_v4.image_io import load_input

def selection_from_coords(model,coords,config):
    distances=[np.linalg.norm(coords-np.asarray(p[:3]),axis=-1) for p in model['points']]
    distances.extend(area_distance(coords,a['comps']) for a in model['areas'])
    width=config['width_base']+model['amount']*config['width_amount']
    gamma=config['response_gamma']
    if not np.isfinite(width) or width<=0 or not np.isfinite(gamma) or gamma<=0:
        raise ValueError('Invalid colour-range response')
    t=np.clip(1-np.minimum.reduce(distances)/width,0,1)
    return (t*t*(3-2*t))**gamma

def weight_map(xml,rgb,config=None,*,colour_space='srgb',statistics_rgb=None,invert=False):
    """Approximate one Version-3 point/area component, as an HxW float32 map.

    rgb and optional original-image statistics_rgb are uint8 HxWx3 arrays in
    the explicitly named sRGB or Display P3 profile. Use weight_map_file to
    preserve an embedded supported ICC profile and original-image statistics.
    Inner crs:Invert is ignored as measured natively; outer MaskInverted is
    supplied explicitly. Multipoint/flagged/multiple-area models are rejected.
    """
    if config is None:config=json.loads(Path(__file__).with_name('model.json').read_text())
    rgb=np.asarray(rgb)
    for arr in [rgb]+([] if statistics_rgb is None else [np.asarray(statistics_rgb)]):
        if arr.dtype!=np.uint8 or arr.ndim!=3 or arr.shape[-1]!=3 or min(arr.shape[:2])==0:
            raise ValueError('Expected nonempty HxWx3 uint8 input')
    model=legacy.parse(xml)
    if len(model['areas'])>1:raise NotImplementedError('Multiple area models are not qualified')
    c=config['calibration'];x=normalised_lab(rgb,colour_space=colour_space,statistics_rgb=statistics_rgb,**c['normalisation'])
    x=x*np.asarray(c['scale'])+np.asarray(c['offset'])
    result=selection_from_coords(model,x,c)
    return (1-result if invert else result).astype(np.float32)

def weight_map_file(xml,path,config=None,*,width=384,height=None,invert=False):
    """Profile-preserving file entry point; qualification uses width=384."""
    if config is None:config=json.loads(Path(__file__).with_name('model.json').read_text())
    n=config['calibration']['normalisation']
    inp=load_input(path,width=width,height=height,stats_max_side=n['stats_width'],method=n['method'])
    return weight_map(xml,inp['rgb'],config,colour_space=inp['colour_space'],statistics_rgb=inp['statistics_rgb'],invert=invert)
