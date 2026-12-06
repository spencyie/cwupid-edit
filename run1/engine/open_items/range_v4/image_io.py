"""Keep the source ICC gamut for normalization; expose its profile explicitly."""
import io
from pathlib import Path
import numpy as np
from PIL import Image,ImageCms

def load_input(path,width=384,stats_max_side=192,method='BILINEAR',height=None):
    with Image.open(path) as im:
        icc=im.info.get('icc_profile')
        desc=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip() if icc else 'sRGB (untagged)'
        if 'Display P3' in desc:space='display_p3'
        elif 'sRGB' in desc:space='srgb'
        else:raise ValueError('Unqualified ICC profile: '+desc)
        im=im.convert('RGB');size=(width,height if height is not None else max(1,round(width*im.height/im.width)))
        output=np.asarray(im.resize(size,Image.Resampling.LANCZOS))
        factor=min(1,stats_max_side/max(im.size));ss=tuple(max(1,round(v*factor)) for v in im.size)
        stats=np.asarray(im.resize(ss,getattr(Image.Resampling,method)))
    return dict(rgb=output,statistics_rgb=stats,colour_space=space,source=str(path))
