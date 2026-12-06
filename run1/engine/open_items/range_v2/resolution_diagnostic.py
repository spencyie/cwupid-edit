import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
import range_masks as legacy
from xtools_data import open_rgb
from common import SSD
HERE=Path(__file__).parent
for f in HERE.glob('tomography_????????.npz'):
 z=np.load(f);good=z['valid']&(z['error']<.01)&np.isfinite(z['coords']).all(-1);truth=z['coords'];group=f.stem[len('tomography_'):]
 js=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];j=next(j for j in js if j['group']==group and j['variant']=='noop');im=open_rgb(j['path'])
 for width in [384,768,1536,im.width]:
  src=np.array(im.resize((width,round(width*im.height/im.width)),Image.Resampling.LANCZOS));x=legacy.normalised_lab(src,space='d50',rgb_stretch='linear',lab_stretch=True,equalise=True)
  x=np.stack([np.array(Image.fromarray(x[...,i].astype(np.float32)).resize((truth.shape[1],truth.shape[0]),Image.Resampling.LANCZOS)) for i in range(3)],-1)
  print(group,width,'mae',np.mean(abs(x[good]-truth[good]),axis=0).tolist(),flush=True)
