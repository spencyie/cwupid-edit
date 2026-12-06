"""Independent XR3 Refine measurements for old vs corrected area geometry."""
import json
import numpy as np
from tomography import HERE,group_data
from range_decode import calibrated_weights
import range_chart as rc,range_masks as old
from decoder import area_distance
r,src,shape=group_data('chart');w=calibrated_weights(r);z=np.load(HERE/'tomography_chart.npz');good=z['valid']&(z['error']<.008)&np.isfinite(z['coords']).all(1);x=z['coords'][good]
# Refine .8 point tomography estimates this common scale; no area target is fitted.
scale=float(z['width'])/.84;rows=[]
for amount in [0,.25,.5,.75,1]:
 truth=w[f'lav_{int(amount*100)}'][good];width=scale*(.2+.8*amount);out={'amount':amount,'pixels':int(good.sum())}
 for name,d in [('old_swept_balls',old.tube_distance(x,rc.LAVENDER,1)),('luminance_cross_section',area_distance(x,rc.LAVENDER,1))]:
  t=np.clip(1-d/width,0,1);p=t*t*(3-2*t);out[name]={'mae':float(np.mean(abs(p-truth))),'rmse':float(np.sqrt(np.mean((p-truth)**2))),'corr':float(np.corrcoef(p,truth)[0,1])}
 rows.append(out)
(HERE/'chart_verification.json').write_text(json.dumps({'independent_luminance_geometry_check':True,'point_derived_width_scale':scale,'rows':rows},indent=2)+'\n');print(json.dumps(rows),flush=True)
