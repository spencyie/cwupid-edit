"""Test marker-response assumptions against independent chart geometry."""
from metadata_diagnostics import *
from range_v2.tomography import group_data,invert
from range_decode import calibrated_weights
from scipy.optimize import least_squares

def run():
 r,src,_=group_data('chart');cs=np.array(list(itertools.product([.2,.5,.8],repeat=3)));names=[f'point_{i}' for i in range(27)];controls=calibrated_weights(r);out=[]
 for kind in ['calibrated','logY','linearY','sRGB']:
  if kind=='calibrated':w=np.stack([controls[n] for n in names])
  else:
   v={n:(rc.lum(x) if kind=='linearY' else (np.log(rc.lum(x)) if kind=='logY' else np.mean(x,axis=-1))) for n,x in r.items()};w=np.stack([(v[n]-v['noop'])/(v['full_a100']-v['noop']+1e-9) for n in names])
  # bounded chart sample for independent free-width trilateration.
  w=w[:,::3];x,width,e,valid=invert(cs,w);good=valid&(width>.1)&(width<3)
  res=dict(response=kind,n=int(good.sum()),width=np.nanpercentile(width[good],[10,50,90]).tolist(),error=np.nanpercentile(e[good],[10,50,90]).tolist());out.append(res);print(res,flush=True)
 (HERE/'response_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
