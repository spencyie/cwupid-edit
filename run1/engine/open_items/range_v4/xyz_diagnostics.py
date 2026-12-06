"""Identify placement of recorded RGB normalization from old chart probes only."""
import metadata_diagnostics as md
from metadata_diagnostics import *
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline

def run():
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];receipts=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');meta=parse(Path(receipts[j['job']]['output']).read_bytes());z=np.load(P/'range_v2'/f'tomography_{g}.npz');good=z['valid']&(z['error']<.004)&np.isfinite(z['coords']).all(-1)
  shape=z['source'].shape;xyz=source_xyz(j['path'],None if g=='chart' else (shape[1],shape[0]));xyz=rc.read_patches(xyz*255) if g=='chart' else xyz
  xyz=xyz[good][::max(1,int(good.sum())//4000)];target=z['coords'][good][::max(1,int(good.sum())//4000)];rows=[]
  mats={'srgb':M50,'prophoto':MPro,'p3':M50@np.linalg.inv(MS)@MP,'xyz':np.diag([.96422,1,.82521])}
  for inp,outp,ing,outg in itertools.product(mats,mats,[1,1/1.8,1/2.2,2.2],[1,1.8,2.2,1/2.2]):
   rgb=np.maximum(xyz@np.linalg.inv(mats[inp]).T,0)**ing
   rgb=np.clip((rgb-meta['RGBMin'])/(meta['RGBMax']-meta['RGBMin']),0,1)**outg
   lab=xyz2lab(rgb@mats[outp].T,illuminant='D50');x=(lab+[0,128,128])/[100,256,256];x=(x-meta['LabMin'])/(meta['LabMax']-meta['LabMin']);x[...,0]=np.interp(x[...,0],*meta['LumEq'].T)
   err=np.mean(abs(x-target),axis=0);rows.append(dict(inp=inp,outp=outp,ing=ing,outg=outg,mae=err.tolist(),total=float(err.mean())))
  rows.sort(key=lambda r:r['total']);out.append(dict(group=g,results=rows));print(g,rows[:4],flush=True)
 (HERE/'xyz_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
