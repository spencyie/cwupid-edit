"""Invert old exported normalization to diagnose the RGB working transform."""
from metadata_diagnostics import *
from skimage.color import lab2xyz
from scipy.optimize import least_squares

def run():
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];receipts=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');meta=parse(Path(receipts[j['job']]['output']).read_bytes());z=np.load(P/'range_v2'/f'tomography_{g}.npz');good=z['valid']&(z['error']<.004)&np.isfinite(z['coords']).all(-1)
  shape=z['source'].shape;xyz=source_xyz(j['path'],None if g=='chart' else (shape[1],shape[0]));xyz=rc.read_patches(xyz*255) if g=='chart' else xyz
  xyz=xyz[good][::max(1,int(good.sum())//4000)];target=z['coords'][good][::max(1,int(good.sum())//4000)].copy();target[:,0]=np.interp(target[:,0],meta['LumEq'][:,1],meta['LumEq'][:,0]);lab=(target*(meta['LabMax']-meta['LabMin'])+meta['LabMin'])*[100,256,256]-[0,128,128]
  desired_xyz=lab2xyz(lab,illuminant='D50');rows=[]
  for space,mat in [('srgb',M50),('prophoto',MPro),('p3',M50@np.linalg.inv(MS)@MP)]:
   inferred=desired_xyz@np.linalg.inv(mat).T;inferred=inferred*(meta['RGBMax']-meta['RGBMin'])+meta['RGBMin'];source=xyz@np.linalg.inv(mat).T
   A=np.c_[source,np.ones(len(source))];coef=np.linalg.lstsq(A,inferred,rcond=None)[0];err=float(np.mean(abs(A@coef-inferred)));rows.append(dict(space=space,mae=err,matrix=coef.tolist(),source_percentiles=np.percentile(source,[1,50,99],axis=0).tolist(),inferred_percentiles=np.percentile(inferred,[1,50,99],axis=0).tolist()))
  out.append(dict(group=g,results=rows));print(g,rows,flush=True)
 (HERE/'inverse_metadata_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
