from metadata_diagnostics import *
from scipy.optimize import least_squares

def run():
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];receipts=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');m=parse(Path(receipts[j['job']]['output']).read_bytes());z=np.load(P/'range_v2'/f'tomography_{g}.npz');good=z['valid']&(z['error']<.004)&np.isfinite(z['coords']).all(-1);shape=z['source'].shape;xyz=source_xyz(j['path'],None if g=='chart' else (shape[1],shape[0]));xyz=rc.read_patches(xyz*255) if g=='chart' else xyz;xyz=xyz[good][::max(1,int(good.sum())//2000)];target=z['coords'][good][::max(1,int(good.sum())//2000)];res=[]
  for space,mat in [('srgb',M50),('prophoto',MPro),('p3',M50@np.linalg.inv(MS)@MP)]:
   base=xyz@np.linalg.inv(mat).T
   def pred(p):
    rgb=np.clip((base*np.exp(p[:3])+p[3:6]-m['RGBMin'])/(m['RGBMax']-m['RGBMin']),0,1)
    lab=xyz2lab(rgb@mat.T,illuminant='D50');x=(lab+[0,128,128])/[100,256,256];x=(x-m['LabMin'])/(m['LabMax']-m['LabMin']);x[...,0]=np.interp(x[...,0],*m['LumEq'].T);return x
   fit=least_squares(lambda p:(pred(p)-target).ravel(),[-.693]*3+[0]*3,max_nfev=100,bounds=([-2]*3+[-.1]*3,[2]*3+[.1]*3));err=np.mean(abs(pred(fit.x)-target),0);res.append(dict(space=space,gain=np.exp(fit.x[:3]).tolist(),offset=fit.x[3:].tolist(),mae=err.tolist()))
  out.append(dict(group=g,results=res));print(g,res,flush=True)
 (HERE/'metadata_gain_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
