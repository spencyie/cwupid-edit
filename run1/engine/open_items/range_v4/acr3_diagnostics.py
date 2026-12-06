"""Test published ACR3 inverse against development probes, no fit parameters."""
from metadata_diagnostics import *
TABLE=np.array(json.loads((HERE/'vendor/acr3_curve.json').read_text())['values'])
def inv(x):return np.interp(np.clip(x,0,1),TABLE,np.linspace(0,1,len(TABLE)))
def tone(x,style):
 if style=='channels':return inv(x)
 lo=x.min(-1);hi=x.max(-1);l=inv(lo);h=inv(hi)
 if style=='hue':return l[...,None]+(x-lo[...,None])*( (h-l)/np.maximum(hi-lo,1e-12) )[...,None]
 if style=='max':return x*(h/np.maximum(hi,1e-12))[...,None]

def run():
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];rec=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');m=parse(Path(rec[j['job']]['output']).read_bytes());z=np.load(P/'range_v2'/f'tomography_{g}.npz');good=z['valid']&(z['error']<.01)&np.isfinite(z['coords']).all(-1);shape=z['source'].shape;xyz=source_xyz(j['path'],None if g=='chart' else (shape[1],shape[0]));xyz=rc.read_patches(xyz*255) if g=='chart' else xyz;res=[]
  for space,style in itertools.product(['prophoto','srgb'],['channels','hue','max']):
   mat=MPro if space=='prophoto' else M50;lin=tone(xyz@np.linalg.inv(mat).T,style);lin=np.clip((lin-m['RGBMin'])/(m['RGBMax']-m['RGBMin']),0,1);lab=xyz2lab(lin@mat.T,illuminant='D50');x=(lab+[0,128,128])/[100,256,256];x=(x-m['LabMin'])/(m['LabMax']-m['LabMin']);x[...,0]=np.interp(x[...,0],*m['LumEq'].T);err=np.mean(abs(x[good]-z['coords'][good]),axis=0);res.append(dict(space=space,style=style,mae=err.tolist(),total=float(err.mean())))
  res.sort(key=lambda x:x['total']);out.append(dict(group=g,results=res));print(g,res,flush=True)
 (HERE/'acr3_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
