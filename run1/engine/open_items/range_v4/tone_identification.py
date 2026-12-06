"""Infer upstream JPEG tone transform from neutral chart only; test on colours/photos."""
from metadata_diagnostics import *
from range_decode import calibrated_weights
from range_v2.tomography import group_data
from scipy.interpolate import PchipInterpolator
from skimage.color import lab2xyz

def run():
 r,src,_=group_data('chart');recs=json.loads((SSD/'out/XR4_manifest_receipts.json').read_text());r['identity']=rc.read_patches(recs['XR4_chart_all_identity.jpg']['output']);w=calibrated_weights(r)['identity'];ix=np.array([i*17*17+i*17+i for i in range(17)]);ys=w[ix]
 grid=np.linspace(0,1,100001);kern=(1-grid)**2*(1+2*grid);distance=.84*np.interp(np.nan_to_num(ys),kern[::-1],grid[::-1]);L=.5+np.where(np.arange(17)<10,-1,1)*distance;L[0]=0;L[-1]=1
 desired=lab2xyz(np.c_[L*100,np.zeros((17,2))],illuminant='D50')[:,1];inputs=dec(rc.LEVELS/255);tone=PchipInterpolator(inputs,desired)
 (HERE/'neutral_tone.json').write_text(json.dumps(dict(purpose='development neutral-only measurement, does not use colour/photo targets',input_linear=inputs.tolist(),output_linear=desired.tolist(),inferred_L=L.tolist(),width=.84),indent=2)+'\n');print('tone',list(zip(rc.LEVELS.tolist(),L.tolist(),desired.tolist())),flush=True)
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];rec=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');m=parse(Path(rec[j['job']]['output']).read_bytes());z=np.load(P/'range_v2'/f'tomography_{g}.npz');good=z['valid']&(z['error']<.01)&np.isfinite(z['coords']).all(-1);shape=z['source'].shape;xyz=source_xyz(j['path'],None if g=='chart' else (shape[1],shape[0]));xyz=rc.read_patches(xyz*255) if g=='chart' else xyz;res=[]
  for space,style in itertools.product(['prophoto','srgb'],['channels','luminance']):
   mat=MPro if space=='prophoto' else M50;lin=xyz@np.linalg.inv(mat).T
   if style=='channels':lin=tone(np.clip(lin,0,1))
   else:lin=lin*(tone(np.clip(xyz[...,1],0,1))/np.maximum(xyz[...,1],1e-9))[...,None]
   lin=np.clip((lin-m['RGBMin'])/(m['RGBMax']-m['RGBMin']),0,1);lab=xyz2lab(lin@mat.T,illuminant='D50');x=(lab+[0,128,128])/[100,256,256];x=(x-m['LabMin'])/(m['LabMax']-m['LabMin']);x[...,0]=np.interp(x[...,0],*m['LumEq'].T);err=np.mean(abs(x[good]-z['coords'][good]),axis=0);res.append(dict(space=space,style=style,mae=err.tolist(),total=float(err.mean())))
  res.sort(key=lambda x:x['total']);out.append(dict(group=g,results=res));print(g,res,flush=True)
 (HERE/'tone_identification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
