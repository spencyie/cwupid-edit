"""Independent identity-metadata chart verification of the fixed upstream transform."""
from metadata_diagnostics import *
from range_v2.tomography import group_data,invert
from range_decode import calibrated_weights
from range_v4.normalization import working_rgb,MPRO

def main():
 r,src,shape=group_data('chart');r={k:v for k,v in r.items() if not k.startswith('point_')};cs=list(itertools.product([.2,.5,.8],repeat=3))
 for prefix in ['XR4','XR4I']:
  js=json.loads((SSD/'jobs'/f'{prefix}_manifest.json').read_text())['jobs'];rec=json.loads((SSD/'out'/f'{prefix}_manifest_receipts.json').read_text())
  for j in js:
   if j['group']!='chart' or (prefix=='XR4' and j['variant']!='all_identity'):continue
   name='point_13' if prefix=='XR4' else j['variant'];r[name]=rc.read_patches(np.asarray(open_rgb(rec[j['job']]['output'])))
 w=calibrated_weights(r);yy=np.stack([w[f'point_{i}'] for i in range(27)]);x,width,e,v=invert(cs,yy);good=v&(e<.004)&(width>.7)&(width<1);wm=float(np.median(width[good]));x,_,e,v=invert(cs,yy,wm);good=v&(e<.01)&np.isfinite(x).all(-1)
 lin=rc.read_patches(working_rgb(src)*255);pred=(xyz2lab(lin@MPRO.T,illuminant='D50')+[0,128,128])/[100,256,256]
 error=abs(pred[good]-x[good]);out=dict(independent_width=wm,valid=int(good.sum()),patches=len(v),coordinate_mae=error.mean(0).tolist(),total_coordinate_mae=float(error.mean()),coordinate_error_percentiles=np.percentile(error,[50,90,99]).tolist(),fitted_parameters=0,transform='inverse published ACR3 in linear ProPhoto, hue preserving, D50 Lab / [100,256,256]')
 target=SSD/'range_v4/tomography_identity.npz';np.savez_compressed(target,coords=x,error=e,valid=v,source=src,predicted=pred,width=wm);out['array']=str(target);out['array_sha256']=__import__('hashlib').sha256(target.read_bytes()).hexdigest();(HERE/'identity_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
