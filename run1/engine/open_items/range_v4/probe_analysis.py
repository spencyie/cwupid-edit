"""Independent-width recovery from old photo sources with non-cospherical centres."""
from metadata_diagnostics import *
from range_v2.tomography import group_data,invert
from range_decode import calibrated_weights

def run():
 jobs=json.loads((SSD/'jobs/XR4_manifest.json').read_text())['jobs'];rec=json.loads((SSD/'out/XR4_manifest_receipts.json').read_text());out=[]
 for g in ['051907ac','561ab1d9','3f8b4e7a']:
  r,src,shape=group_data(g);cs=list(itertools.product([.25,.75],repeat=3));names=[f'point_{i}' for i in range(8)]
  for j in jobs:
   if j['group']!=g:continue
   im=open_rgb(rec[j['job']]['output']).resize((shape[1],shape[0]),Image.Resampling.LANCZOS);r[j['variant']]=np.asarray(im).reshape(-1,3)/255;cs.append(j['centre']);names.append(j['variant'])
  w=calibrated_weights(r);yy=np.stack([w[n] for n in names]);x,width,err,valid=invert(cs,yy[:,::16]);good=valid&(err<.005)&(width>.5)&(width<1.2);wm=float(np.median(width[good]));row=dict(group=g,independent_width=wm,width_percentiles=np.percentile(width[good],[10,50,90]).tolist(),valid=int(good.sum()),samples=len(valid),error_percentiles=np.nanpercentile(err,[50,90,99]).tolist());out.append(row);print(row,flush=True)
  xx,_,ee,vv=invert(cs,yy,wm);arr=SSD/'range_v4'/f'tomography_{g}.npz';np.savez_compressed(arr,coords=xx.reshape(*shape,3),width=wm,error=ee.reshape(shape),valid=vv.reshape(shape),source=src)
 (HERE/'independent_widths.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
