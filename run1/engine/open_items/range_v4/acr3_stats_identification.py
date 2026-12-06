"""Compare predicted statistics to native metadata on four old probe images."""
from metadata_diagnostics import *
from acr3_diagnostics import tone
from stats_identification import resizef
from normalization import equalisation_curve

def run():
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];rec=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');m=parse(Path(rec[j['job']]['output']).read_bytes());im=Image.open(j['path']);desc=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])));mt=MP if 'Display P3' in desc else MS
  original=im.size;level=max(0,int(np.ceil(np.log2(max(im.size)/128)))-1);pyr=tuple(int(np.ceil(v/2**level)) for v in im.size)
  im.thumbnail((1600,1600),Image.Resampling.LANCZOS);native=np.asarray(im).astype(float)/255;transform=mt.T@np.linalg.inv(MS).T@M50.T@np.linalg.inv(MPro).T;lin=dec(native)@transform;inv=tone(lin,'hue');res=[]
  for w,method,domain,pct in itertools.product(sorted(set([pyr[0],128,192,256,384])),[Image.Resampling.BOX,Image.Resampling.BILINEAR,Image.Resampling.LANCZOS],['encoded','linear','inverse'],[0,1/4096]):
   size=(w,round(w*im.height/im.width))
   if domain=='encoded':sample=tone(dec(resizef(native,size,method))@transform,'hue')
   elif domain=='linear':sample=tone(resizef(lin,size,method),'hue')
   else:sample=resizef(inv,size,method)
   sample=np.clip(sample,0,1);lo,hi=np.percentile(sample,[pct*100,100-pct*100],axis=(0,1));err=float(np.mean(abs(lo-m['RGBMin'])+abs(hi-m['RGBMax'])))
   rgb=np.clip((sample-lo)/np.maximum(hi-lo,1e-8),0,1);lab=(xyz2lab(rgb@MPro.T,illuminant='D50')+[0,128,128])/[100,256,256];l0,l1=np.percentile(lab,[pct*100,100-pct*100],axis=(0,1));lerr=float(np.mean(abs(l0-m['LabMin'])+abs(l1-m['LabMax'])));leq=equalisation_curve(np.clip((lab[...,0]-l0[0])/max(l1[0]-l0[0],1e-8),0,1));eqerr=float(np.mean(abs(np.interp(m['LumEq'][:,0],*leq)-m['LumEq'][:,1])))
   res.append(dict(width=w,method=method.name,domain=domain,clip=pct,rgb_error=err,lab_error=lerr,curve_error=eqerr,total=err+lerr+eqerr,lo=lo.tolist(),hi=hi.tolist()))
  res.sort(key=lambda r:r['total']);out.append(dict(group=g,original=original,pyramid=pyr,results=res));print(g,original,pyr,res[:4],flush=True)
 (HERE/'acr3_stats_identification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
