"""Infer RGB-statistics sampling from previously rendered chart/photo sources."""
from metadata_diagnostics import *

def resizef(x,size,method):return np.stack([np.asarray(Image.fromarray(x[...,c].astype(np.float32)).resize(size,method)) for c in range(3)],-1)
def run():
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];rec=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');m=parse(Path(rec[j['job']]['output']).read_bytes());im=Image.open(j['path']);desc=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])));mat=MP if 'Display P3' in desc else MS
  im.thumbnail((1600,1600),Image.Resampling.LANCZOS);native=np.asarray(im).astype(float)/255;xyz=dec(native)@mat.T@np.linalg.inv(MS).T@M50.T;rows=[]
  for width,method,domain in itertools.product([16,24,32,48,64,96,128,192,256,384,512,768],[Image.Resampling.BOX,Image.Resampling.BILINEAR,Image.Resampling.BICUBIC,Image.Resampling.LANCZOS],['linear','encoded']):
   size=(width,round(width*im.height/im.width))
   sample=resizef(xyz,size,method) if domain=='linear' else dec(resizef(native,size,method))@mat.T@np.linalg.inv(MS).T@M50.T
   for space,mt in [('srgb',M50),('prophoto',MPro),('p3',M50@np.linalg.inv(MS)@MP)]:
    rgb=sample@np.linalg.inv(mt).T;lo=rgb.min((0,1));hi=rgb.max((0,1));err=float(np.mean(abs(lo-m['RGBMin'])+abs(hi-m['RGBMax'])));rows.append(dict(width=width,method=method.name,domain=domain,space=space,lo=lo.tolist(),hi=hi.tolist(),error=err))
  rows.sort(key=lambda r:r['error']);out.append(dict(group=g,results=rows));print(g,rows[:4],flush=True)
 (HERE/'stats_identification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
