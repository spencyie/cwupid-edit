"""Development-only identification using Lightroom's exported RangeMaskMapInfo."""
from pathlib import Path
import sys,json,re,itertools,io
import numpy as np
from PIL import Image,ImageCms
from skimage.color import xyz2lab
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P.parent)]
from common import SSD
import range_chart as rc
from range_v2.image_io import open_rgb
HERE=Path(__file__).parent
M50=np.array([[.4360747,.3850649,.1430804],[.2225045,.7168786,.0606169],[.0139322,.0971045,.7141733]])
MS=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
MP=np.array([[.4865709,.2656677,.1982173],[.2289746,.6917385,.0792869],[0,.0451134,1.0439444]])
MPro=np.array([[.7976749,.1351917,.0313534],[.2880402,.7118741,.0000857],[0,0,.82521]])

def parse(data):
 text=data.decode('latin1') if isinstance(data,bytes) else data
 at=text.find('<crs:RangeMaskMapInfo');assert at>=0
 text=text[at:];out={k:np.array(list(map(float,re.search(r'crs:'+k+r'="([^"]+)"',text)[1].split()))) for k in ['RGBMin','RGBMax','LabMin','LabMax']}
 block=re.search(r'<crs:LumEq>(.*?)</crs:LumEq>',text,re.S)[1]
 out['LumEq']=np.array([list(map(float,s.split())) for s in re.findall(r'<rdf:li>(.*?)</rdf:li>',block)])
 return out

def dec(x):return np.where(x>.04045,((np.maximum(x,0)+.055)/1.055)**2.4,x/12.92)
def enc(x):return np.where(x>.0031308,1.055*np.maximum(x,0)**(1/2.4)-.055,12.92*x)
def source_xyz(path,size=None):
 im=Image.open(path);desc=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))) if im.info.get('icc_profile') else 'sRGB'
 if size:im=im.resize(size,Image.Resampling.LANCZOS)
 x=np.asarray(im).astype(float)/255;mat=MP if 'Display P3' in desc else MS
 return dec(x)@mat.T@np.linalg.inv(MS).T@M50.T

def run():
 jobs=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];receipts=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());result=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in jobs if j['group']==g and j['variant']=='point_0');meta=parse(Path(receipts[j['job']]['output']).read_bytes());z=np.load(P/'range_v2'/f'tomography_{g}.npz');good=z['valid']&(z['error']<.01)&np.isfinite(z['coords']).all(-1)
  shape=z['source'].shape;xyz=source_xyz(j['path'],None if g=='chart' else (shape[1],shape[0]));xyz=rc.read_patches(xyz*255) if g=='chart' else xyz
  rows=[]
  for space,encoding,abden,rgbnorm,labnorm in itertools.product(['srgb','prophoto'],['linear','gamma','srgb'],[255,256],[True,False],[True,False]):
   mat=M50 if space=='srgb' else MPro;lin=xyz@np.linalg.inv(mat).T
   v=lin if encoding=='linear' else (enc(lin) if encoding=='srgb' else np.maximum(lin,0)**(1/(1.8 if space=='prophoto' else 2.2)))
   if rgbnorm:v=np.clip((v-meta['RGBMin'])/(meta['RGBMax']-meta['RGBMin']),0,1)
   lin=v if encoding=='linear' else (dec(v) if encoding=='srgb' else np.maximum(v,0)**(1.8 if space=='prophoto' else 2.2))
   lab=xyz2lab(lin@mat.T,illuminant='D50');x=(lab+[0,128,128])/[100,abden,abden]
   if labnorm:x=(x-meta['LabMin'])/(meta['LabMax']-meta['LabMin'])
   x[...,0]=np.interp(x[...,0],*meta['LumEq'].T)
   err=np.mean(abs(x[good]-z['coords'][good]),axis=0);rows.append(dict(space=space,encoding=encoding,abden=abden,rgbnorm=rgbnorm,labnorm=labnorm,mae=err.tolist(),total=float(err.mean())))
  rows.sort(key=lambda x:x['total']);result.append(dict(group=g,n=int(good.sum()),metadata={k:v.tolist() for k,v in meta.items()},results=rows));print(g,rows[:4],flush=True)
 (HERE/'metadata_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
