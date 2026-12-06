"""Source-disjoint natural colour-range-mask benchmark, v4. No render calls."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from common import SSD,jpeg_packet,dng_packet
from mask_check import with_children
from xmp_edit import minimal_packet
from range_chart import correction,FULL
from range_check import remap_range,wrap,effect_weight,mask_metrics,summarise
from range_v2.image_io import open_rgb
from range_v4.geometry import frame
JOBS=Path('/path/to/lr_x_20261018/range_v4_jobs')
JOBS.mkdir(exist_ok=True)
OUTPUT=SSD/'range_v4/processed'
OUTPUT.mkdir(exist_ok=True)
if not (JOBS/'processed').exists():(JOBS/'processed').symlink_to(OUTPUT,target_is_directory=True)
def write(name,data):
 p=JOBS/name
 if p.exists():assert p.read_bytes()==data
 else:p.write_bytes(data)
 return p
HERE=Path(__file__).parent

def build():
 sel=json.loads((HERE/'fresh_selection.json').read_text());jobs=[]
 for row in sel['families']:
  d=Path(row['directory']);receipts=json.loads((d/'source_receipts.json').read_text())
  for name,r in receipts.items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==r['sha256']
  before_xmp=(d/'before.xmp').read_bytes();jpg=(d/'before.jpg').read_bytes();raw=(d/'proxy.dng').read_bytes()
  fr=frame({'before_xmp':before_xmp,'proxy_path':d/'proxy.dng'})
  def add(domain,kind,child,**kw):
   if domain=='raw':data=dng_packet(raw,with_children(before_xmp,child) if child else before_xmp);ext='dng'
   else:
    pk=minimal_packet({'WhiteBalance':'As Shot'});data=jpeg_packet(jpg,with_children(pk,child) if child else pk)[0];ext='jpg'
   name=f'XRF4_{row["family_id"][:8]}_{kind}{kw.get("mask","")}_{domain}.{ext}'
   p=write(name,data);jobs.append({'job':p.name,'path':str(p),'source_sha256':hashlib.sha256(data).hexdigest(),'family':row['family_id'],'split':row['split'],'asset':row['asset_id'],'domain':domain,'kind':kind,**kw})
  for domain in ['raw','jpg']:
   add(domain,'noop',None);add(domain,'full',correction(FULL))
  for i,m in enumerate(row['masks']):
   xml=m['xml'];mapped=remap_range(xml,fr)
   info=dict(mask=i,mask_type=m['type'],range_xml=xml,range_xml_jpg=mapped,cropped=row.get('crop_label',False))
   add('raw','mask',correction(wrap(xml)),**info);add('jpg','mask',correction(wrap(mapped)),**info)
 for split in ['test']:
  out={'selection_sha256':hashlib.sha256((HERE/'fresh_selection.json').read_bytes()).hexdigest(),'jobs':[j for j in jobs if j['split']==split]}
  p=SSD/'jobs'/f'XRF4_{split}_manifest.json';s=json.dumps(out,indent=1)
  if p.exists():assert p.read_text()==s
  else:p.write_text(s)
  print(split,len(out['jobs']),'jobs',flush=True)

def families(split,verify=True):
 import numpy as np
 from PIL import Image
 from range_v2.image_io import open_rgb
 manifest=SSD/'jobs'/f'XRF4_{split}_manifest.json';js=json.loads(manifest.read_text())['jobs']
 rec=json.loads((SSD/'out'/f'XRF4_{split}_manifest_receipts.json').read_text())
 assert all(j['job'] in rec for j in js),'Incomplete batch; no partial score'
 if verify:
  for j in js:
   r=rec[j['job']]
   assert j['source_sha256']==r['source_sha256']
   for path,key in [('source','source_sha256'),('output','sha256')]:assert hashlib.sha256(Path(r[path]).read_bytes()).hexdigest()==r[key]
 groups={}
 for j in js:groups.setdefault(j['family'],[]).append(j)
 for family,jobs in sorted(groups.items()):
  ctl={(j['domain'],j['kind']):j for j in jobs if j['kind']!='mask'}
  ri=open_rgb(rec[ctl['raw','noop']['job']]['output']);bi=open_rgb(ctl['jpg','noop']['path'])
  aspect_error=abs(np.log((ri.width/ri.height)/(bi.width/bi.height)))
  assert aspect_error<=.02,f'Unresolved geometry {family}: {aspect_error}'
  size=(384,round(384*ri.height/ri.width))
  def load(j):
   im=open_rgb(rec[j['job']]['output']);im.load();return np.asarray(im.resize(size,Image.Resampling.LANCZOS))
  r0,rf,j0,jf=[load(ctl[d,k]) for d,k in [('raw','noop'),('raw','full'),('jpg','noop'),('jpg','full')]]
  rows=[]
  for j in jobs:
   if j['domain']!='raw' or j['kind']!='mask':continue
   jp=next(p for p in jobs if p['domain']=='jpg' and p['kind']=='mask' and p['mask']==j['mask'])
   rw,rv=effect_weight(load(j),r0,rf);jw,jv=effect_weight(load(jp),j0,jf)
   rows.append({'job':j,'xml':jp['range_xml_jpg'],'raw':rw,'jpg':jw,'valid':rv&jv})
  yield {'family':family,'source_path':ctl['jpg','noop']['path'],'before':np.asarray(bi.resize(size,Image.Resampling.LANCZOS)),'rows':rows,'aspect_error':float(aspect_error)}
if __name__=='__main__':build()
