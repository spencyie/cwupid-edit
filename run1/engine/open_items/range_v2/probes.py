"""Versioned development-only chart and old-family tomography measurements."""
import sys,json,hashlib,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import range_chart as rc
from common import SSD,jpeg_packet
from xmp_edit import minimal_packet
from mask_check import with_children
ROOT=SSD/'range_v2';JOBS=Path('/path/to/lr_x_20261018/range_v2_jobs')
JOBS.mkdir(exist_ok=True);(ROOT/'processed').mkdir(exist_ok=True)
if not (JOBS/'processed').exists():(JOBS/'processed').symlink_to(ROOT/'processed',target_is_directory=True)

def write(name,b):
 p=JOBS/name
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return p

def build():
 alljobs=[]
 def batch(tag,data,variants):
  for i,(name,ch) in enumerate(variants):
   pk=minimal_packet({'WhiteBalance':'As Shot'})
   if ch:pk=with_children(pk,ch)
   p=write(f'XR3_{tag}_{i:02d}_{name}.jpg',jpeg_packet(data,pk)[0])
   alljobs.append({'job':p.name,'path':str(p),'group':tag,'variant':name})
 refs=[('noop',None)]+[(f'full_a{int(a*100)}',rc.correction(rc.FULL,a)) for a in [.25,.5,.75,1]]
 variants=refs+[(f'point_{i}',rc.correction(rc.points([(*c,.5,.5)],.8))) for i,c in enumerate(itertools.product([.2,.5,.8],repeat=3))]
 variants += [(f'lav_{int(a*100)}',rc.correction(rc.area(.5,.5,rc.LAVENDER,a))) for a in [0,.25,.5,.75,1]]
 chart_path=JOBS/'XR3_chart_00_noop.jpg'
 batch('chart',chart_path.read_bytes() if chart_path.exists() else rc.chart(),variants)
 old=json.loads((SSD/'jobs/XRS2_manifest.json').read_text())['jobs']
 for prefix in ['051907ac','561ab1d9','3f8b4e7a']:
  j=next(j for j in old if j['asset'].startswith(prefix) and j['kind']=='noop' and j['domain']=='jpg')
  variants=refs+[(f'point_{i}',rc.correction(rc.points([(*c,.5,.5)],.8))) for i,c in enumerate(itertools.product([.25,.75],repeat=3))]
  batch(prefix,Path(j['path']).read_bytes(),variants)
 p=SSD/'jobs/XR3_manifest.json';payload=json.dumps({'purpose':'development only; chart and three already-opened first-run families','jobs':alljobs},indent=1)
 if p.exists():assert p.read_text()==payload
 else:p.write_text(payload)
 print(len(alljobs),'development probes',flush=True)
if __name__=='__main__':build()
