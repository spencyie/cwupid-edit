"""All previously opened qualification sets are development only for v4."""
from pathlib import Path
import sys,json,hashlib,datetime
import numpy as np
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P.parent)]
from common import SSD
HERE=Path(__file__).parent;CACHE=SSD/'range_v4/development_cache'

def families():
 for p in sorted(CACHE.glob('*.npz')):
  z=np.load(p);meta=json.loads(str(z['metadata']));rows=[{**m,'raw':z[f'raw{i}'],'jpg':z[f'jpg{i}'],'valid':z[f'valid{i}']} for i,m in enumerate(meta)]
  yield dict(family=meta[0]['job']['family'],before=z['before'],rows=rows,cache=str(p))

def prepare():
 from range_v3.fresh_benchmark import families as v3families
 CACHE.mkdir(parents=True,exist_ok=True)
 for p in (SSD/'range_v3/development_cache').glob('*.npz'):
  if not (CACHE/p.name).exists():(CACHE/p.name).symlink_to(p)
 for f in v3families('test'):
  p=CACHE/f'v3_test_{f["family"]}.npz'
  if p.exists():continue
  arrays={'before':f['before']};meta=[]
  for i,r in enumerate(f['rows']):
   for k in ['raw','jpg','valid']:arrays[f'{k}{i}']=r[k]
   meta.append({'xml':r['xml'],'job':r['job']})
  arrays['metadata']=json.dumps(meta);np.savez_compressed(p,**arrays)
  print('cached',f['family'],flush=True)
 rows=[dict(family=f['family'],split='val' if int(hashlib.sha256(('v4-development|'+f['family']).encode()).hexdigest(),16)%4==0 else 'fit',masks=len(f['rows']),cache=f['cache']) for f in families()]
 (HERE/'development_manifest.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),prior_test_status='All V1,V2,V3 targets are explicitly development only; immutable failed qualifications retained.',families=rows),indent=2)+'\n')
 print(len(rows),'families',sum(r['masks'] for r in rows),'masks',flush=True)
if __name__=='__main__':prepare()
