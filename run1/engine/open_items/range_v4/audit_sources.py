import json,sys,hashlib,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from range_v2.image_io import open_rgb
from common import PILOT,SSD
HERE=Path(__file__).parent
sel=json.loads((HERE/'fresh_selection.json').read_text());old=set();fresh={};duplicates=[]
for p in (PILOT/'data/records').glob('*.json'):
 r=json.loads(p.read_text())
 for f in r.get('files',[]):
  h=(f.get('receipt') or {}).get('sha256')
  if h and f.get('role') in ['source_proxy_dng','preview_before']:old.add(h)
prior={'families':sum([json.loads((HERE.parent/v/'fresh_selection.json').read_text())['families'] for v in ['range_v2','range_v3']],[])}
for row in prior['families']:
 rs=json.loads((Path(row['directory'])/'source_receipts.json').read_text())
 old.update(rs[name]['sha256'] for name in ['before.jpg','proxy.dng'])
for row in sel['families']:
 d=Path(row['directory']);rs=json.loads((d/'source_receipts.json').read_text())
 for name in ['proxy.dng','before.jpg']:
  h=rs[name]['sha256'];assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h
  if h in old:duplicates.append([row['family_id'],'pilot',name])
  if h in fresh:duplicates.append([row['family_id'],fresh[h],name])
  fresh[h]=row['family_id']
 assert row['family_id'] not in sel['excluded_families']
# Image hashes are a diagnostic, not an after-the-fact exclusion rule.
def dh(p):
 a=np.array(open_rgb(p).convert('L').resize((9,8),Image.Resampling.LANCZOS));return a[:,1:]>a[:,:-1]
freshhash={r['family_id']:dh(Path(r['directory'])/'before.jpg') for r in sel['families']}
oldjobs=json.loads((SSD/'jobs/XRS2_manifest.json').read_text())['jobs'];oldhash={j['family']:dh(j['path']) for j in oldjobs if j['kind']=='noop' and j['domain']=='jpg'}
oldhash.update({r['family_id']:dh(Path(r['directory'])/'before.jpg') for r in prior['families']})
nearest={f:min((int(np.count_nonzero(h!=ho)),fo) for fo,ho in oldhash.items()) for f,h in freshhash.items()}
within=[(a,b,int(np.count_nonzero(freshhash[a]!=freshhash[b]))) for a,b in itertools.combinations(freshhash,2)]
out={'families':len(sel['families']),'source_roles_sha256_verified':len(fresh),'excluded_pilot_families':len(sel['excluded_families']),'exact_source_duplicates':duplicates,'nearest_old_dhash':nearest,'fresh_pairs_hamming_at_most_4':[r for r in within if r[2]<=4],'test_target_outputs_read':0}
assert not duplicates,'Fresh sources duplicate earlier data'
(HERE/'source_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
