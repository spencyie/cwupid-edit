"""Freeze source-disjoint natural-recipe dev/test selection before any v2 target renders."""
import json,sys,hashlib,datetime
from pathlib import Path
from fetch_fresh import ROOT,fetch_sources
HERE=Path(__file__).parent
scan=json.loads((ROOT/'metadata_scan.json').read_text());rows=[r for r in scan['candidates'] if r.get('masks')]
area=[r for r in rows if any(m['type']=='area' for m in r['masks'])]
point=[r for r in rows if all(m['type']=='point' for m in r['masks'])]
# The scan itself is in seeded hash order. Select every other area family for test, six total;
# six other area families plus six point families become new development. Eighteen points test.
chosen=[]
for split,group in [('dev',area[::2]+point[:6]),('test',area[1::2]+point[6:24])]:
 for r in group:chosen.append({**r,'split':split})
assert len({r['family_id'] for r in chosen})==len(chosen)
assert not ({r['family_id'] for r in chosen}&set(scan['excluded_families']))
p={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'selection':'seeded metadata order; 6 area + 6 point dev, 6 area + 18 point test; all supported natural masks per selected recipe retained','prior_test_status':'all 96 first-run masks now development, first-run frozen artifacts retained','metadata_sha256':hashlib.sha256((ROOT/'metadata_scan.json').read_bytes()).hexdigest(),'excluded_families':scan['excluded_families'],'families':chosen,'test_target_renders_at_selection':0}
f=HERE/'fresh_selection.json'
if f.exists():p=json.loads(f.read_text());chosen=p['families']
else:f.write_text(json.dumps(p,indent=2)+'\n')
print({s:{'families':sum(r['split']==s for r in chosen),'masks':sum(len(r['masks']) for r in chosen if r['split']==s),'area_masks':sum(m['type']=='area' for r in chosen if r['split']==s for m in r['masks'])} for s in ['dev','test']},flush=True)
fetch_sources(chosen)
