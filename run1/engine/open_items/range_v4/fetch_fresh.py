"""Read-only bounded metadata scan; source-disjoint new v4 qualification."""
from pathlib import Path
import sys,json,hashlib,datetime
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P.parent)]
from range_v2 import fetch_fresh as reader
HERE=Path(__file__).parent;ROOT=reader.SSD/'range_v4';ROOT.mkdir(exist_ok=True)

def metadata(row):
 d=ROOT/'candidates'/row['family_id'];d.mkdir(parents=True,exist_ok=True)
 if (d/'metadata.json').exists():return json.loads((d/'metadata.json').read_text())
 try:
  jobs=reader.jobs_of(row['family_id']);assert jobs
  v=next(((j.get('result') or {}).get('variant') or {}) for j in jobs.values() if j.get('type')=='manifest' and ((j.get('result') or {}).get('variant') or {}).get('id')==row['variant_id']);roles=v['required_roles'];b,receipt=reader.body(jobs[roles['preview_after_settings'][0]])
  ms=reader.masks(b.decode('utf-8'));out={**row,'masks':ms,'roles':roles,'after_receipt':receipt,'directory':str(d)}
  # Preserve the needed archive job receipts, avoiding multi-megabyte unrelated role metadata.
  ids={roles[k][0] for k in ['preview_before','preview_before_settings','preview_after_settings']}
  ids.update(j['id'] for j in jobs.values() if j.get('type')=='component' and j.get('state')=='done' and (j.get('payload') or {}).get('role')=='proxy_dng')
  (d/'after.xmp').write_bytes(b);(d/'jobs.json').write_text(json.dumps({k:jobs[k] for k in ids},indent=1));(d/'metadata.json').write_text(json.dumps(out,indent=1));return out
 except Exception as e:return {**row,'error':repr(e)}

def scan():
 previous=json.loads((reader.SSD/'range_v3/metadata_scan.json').read_text());exclude=set(previous['excluded_families'])|{r['family_id'] for r in previous['candidates']}
 rows=[json.loads(l) for l in (reader.SSD/'corpus_pass/pairs.jsonl').open()];rows=[r for r in rows if r.get('range_masks',0)>0 and r.get('source_domain')=='raw_proxy' and r['family_id'] not in exclude]
 rows.sort(key=lambda r:hashlib.sha256(('range-v4-normalization-fresh-20261018|'+r['family_id']+'|'+r['variant_id']).encode()).hexdigest());unique={}
 for r in rows:unique.setdefault(r['family_id'],r)
 seq=list(unique.values())[:300];out=[]
 with ThreadPoolExecutor(4) as ex:
  for start in range(0,len(seq),8):
   for r in ex.map(metadata,seq[start:start+8]):
    out.append(r);print(len(out),r['family_id'],{t:sum(m['type']==t for m in r.get('masks',[])) for t in ['point','area']},r.get('error',''),flush=True)
   area=[r for r in out if any(m['type']=='area' for m in r.get('masks',[]))];point=[r for r in out if r.get('masks') and all(m['type']=='point' for m in r['masks'])]
   if len(area)>=10 and len(point)>=20:break
 assert len(area)>=10 and len(point)>=20,'Insufficient deterministic metadata candidates'
 (ROOT/'metadata_scan.json').write_text(json.dumps(dict(seed='range-v4-normalization-fresh-20261018',stopping_rule='eight-row batches until at least 10 area-bearing/20 point-only; cap300; all metadata order seeded before reads',excluded_families=sorted(exclude),candidates=out,target_renders_read=0),indent=1)+'\n')
 chosen=[{**r,'split':'test'} for r in area[:10]+point[:20]]
 sel=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selection='first10 area-bearing and first20 point-only in seeded metadata order; all supported natural masks retained',excluded_families=sorted(exclude),families=chosen,test_receipts=0,prior_test_status='V1,V2,V3 frozen failures retained and opened targets development only')
 path=HERE/'fresh_selection.json'
 if path.exists():assert json.loads(path.read_text())['families']==chosen
 else:path.write_text(json.dumps(sel,indent=2)+'\n')
 print('SELECTED',len(chosen),'families',sum(len(r['masks']) for r in chosen),'masks; no renders',flush=True)
 # Bodies are existing archive inputs, not Lightroom qualification outputs.
 reader.fetch_sources(chosen)
if __name__=='__main__':scan()
