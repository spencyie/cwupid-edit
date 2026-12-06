from pathlib import Path
import json,hashlib,shutil,os,datetime,subprocess
ssd=Path('/path/to/cwupid_units_translation_20261016');jobs=json.loads((ssd/'jobs/XRF3_test_manifest.json').read_text())['jobs'];rs=json.loads((ssd/'out/XRF3_test_manifest_receipts.json').read_text());assert len(jobs)==len(rs)==226
root=Path('/path/to/lr_x_20261018/range_v3_jobs');check=subprocess.run(['/usr/sbin/lsof','-n','-P','+D',str(root)],capture_output=True,text=True);assert check.returncode==1 and not check.stdout and not check.stderr,check.stdout+check.stderr
out=ssd/'retained_colour_jobs_20261018/v3_completed_sources';out.mkdir(parents=True,exist_ok=True);rows=[];before={str(p):shutil.disk_usage(p).free for p in [root,ssd]}
for j in jobs:
 p=Path(j['path']);assert p.parent==root and not p.is_symlink() and p.is_file();assert rs[j['job']]['source_sha256']==j['source_sha256'];h=j['source_sha256'];assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 q=out/p.name
 if q.exists():assert hashlib.sha256(q.read_bytes()).hexdigest()==h
 else:shutil.copy2(p,q)
 assert hashlib.sha256(q.read_bytes()).hexdigest()==h and hashlib.sha256(p.read_bytes()).hexdigest()==h
 tmp=p.with_name(p.name+'.relocation-link');assert not tmp.exists();tmp.symlink_to(q);os.replace(tmp,p);assert p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h
 rows.append(dict(original=str(p),retained=str(q),sha256=h,bytes=q.stat().st_size))
receipt=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),purpose='Recover headroom after XRF4 guard stop139; only completed XRF3 inputs, no active sources',files=rows,bytes=sum(r['bytes'] for r in rows),free_before=before,free_after={str(p):shutil.disk_usage(p).free for p in [root,ssd]},open_file_conflicts=0,all_original_paths_preserved=True,all_sha256_verified=True)
p=ssd/'range_v4/retired_v3_relocation.json';p.write_text(json.dumps(receipt,indent=2)+'\n');summary={k:v for k,v in receipt.items() if k!='files'};summary.update(receipt=str(p),receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest());Path('/path/to/person_tiering/research/jarvisevo_successor/units_translation_20261016/open_items/range_v4/storage_recovery.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
