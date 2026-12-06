"""Documented orientation adjudication; original freeze and all quality gates intact."""
from pathlib import Path
import sys,json,hashlib,datetime
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2])]
import numpy as np
from range_v4 import evaluate as ev
from range_v4.aligned_benchmark import families
HERE=Path(__file__).parent

def freeze():
    ev.verify_freeze();assert not (HERE/'test_results.json').exists()
    target=HERE/'alignment_frozen.json';assert not target.exists()
    names=['control_alignment.py','control_alignment.json','aligned_benchmark.py','evaluate_aligned.py','alignment_protocol.json']
    target.write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_and_original_protocol_unchanged=True,mask_quality_scores=0,sha256={str(HERE/n):hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}),indent=2)+'\n')
    print('Alignment frozen before mask scoring; original68 hashes unchanged',flush=True)

def verify():
    ev.verify_freeze();a=json.loads((HERE/'alignment_frozen.json').read_text())
    for p,h in a['sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    return a

def score():
    alignment=verify();fs=list(families('test'));rows=ev.evaluate(fs,json.loads((HERE/'model.json').read_text()));s=ev.summaries(rows)
    assert len(fs)==30 and len(rows)==49 and s['point']['masks']==35 and s['area']['masks']==14
    out=dict(split='test',frozen=ev.verify_freeze(),alignment_frozen=alignment,summary=s,gate=ev.gate(s),rows=rows,valid_fraction=dict(minimum=min(r['valid_fraction'] for r in rows),mean=float(np.mean([r['valid_fraction'] for r in rows]))))
    (HERE/'test_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['rows','frozen','alignment_frozen']},indent=2),flush=True)

def panels():
    verify()
    from range_v4 import visualise,visualise_failures
    for module in [visualise,visualise_failures]:
        module.families=families;module.main('test')

if __name__=='__main__':{'freeze':freeze,'verify':verify,'score':score,'panels':panels}[sys.argv[1]]()
