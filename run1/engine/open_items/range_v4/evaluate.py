"""Immutable V4 freeze and complete fresh-test scoring; no model selection here."""
import sys,json,hashlib,datetime,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from range_v4 import decoder
from range_v2 import decoder as previous
import range_masks as legacy
from range_v3 import decoder as version3
from range_check import mask_metrics
from range_v4.fresh_benchmark import families
from common import SSD
HERE=Path(__file__).parent
METHODS=['v4','v3','v2','v1','lightroom_jpg','v4_vs_jpg']

def summary(rows):
 o={'masks':len(rows),'families':len(set(r['family'] for r in rows))}
 for method in METHODS:
  o[method]={}
  for k in ['corr','iou','mae']:
   values=[r[method][k] for r in rows if r[method][k] is not None];o[method][k]=float(np.median(values)) if values else None
  o[method]['undefined_correlations']=sum(r[method]['corr'] is None for r in rows)
  o[method]['empty_unions']=sum(r[method]['empty_union'] for r in rows)
  o[method]['family_balanced_mae']=float(np.mean([np.mean([r[method]['mae'] for r in rows if r['family']==f]) for f in sorted(set(r['family'] for r in rows))]))
 return o

def summaries(rows):return {name:summary([r for r in rows if kind is None or r['sample_type']==kind]) for name,kind in [('overall',None),('point',0),('area',1)]}

def gate(s):
 checks={};worst=0
 for name,z in s.items():
  v,b=z['v4'],z['lightroom_jpg']
  for k,margin in [('corr',.03),('iou',.05),('mae',.02)]:
   delta=(b[k]-v[k] if k!='mae' else v[k]-b[k]) if v[k] is not None and b[k] is not None else float('inf')
   checks[name+'_'+k]=bool(delta<=margin);worst=max(worst,(delta-margin)/margin)
  checks[name+'_defined']=v['undefined_correlations']<=.1*z['masks']
  checks[name+'_mae_improvement']=bool(v['family_balanced_mae']<z['v1']['family_balanced_mae']+(0 if name=='overall' else .005))
 return {'passed':all(checks.values()),'checks':checks,'worst_normalized_parity_violation':float(worst)}

def evaluate(fs,config):
 old=json.loads((HERE.parent/'range_model.json').read_text());prior=json.loads((HERE.parent/'range_v2/model.json').read_text());v3config=json.loads((HERE.parent/'range_v3/model.json').read_text());out=[]
 for f in fs:
  for r in f['rows']:
   m=legacy.parse(r['xml']);pred=decoder.weight_map_file(r['xml'],f['source_path'],config,height=f['before'].shape[0])
   orig=legacy.weight_map(r['xml'],f['before'],old);p2=previous.weight_map(r['xml'],f['before'],prior);v=r['valid'];j=r['job']
   out.append({'family':f['family'],'asset':j['asset'],'mask':j['mask'],'sample_type':m['sample_type'],'cropped':j.get('cropped',False),'valid_fraction':float(v.mean()),'v4':mask_metrics(pred,r['raw'],v),'v3':mask_metrics(version3.weight_map(r['xml'],f['before'],v3config),r['raw'],v),'v2':mask_metrics(p2,r['raw'],v),'v1':mask_metrics(orig,r['raw'],v),'lightroom_jpg':mask_metrics(r['jpg'],r['raw'],v),'v4_vs_jpg':mask_metrics(pred,r['jpg'],v)})
 return out

def files_to_freeze():
 names=['geometry.py','decoder.py','normalization.py','normalization_initial.py','tone.py','image_io.py','model.json','protocol.json','evaluate.py','fresh_benchmark.py','fresh_selection.json','source_audit.json','selection.json','development_manifest.json','recovered_candidates.json','full_candidates.json','test_decoder.py','identity_results.json','vendor/acr3_curve.json','vendor/LICENSE','vendor/LICENSE.source_code']
 paths=[HERE/n for n in names]+[HERE.parent/n for n in ['range_masks.py','range_masks_v4.py','range_model.json','range_check.py','range_chart.py','mask_check.py']]
 paths += [HERE.parent/'range_v2'/n for n in ['decoder.py','normalization.py','model.json','image_io.py']]
 paths += [HERE.parent/'range_v3'/n for n in ['decoder.py','normalization.py','model.json']]
 paths += [HERE.parent.parent/n for n in ['common.py','lr_bridge.py','run_jobs.py','xmp_edit.py']]
 paths += [HERE.parent.parent/n for n in ['dng_wb.py','xmp_fields.py']]
 paths += list(HERE.glob('*.py'))
 paths += [HERE.parent/n for n in ['geometry.py','range_decode.py']]
 return paths+[SSD/'jobs/XRF4_test_manifest.json']

def freeze():
 target=HERE/'frozen.json';assert not target.exists(),'Refusing to overwrite freeze'
 rp=SSD/'out/XRF4_test_manifest_receipts.json';assert not rp.exists() or not json.loads(rp.read_text()),'Test receipts already exist'
 jobs=json.loads((SSD/'jobs/XRF4_test_manifest.json').read_text())['jobs'];assert len(jobs)==218
 assert all(not (Path(j['path']).parent/'processed'/f'{Path(j["path"]).stem}.jpg').exists() for j in jobs),'Test output exists'
 for j in jobs:assert hashlib.sha256(Path(j['path']).read_bytes()).hexdigest()==j['source_sha256']
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files_to_freeze()}
 target.write_text(json.dumps({'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sha256':hashes,'test_receipts':0,'test_exports':0},indent=2)+'\n');print('FROZEN',len(hashes),'files; zero test renders',flush=True)

def verify_freeze():
 z=json.loads((HERE/'frozen.json').read_text())
 for p,h in z['sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,'Freeze mismatch: '+p
 return z

def score(split):
 frozen=verify_freeze() if split=='test' else None
 c=json.loads((HERE/'model.json').read_text());fs=list(families(split));rows=evaluate(fs,c);s=summaries(rows)
 assert len(fs)==30 and len(rows)==49 and s['point']['masks']==35 and s['area']['masks']==14,'Unexpected benchmark coverage'
 out={'split':split,'frozen':frozen,'summary':s,'gate':gate(s),'rows':rows,'valid_fraction':{'minimum':min(r['valid_fraction'] for r in rows),'mean':float(np.mean([r['valid_fraction'] for r in rows]))}}
 (HERE/f'{split}_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['rows','frozen']},indent=2),flush=True)
if __name__=='__main__':
 {'freeze':freeze,'verify':verify_freeze,'test':lambda:score('test')}[sys.argv[1]]()
