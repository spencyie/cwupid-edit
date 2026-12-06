"""V2 development selection, immutable freeze, complete fresh-test scoring."""
import sys,json,hashlib,datetime,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import decoder,range_masks as legacy
from range_check import mask_metrics
from fresh_benchmark import families
from common import SSD
HERE=Path(__file__).parent
METHODS=['v2','v1','lightroom_jpg','v2_vs_jpg']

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
  v,b=z['v2'],z['lightroom_jpg']
  for k,margin in [('corr',.03),('iou',.05),('mae',.02)]:
   delta=(b[k]-v[k] if k!='mae' else v[k]-b[k]) if v[k] is not None and b[k] is not None else float('inf')
   checks[name+'_'+k]=bool(delta<=margin);worst=max(worst,(delta-margin)/margin)
  checks[name+'_defined']=v['undefined_correlations']<=.1*z['masks']
  checks[name+'_mae_improvement']=bool(v['family_balanced_mae']<z['v1']['family_balanced_mae']+(0 if name=='overall' else .005))
 return {'passed':all(checks.values()),'checks':checks,'worst_normalized_parity_violation':float(worst)}

def evaluate(fs,config):
 old=json.loads((HERE.parent/'range_model.json').read_text());out=[]
 for f in fs:
  coords=decoder.model_space(f['before'],config)
  for r in f['rows']:
   m=legacy.parse(r['xml']);pred=decoder.selection_from_coords(m,coords,config)
   orig=legacy.weight_map(r['xml'],f['before'],old);v=r['valid'];j=r['job']
   out.append({'family':f['family'],'asset':j['asset'],'mask':j['mask'],'sample_type':m['sample_type'],'cropped':j.get('cropped',False),'valid_fraction':float(v.mean()),'v2':mask_metrics(pred,r['raw'],v),'v1':mask_metrics(orig,r['raw'],v),'lightroom_jpg':mask_metrics(r['jpg'],r['raw'],v),'v2_vs_jpg':mask_metrics(pred,r['jpg'],v)})
 return out

def select():
 fs=list(families('dev'));candidates=[r['config'] for r in json.loads((HERE/'development_selection.json').read_text())]+[r['config'] for r in json.loads((HERE/'transport_candidates.json').read_text())]
 old=json.loads((HERE.parent/'range_model.json').read_text());old=copy.deepcopy(old);old['normalisation']['method']='lab';candidates.append(old)
 # Add direct chart kernel + unaltered normalized Lab as a measured, untuned reference.
 for stretch in [False,True,'linear']:
  candidates.append(dict(normalisation=dict(method='lab',space='d50',rgb_stretch=stretch,lab_stretch=True,equalise=True),kernel='cubic',scale=[1,1,1],offset=[0,0,0],width_base=.2,width_amount=.8,radius_scale=1))
 outcomes=[]
 for i,c in enumerate(candidates):
  rows=evaluate(fs,c);s=summaries(rows);g=gate(s)
  outcomes.append({'index':i,'config':c,'summary':s,'gate':g})
  print(i,'gate',g['passed'],'violation',round(g['worst_normalized_parity_violation'],4),'fMAE',round(s['overall']['v2']['family_balanced_mae'],6),flush=True)
 # Pre-test development rule: passing all parity checks first, then minimum family-balanced MAE.
 # If none passes, prioritize the smallest worst parity violation, then family-balanced MAE.
 outcomes.sort(key=lambda r:(not r['gate']['passed'],r['gate']['worst_normalized_parity_violation'],r['summary']['overall']['v2']['family_balanced_mae']))
 (HERE/'fresh_development_selection.json').write_text(json.dumps(outcomes,indent=2)+'\n');best=outcomes[0]
 (HERE/'model.json').write_text(json.dumps(best['config'],indent=2)+'\n')
 print('SELECTED',best['index'],json.dumps(best['summary']),json.dumps(best['gate']),flush=True)

def files_to_freeze():
 names=['decoder.py','normalization.py','model.json','protocol.json','evaluate.py','fresh_benchmark.py','fresh_selection.json','fresh_development_selection.json','development_selection.json','transport_candidates.json','source_audit.json','image_io.py','area_transport_ablation.json','chart_verification.json']
 paths=[HERE/n for n in names]+[HERE.parent/n for n in ['range_masks.py','range_masks_v2.py','range_model.json','range_check.py','range_chart.py']]
 if json.loads((HERE/'model.json').read_text())['normalisation'].get('method')=='lut':paths.append(HERE/'chart_coordinate_lut.npy')
 paths += [SSD/'jobs/XRF2_test_manifest.json',SSD/'jobs/XRF2_dev_manifest.json']
 return paths

def freeze():
 target=HERE/'frozen.json';assert not target.exists(),'Refusing to overwrite freeze'
 rp=SSD/'out/XRF2_test_manifest_receipts.json';assert not rp.exists() or not json.loads(rp.read_text()),'Test receipts already exist'
 jobs=json.loads((SSD/'jobs/XRF2_test_manifest.json').read_text())['jobs']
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
 out={'split':split,'frozen':frozen,'summary':s,'gate':gate(s),'rows':rows,'valid_fraction':{'minimum':min(r['valid_fraction'] for r in rows),'mean':float(np.mean([r['valid_fraction'] for r in rows]))}}
 (HERE/f'{split}_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['rows','frozen']},indent=2),flush=True)
if __name__=='__main__':
 {'select':select,'freeze':freeze,'verify':verify_freeze,'dev':lambda:score('dev'),'test':lambda:score('test')}[sys.argv[1]]()
