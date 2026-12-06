"""Post-freeze diagnostic uncertainty/coverage summaries; never modifies models or gate outcomes."""
import json,sys
import numpy as np
import evaluate as ev
from fresh_benchmark import families

def main(split):
 result=json.loads((ev.HERE/f'{split}_results.json').read_text());rows=result['rows'];out={'split':split,'bootstrap_unit':'photo family','bootstrap_repetitions':5000,'seed':18026,'strata':{}}
 rng=np.random.default_rng(18026)
 for name,kind in [('overall',None),('point',0),('area',1)]:
  rs=[r for r in rows if kind is None or r['sample_type']==kind];fs=sorted(set(r['family'] for r in rs));d=[]
  for f in fs:
   rr=[r for r in rs if r['family']==f];d.append(np.mean([r['v2']['mae']-r['v1']['mae'] for r in rr]))
  d=np.array(d);boot=d[rng.integers(0,len(d),(5000,len(d)))].mean(1)
  out['strata'][name]={'families':len(d),'paired_family_mae_change_v2_minus_v1':float(d.mean()),'percentile_95_interval':np.percentile(boot,[2.5,97.5]).tolist(),'improved_families':int(np.count_nonzero(d<0)),'worsened_families':int(np.count_nonzero(d>0))}
 coverage=[]
 for f in families(split):
  for r in f['rows']:
   t=r['raw'][r['valid']];coverage.append({'family':f['family'],'mask':r['job']['mask'],'target_mean':float(t.mean()),'target_fraction_at_least_half':float(np.mean(t>=.5)),'target_std':float(t.std())})
 out['target_coverage']=coverage;out['near_empty_below_1_percent']=sum(r['target_fraction_at_least_half']<.01 for r in coverage);out['near_full_above_99_percent']=sum(r['target_fraction_at_least_half']>.99 for r in coverage)
 (ev.HERE/f'{split}_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='target_coverage'}),flush=True)
if __name__=='__main__':main(sys.argv[1])
