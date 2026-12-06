"""Full-pixel development selection; never reads fresh targets."""
from range_v4.fit_recovered import *
from range_v3.evaluate import summaries,gate
from range_v2 import decoder as v2

def main():
 cs=json.loads((HERE/'recovered_candidates.json').read_text());cs=[c for c in cs if c['index'] in [2,0,22,14,4,6]];results={str(c['index']):[] for c in cs};splits={r['family']:r['split'] for r in json.loads((HERE/'development_manifest.json').read_text())['families']};paths={}
 for name in ['XRS2','XRF2_dev','XRF2_test','XRF3_test']:
  for j in json.loads((SSD/'jobs'/f'{name}_manifest.json').read_text())['jobs']:
   if j['domain']=='jpg' and j['kind']=='noop':paths[j['family']]=j['path']
 old=json.loads((HERE.parent/'range_model.json').read_text());prev=json.loads((HERE.parent/'range_v2/model.json').read_text())
 for num,f in enumerate(families()):
  rows=[]
  for r in f['rows']:
   v=r['valid'];rows.append(dict(family=f['family'],sample_type=rm.parse(r['xml'])['sample_type'],split=splits[f['family']],v1=mask_metrics(rm.weight_map(r['xml'],f['before'],old),r['raw'],v),v2=mask_metrics(v2.weight_map(r['xml'],f['before'],prev),r['raw'],v),lightroom_jpg=mask_metrics(r['jpg'],r['raw'],v)))
  for c in cs:
   n=c['normalisation'];inp=load_input(paths[f['family']],stats_max_side=n['stats_width'],method=n['method']);x=normalised_lab(inp['rgb'],statistics_rgb=inp['statistics_rgb'],colour_space=inp['colour_space'],**n)
   p=np.r_[np.log(c['scale']),c['offset'],np.log(c['response_gamma'])]
   for r,base in zip(f['rows'],rows):
    pred=predict(x,rm.parse(r['xml']),p);results[str(c['index'])].append(dict(base,v3=mask_metrics(pred,r['raw'],r['valid']),v3_vs_jpg=mask_metrics(pred,r['jpg'],r['valid'])))
  print(num+1,f['family'],flush=True)
 output=[]
 for c in cs:
  rows=results[str(c['index'])];all_s=summaries(rows);val_s=summaries([r for r in rows if r['split']=='val']);output.append(dict(index=c['index'],config=c,validation=val_s,validation_gate=gate(val_s),all_development=all_s,all_gate=gate(all_s)))
 output.sort(key=lambda r:r['validation']['overall']['v3_vs_jpg']['family_balanced_mae']);(HERE/'full_candidates.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps([{k:r[k] for k in ['index','validation_gate','all_gate']} for r in output],indent=2))
if __name__=='__main__':main()
