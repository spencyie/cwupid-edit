"""Small area transport-width ablation on development only, preserving initial selection evidence."""
import json,copy
import evaluate as ev
from fresh_benchmark import families
fs=list(families('dev'));path=ev.HERE/'fresh_development_selection.json';original=json.loads(path.read_text())
backup=ev.HERE/'fresh_development_selection_initial.json'
if not backup.exists():backup.write_text(path.read_text())
# The geometry stays fixed at the independently measured cross-section/radius model.
# A bounded width transport calibration compensates JPEG-vs-raw residuals on area samples.
out=[]
for initial in original[:3]:
 for scale in [.9,.95,1,1.05,1.1]:
  c=copy.deepcopy(initial['config']);c['area_width_scale']=scale;rows=ev.evaluate(fs,c);s=ev.summaries(rows);g=ev.gate(s)
  v={'parent_index':initial['index'],'area_width_scale':scale,'config':c,'summary':s,'gate':g};out.append(v)
  print(initial['index'],scale,'gate',g['passed'],'violation',g['worst_normalized_parity_violation'],'fmae',s['overall']['v2']['family_balanced_mae'],flush=True)
out.sort(key=lambda r:(not r['gate']['passed'],r['gate']['worst_normalized_parity_violation'],r['summary']['overall']['v2']['family_balanced_mae']))
(ev.HERE/'area_transport_ablation.json').write_text(json.dumps(out,indent=2)+'\n');path.write_text(json.dumps(out+original,indent=2)+'\n');best=out[0]
(ev.HERE/'model.json').write_text(json.dumps(best['config'],indent=2)+'\n');print('BEST',json.dumps(best),flush=True)
