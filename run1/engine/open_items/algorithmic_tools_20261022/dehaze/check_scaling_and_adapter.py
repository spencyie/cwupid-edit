"""Post-freeze mechanics checks; no selection or algorithm changes."""
import hashlib,json,os,sys
from pathlib import Path
import cv2,numpy as np
BASE=Path('/path/to/lrxm/jpath/algorithmic_package_20261022')
sys.path[:0]=[str(BASE/'integration'),str(BASE),os.environ['JPATH_OPEN_ITEMS']]
import jpath_fast as fx
sys.path.insert(0,'/path/to/lrxm/jpath/algorithmic_dehaze_20261022')
import trial
from algorithmic_tools_20261022.renderer import TOOLS

def action(name,v):return {'tool':name,'version':TOOLS[name].VERSION,'strength':v}
def main():
 cv2.setNumThreads(1);F=fx.Fast(fast_dir='/path/to/jpath_20261019/fast/models_cand_wr4_ts_looks');pairs=trial.ev.pairs();rows=[];continuity=[];scale=[]
 for p in pairs:
  assert not any(trial.native_has_heal_remove((p['dir']/f).read_bytes()) for f in ['preview_before_settings.xmp','preview_after_settings.xmp'])
  x=trial.ev.before512(p['dir']);b,_=fx.render(x,p['recipe'],F);y,_=fx.render(x,p['recipe'],F,algorithmic_actions=[action('dehaze',0),action('clarity',0)])
  assert np.array_equal(b,y);rows.append({'pid':p['pid'],'zero_actions_exact':True})
  if len(rows)<=5:
   for tool in TOOLS:
    values=[]
    for v in [-1e-6,0,1e-6]:values.append(fx.render(x,p['recipe'],F,algorithmic_actions=[action(tool,v)])[0])
    jump=max(float(np.max(np.abs(values[0]-values[1]))),float(np.max(np.abs(values[2]-values[1]))))*255
    assert jump<.01;continuity.append({'pid':p['pid'],'tool':tool,'zero_epsilon_1e6_jump_code':jump})
  if len(rows)<=4:
   for tool,operator in TOOLS.items():
    for size in [256,1024]:
     h,w=x.shape[:2];k=size/max(h,w);small=cv2.resize(x,(round(w*k),round(h*k)),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC);small=np.clip(small,0,1)
     effect=operator.apply(x,75)-x;other=operator.apply(small,75)-small;other=cv2.resize(other,(w,h),interpolation=cv2.INTER_LINEAR if k<1 else cv2.INTER_AREA);diff=np.abs(effect-other)*255
     scale.append({'pid':p['pid'],'tool':tool,'analysis_size':size,'mean_effect_difference_code':float(diff.mean()),'max_effect_difference_code':float(diff.max()),'note':'Same512px source resampled; compares effects after subtracting own inputs, not native full-res accuracy.'})
 report={'zero_actions_full_recipes':rows,'continuity':continuity,'scale':scale,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'baseline_identity_postcheck':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(os.environ['JPATH_OPEN_ITEMS'])/n for n in ['jpath_fast.py','jpath_fast_fit.py','recipe_renderer.py']]+list(F.dir.glob('*')) if p.is_file()},'scope':'both native sidecars noHeal; development originals only; no locked outcomes opened'}
 out=BASE/'validation_v1b/scaling_adapter.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'full_recipes':len(rows),'max_zero_jump_code':max(r['zero_epsilon_1e6_jump_code'] for r in continuity),'scale':scale}),flush=True)
if __name__=='__main__':main()
