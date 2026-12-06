"""Synthetic policy renderability checks; no human targets are inspected."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import jpath_fast,recipe_renderer as rr
from training_renderer import TrainingRenderer
from action_units_v2 import compile_model_actions,digest
from .space import PolicySpace
from .solver import PolicyEvaluator,atomic_json

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--cfg',required=True);parser.add_argument('--models',required=True);parser.add_argument('--out',required=True)
 args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 F=jpath_fast.Fast(args.cfg,args.models);renderer=TrainingRenderer(F)
 h,w=160,240;y,x=np.mgrid[:h,:w];source=np.stack([.05+.9*x/(w-1),.08+.84*y/(h-1),.15+.7*(x+y)/(h+w-2)],-1).astype(np.float32)
 evaluator=PolicyEvaluator(renderer,source,source,rr.recipe_from_settings({}),'synthetic-all-controls')
 space=PolicySpace(evaluator.identity);rows=[];start=time.monotonic()
 for i,d in enumerate(space.dimensions):
  if d.op=='look':continue
  vector=space.default.copy();vector[i]=.57 if d.normalized(d.default)!=.57 else .71
  # Hue/gray mixer coordinates need the corresponding saturation/gray mode to
  # activate; otherwise an identity check would misreport unsupported controls.
  if d.op=='grade':
   for j,other in enumerate(space.dimensions):
    if other.op=='grade' and other.key in ['SplitToningShadowSaturation','ColorGradeMidtoneSat','SplitToningHighlightSaturation','ColorGradeGlobalSat']:vector[j]=.2
  if d.op=='dehaze' and d.key=='color':
   for j,other in enumerate(space.dimensions):
    if other.op=='dehaze' and other.key=='amount':vector[j]=.7
  calls=space.calls(vector,None,d.op=='bw')
  try:
   compile_model_actions(calls,evaluator.identity);metrics=evaluator(calls)
   rows.append({'dimension':d.name,'status':'ok','declared_inert':d.inert,'metrics':metrics})
  except Exception as error:rows.append({'dimension':d.name,'status':'refused','error':str(error)})
  if (i+1)%25==0:print(json.dumps({'dimensions':i+1,'refused':sum(r['status']!='ok' for r in rows)}),flush=True)
 # Mixed-family replay tests the output of policy calls rather than a hidden
 # source recipe. It also exercises absolute-call replacement/idempotence.
 vector=space.default.copy()
 for i,d in enumerate(space.dimensions):
  if d.op in {'wb','exposure','contrast','hsl','vibsat','dehaze','clarity'}:vector[i]=.53
 result=evaluator.replay(space.calls(vector))
 record={'dimensions':rows,'dimension_count':len(rows),'refused':sum(r['status']!='ok' for r in rows),
  'mixed_program_replay':result['replay_status'],'identity_sha256':digest(evaluator.identity),
  'elapsed_seconds':time.monotonic()-start,'scope':'synthetic renderability, not human-final reachability'}
 atomic_json(out/'smoke.json',record);print(json.dumps({k:v for k,v in record.items() if k!='dimensions'}),flush=True)
 if record['refused']:return 1
 return 0

if __name__=='__main__':raise SystemExit(main())
