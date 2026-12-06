"""Bounded exploratory global fits on three already-opened engineering pairs.

These are mechanism/throughput checks, excluded from later confirmation. This
runner does not select new sources or establish full-corpus reachability.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import jpath_fast
from action_units_v2 import digest,canonical
from training_renderer import TrainingRenderer,legacy_scaffold
from training_renderer_io import decode_srgb
from training_relabel import verify_source,read_json
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from .space import PolicySpace
from .solver import PolicyEvaluator,Search,atomic_json


def sheet(destination,source,baseline,output,target):
 labels=['source','source other-controls; new tools zero','joint policy witness','human final']
 canvas=Image.new('RGB',(1320,280),'white');draw=ImageDraw.Draw(canvas)
 for index,image in enumerate([source,baseline,output,target]):
  im=Image.fromarray(np.rint(np.clip(image,0,1)*255).astype('uint8'));im.thumbnail((330,250))
  canvas.paste(im,(330*index,25));draw.text((330*index+3,4),labels[index],fill='black')
 canvas.save(destination/'comparison.jpg',quality=94)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--source-root',required=True);parser.add_argument('--out',required=True)
 parser.add_argument('--cfg',required=True);parser.add_argument('--models',required=True)
 parser.add_argument('--budget',type=int,default=900);parser.add_argument('--seconds',type=float,default=300)
 args=parser.parse_args();root=Path(args.source_root);destination=Path(args.out);destination.mkdir(parents=True,exist_ok=True)
 registry=read_json(root/'admission_registry.json')
 F=jpath_fast.Fast(args.cfg,args.models);renderer=TrainingRenderer(F,source_admission_registry_sha256=digest(registry))
 outcomes=[];selected=read_json(root/'staging_summary.json')['pairs']
 for selected_row in selected:
  family=selected_row['family_id'];source_root=root/family;out=destination/family;out.mkdir(parents=True,exist_ok=True)
  try:
   row=verify_source(source_root,registry)
   source=decode_srgb(source_root/'before.jpg');target=decode_srgb(source_root/'final.jpg')
   if source.shape!=target.shape:raise ValueError('geometry conversion pending')
   recipe,old_values=legacy_scaffold(read_json(source_root/'translated_recipe.json'))
   source_calls=[c for c in row['label']['action'] if c['op'] not in {'dehaze','clarity'}]
   evaluator=PolicyEvaluator(renderer,source,target,recipe,row['pair_id'])
   space=PolicySpace(evaluator.identity,source_calls)
   # Cold and cached timing are measured on real canonical512 images. A full
   # global rerender is deliberately required for any changed legacy control.
   before=time.monotonic();baseline_metrics=evaluator(source_calls);cold=time.monotonic()-before
   baseline=evaluator.last[1].copy();before=time.monotonic();evaluator(source_calls);cached=time.monotonic()-before
   binding={'source_row_sha256':digest(row),'source_before_sha256':row['r2']['before_jpg']['sha256'],
    'source_final_sha256':row['r2']['final_jpg']['sha256'],'identity_sha256':digest(evaluator.identity),
    'canonical_target_sha256':pixel_sha256(evaluator.target),'source_stage_receipt_sha256':digest(read_json(source_root/'staging_receipt.json')),
    'role':'already-opened engineering pilot; excluded confirmation','native_new_tool_values_not_used_as_labels':old_values}
   existing=out/'source_binding.json'
   if existing.exists() and read_json(existing)!=binding:raise ValueError('engineering source/bundle changed across resume')
   atomic_json(existing,binding)
   search=Search(space,evaluator,out,{'budget':args.budget,'wall_seconds':args.seconds,'per_pair_goal':.75})
   summary=search.run()
   if summary['best'] is None:raise ValueError('no finite accepted witness found')
   best=summary['best'];calls=space.calls(np.array(best['vector']),best['look'],best['bw'])
   replay=evaluator.replay(calls);output=replay['output']
   np.savez_compressed(out/'witness_pixels.npz',source=evaluator.last[0].frame.canonical_rgb,target=evaluator.target,output=output,baseline=baseline)
   atomic_json(out/'witness_calls.json',calls);atomic_json(out/'witness_receipt.json',replay['receipt'])
   sheet(out,evaluator.last[0].frame.canonical_rgb,baseline,output,evaluator.target)
   result={'family_id':family,'status':'rendered','baseline':baseline_metrics,'best':replay['metrics'],
    'evaluations':summary['evaluations'],'dimensions_active':summary['dimensions_active'],
    'dimensions_unattempted':summary['dimensions_unattempted'],'public_rl_replay':replay['replay_status'],
    'cold_seconds':cold,'cached_seconds':cached,'program_sha256':digest(calls),
    'identity_sha256':digest(evaluator.identity),'source_binding_sha256':digest(binding)}
  except Exception as error:
   result={'family_id':family,'status':'refused','error_type':type(error).__name__,'error':str(error)}
  atomic_json(out/'result.json',result);outcomes.append(result)
  print(json.dumps(result),flush=True)
  report={'assigned':len(selected),'attempted':len(outcomes),'rendered':sum(r['status']=='rendered' for r in outcomes),'outcomes':outcomes,
   'scope':'three already-opened engineering sources; not representative or confirmation',
   'search_failure':'not proof of impossibility'}
  atomic_json(destination/'report.json',report)
 return 0

if __name__=='__main__':raise SystemExit(main())
