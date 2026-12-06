"""V3 public-policy pilot retaining previously verified finite witnesses."""
import argparse,json,time,html
from pathlib import Path
import numpy as np
import jpath_fast
from policy_renderer_v3 import PolicyRenderer
from training_renderer_io import decode_srgb
from training_renderer import legacy_scaffold
from training_relabel import verify_source,read_json
from action_units_v2 import digest,canonical
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from .space import PolicySpace
from .solver import Search,atomic_json
from .evaluator_v3 import PolicyV3Evaluator
from .pilot import sheet


def main():
 p=argparse.ArgumentParser();p.add_argument('--source-root',required=True);p.add_argument('--known-witness-root',required=True)
 p.add_argument('--cfg',required=True);p.add_argument('--models',required=True);p.add_argument('--out',required=True)
 p.add_argument('--budget',type=int,default=900);p.add_argument('--seconds',type=float,default=300);p.add_argument('--only-family');p.add_argument('--export',action='store_true')
 args=p.parse_args();root=Path(args.source_root);outroot=Path(args.out);outroot.mkdir(parents=True,exist_ok=True)
 registry=read_json(root/'admission_registry.json');F=jpath_fast.Fast(args.cfg,args.models)
 renderer=PolicyRenderer(F,source_admission_registry_sha256=digest(registry));outcomes=[]
 selected=read_json(root/'staging_summary.json')['pairs']
 if args.only_family:selected=[r for r in selected if r['family_id']==args.only_family]
 for assigned in selected:
  family=assigned['family_id'];source_root=root/family;out=outroot/family;out.mkdir(parents=True,exist_ok=True)
  try:
   row=verify_source(source_root,registry);source=decode_srgb(source_root/'before.jpg');target=decode_srgb(source_root/'final.jpg')
   if source.shape!=target.shape:raise ValueError('geometry conversion pending')
   template,values=legacy_scaffold(read_json(source_root/'translated_recipe.json'))
   native_other=[c for c in row['label']['action'] if c['op'] not in ['dehaze','clarity']]
   for call in native_other:
    if call['op']=='look':call['params']['name']=html.unescape(call['params']['name'])
   seedpath=Path(args.known_witness_root)/family/'model_target.json';known=read_json(seedpath)
   evaluator=PolicyV3Evaluator(renderer,source,target,template,row['pair_id'])
   space=PolicySpace(evaluator.identity,native_other,renderer.look_catalog.keys(),seed_programs={'verified-new-unit-pilot':known})
   before=time.monotonic();baseline_metrics=evaluator(native_other);cold=time.monotonic()-before;baseline=evaluator.last[1].copy()
   before=time.monotonic();evaluator(native_other);cached=time.monotonic()-before
   known_metric=evaluator(known)
   binding={'source_row_sha256':digest(row),'source_before_sha256':row['r2']['before_jpg']['sha256'],'source_final_sha256':row['r2']['final_jpg']['sha256'],
    'canonical_target_sha256':pixel_sha256(evaluator.target),'identity_sha256':digest(evaluator.identity),
    'known_witness_sha256':digest(known),'known_witness_path':str(seedpath),'source_stage_receipt_sha256':digest(read_json(source_root/'staging_receipt.json')),
    'role':'already-opened engineering pilot, excluded confirmation'}
   existing=out/'source_binding.json'
   if existing.exists() and read_json(existing)!=binding:raise ValueError('source or pinned policy bundle changed')
   atomic_json(existing,binding)
   search=Search(space,evaluator,out,{'budget':args.budget,'wall_seconds':args.seconds,'per_pair_goal':.75})
   summary=search.run();best=summary['best']
   if best is None:raise ValueError('no finite witness')
   calls=space.calls(np.array(best['vector']),best['look'],best['bw']);replay=evaluator.replay(calls,args.export)
   if replay['metrics']['de00_mean']>known_metric['de00_mean']+1e-5:raise ValueError('larger search failed to retain the already known public finite witness')
   np.savez_compressed(out/'witness_pixels.npz',source=evaluator.context.frame.canonical_rgb,target=evaluator.target,output=replay['output'],baseline=baseline)
   atomic_json(out/'witness_calls.json',replay['model_calls']);atomic_json(out/'witness_receipt.json',replay['receipt'])
   sheet(out,evaluator.context.frame.canonical_rgb,baseline,replay['output'],evaluator.target)
   if args.export:
    from PIL import Image
    Image.fromarray(np.rint(np.clip(replay['native_output'],0,1)*255).astype('uint8')).save(out/'native_export.png')
    atomic_json(out/'native_export_receipt.json',replay['native_receipt'])
   result={'family_id':family,'status':'rendered','baseline':baseline_metrics,'known_witness':known_metric,'best':replay['metrics'],
    'evaluations':summary['evaluations'],'dimensions_active':summary['dimensions_active'],'dimensions_unattempted':summary['dimensions_unattempted'],
    'public_rl_replay':replay['replay_status'],'model_call_count':len(replay['model_calls']),'model_json_bytes':len(canonical(replay['model_calls'])),
    'look_catalog_count':len(renderer.look_catalog),'cold_seconds':cold,'cached_seconds':cached,'evaluation_timing':evaluator.timing_receipt(),
    'program_sha256':replay['program_sha256'],'identity_sha256':digest(evaluator.identity),'source_binding_sha256':digest(binding),
    'export':replay.get('export_diagnostics')}
  except Exception as error:result={'family_id':family,'status':'refused','error_type':type(error).__name__,'error':str(error)}
  outcomes.append(result);atomic_json(out/'result.json',result);print(json.dumps(result),flush=True)
  atomic_json(outroot/'report.json',{'assigned':len(selected),'attempted':len(outcomes),'rendered':sum(r['status']=='rendered' for r in outcomes),'outcomes':outcomes,
   'scope':'already-opened engineering pilot; not representative, not confirmation'})
 return 0

if __name__=='__main__':raise SystemExit(main())
