"""Bounded second-worker experiment on one already completed engineering fit.

Run as an external script with a read-only frozen renderer on PYTHONPATH. Only
the refinement algorithm is loaded from --implementation; shared source/code
snapshots and the original study process remain unchanged.
"""
import argparse,sys,importlib.util,time,resource,json,os,hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--frozen-code',required=True);p.add_argument('--implementation',required=True)
    p.add_argument('--study',required=True);p.add_argument('--family',required=True);p.add_argument('--selection',required=True)
    p.add_argument('--cfg',required=True);p.add_argument('--models',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();sys.path.insert(0,args.frozen_code);start=time.monotonic();cpu=time.process_time()
    import numpy as np,cv2
    cv2.setNumThreads(0)  # explicit sequential mode on this OpenCV5/GCD build
    from action_units_v2 import digest
    from policy_renderer_v3 import PolicyRenderer
    from training_renderer_io import decode_srgb
    from joint_target_fit_20261023.sources import read,verify
    from joint_target_fit_20261023.space import PolicySpace
    from joint_target_fit_20261023.local_space import LocalPolicySpace
    from joint_target_fit_20261023.evaluator_v3 import PolicyV3Evaluator
    from joint_target_fit_20261023.solver import atomic_json
    import jpath_fast
    module_spec=importlib.util.spec_from_file_location('joint_target_fit_20261023.refine',args.implementation)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    study=Path(args.study);case=study/args.family;old=read(case/'result.json');binding=read(case/'source_binding.json')
    selected=read(args.selection);assigned=next(r for r in selected['rows'] if r['family_id']==args.family)
    row,_,_=verify(assigned);root=Path(assigned['path']);reg=read(study/'study_source_registry.json')
    F=jpath_fast.Fast(args.cfg,args.models);renderer=PolicyRenderer(F,source_admission_registry_sha256=digest(reg))
    source=decode_srgb(root/'before.jpg');target=decode_srgb(root/'final.jpg');template=read(root/'translated_recipe.json')
    evaluator=PolicyV3Evaluator(renderer,source,target,template,row['pair_id'])
    if digest(evaluator.identity)!=binding['executor_identity_sha256']:raise ValueError('frozen renderer identity differs from completed study')
    calls=read(case/'witness_calls.json');masks={c['params']['name']:c['params']['spec'] for c in calls if c['op']=='mask'}
    local=LocalPolicySpace(masks,calls,include_generic=False,look_names=renderer.look_catalog.keys())
    space=PolicySpace(evaluator.identity,calls,renderer.look_catalog.keys(),local_adapter=local)
    baseline=evaluator.replay(calls);baseline_output=baseline['output'].copy()
    bw=any(c['op']=='bw' and 'target' not in c['params'] and c['params'].get('ConvertToGrayscale') in [True,'True'] for c in calls)
    encoded_calls=space.calls(space.encode(calls),next((c['params']['name'] for c in calls if c['op']=='look' and 'target' not in c['params']),None),bw)
    evaluator(encoded_calls);seed_pixel_difference=float(np.max(np.abs(evaluator.last[1]-baseline_output)))
    if seed_pixel_difference>1e-6:raise ValueError('parameterization does not retain the actual completed witness')
    # Search budget490 + baseline replay3 + encoded check1 + final replay3 =497
    # public renders maximum. Leave several seconds around the175s search wall.
    result,replay=module.refine(space,evaluator,calls,args.out,budget=490,goal=.75,wall_seconds=max(1,175-(time.monotonic()-start)))
    result.update(source_family=row['family_id'],source_pair=row['pair_id'],retained_study_best=old['best'],
        rerendered_start=baseline['metrics'],encoded_seed_max_pixel_difference=seed_pixel_difference,
        actual_public_render_count=len(evaluator.timings)+4,
        implementation_sha256=hashlib.sha256(Path(args.implementation).read_bytes()).hexdigest(),
        executor_identity_sha256=digest(evaluator.identity),cpu_seconds=time.process_time()-cpu,
        total_wall_seconds=time.monotonic()-start,
        peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)),
        opencv_threads=cv2.getNumThreads(),environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    atomic_json(Path(args.out)/'demo_result.json',result)
    np.savez_compressed(Path(args.out)/'replay_pixels.npz',initial=baseline_output,output=replay['output'],target=evaluator.target)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
