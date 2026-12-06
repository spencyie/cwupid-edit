"""Frozen engineering cohort: global warm fit then actual-policy local joint fit.

No confirmation pixels are staged/read by this entry point. All assigned fates,
including unavailable source/geometry/export, stay in the denominator.
"""
import argparse,html,time,traceback,resource,sys,os
from pathlib import Path
import numpy as np
import jpath_fast,recipe_renderer as rr
from action_units_v2 import digest,canonical
from policy_renderer_v3 import PolicyRenderer
from policy_seed_v3 import build_local_seed
from training_renderer_io import decode_srgb
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from .sources import registry,verify,read,sha_file
from .space import PolicySpace,geometry_enabled
from .local_space import LocalPolicySpace
from .evaluator_v3 import PolicyV3Evaluator
from .solver import Search,atomic_json
from .aggregate import summarize
from .pilot import sheet
from .accounting import geometry_point_budget


def source_global_calls(row,renderer):
    calls=[];pending=[]
    for call in (row.get('label') or {}).get('action',[]):
        if call['op'] in ['dehaze','clarity']:
            pending.append({'native_action':call,'search_seed':'new tools zero; full signed amount and color independently searched'});continue
        if call['op'] not in renderer.legacy_order:
            pending.append({'native_action':call,'search_seed':'not policy-accessible as serialized; no hidden execution'});continue
        call={'op':call['op'],'params':dict(call['params'])}
        if call['op']=='look':
            call['params']['name']=html.unescape(call['params']['name'])
            if call['params']['name'] not in renderer.look_catalog:
                pending.append({'native_action':call,'search_seed':'unregistered look; all registered categories remain searchable'});continue
        calls.append(call)
    return calls,pending


def source_path(assigned,mappings=None):
    """Rebind physical staging paths without altering frozen source metadata."""
    original=Path(assigned['path'])
    for before,after in sorted((mappings or {}).items(),key=lambda item:-len(item[0])):
        before=Path(before);after=Path(after)
        if not before.is_absolute() or not after.is_absolute():raise ValueError('source path maps must be absolute')
        try:relative=original.relative_to(before)
        except ValueError:continue
        rebound=(after/relative).resolve()
        if not rebound.is_relative_to(after.resolve()):raise ValueError('source path mapping escapes its sealed local root')
        return rebound
    return original


def admit_geometry(source_shape,target_shape,flags,identity):
    source_ratio=source_shape[1]/source_shape[0];target_ratio=target_shape[1]/target_shape[0]
    if abs(source_ratio-target_ratio)>max(1/source_shape[0],1/target_shape[0]):
        raise ValueError('source/final aspect differs; same-aspect policy geometry cannot resize the target canvas')
    if flags.get('needs_homography') is True and not geometry_enabled(identity):
        raise ValueError('source/final geometry requires explicit homography unavailable in this actual runtime')


def local_seed_for_frame(parsed,frame,geometry_binding,identity,model_dir):
    if not geometry_enabled(identity):
        return build_local_seed(parsed,frame,geometry_binding=geometry_binding,model_dir=model_dir)
    # A geometry proposal can change after this seed is constructed. Native
    # masks have original-coordinate provenance; keeping their geometry fixed
    # in the edited frame would falsely claim alignment. Until an explicit
    # finite seed transformation is available, retain that fate and search
    # independently valid generic public masks in the edited frame instead.
    corrections=(parsed.get('local') or {}).get('corrections',[])
    return {'mask_specs':{},'source_calls':[],
        'receipt':{'status':'pending_native_mask_frame_conversion' if corrections else 'no_native_local_corrections',
            'reason':'absolute warp is jointly searchable; original-coordinate native masks are not transformed',
            'native_geometry_binding':geometry_binding,'active_frame_source_sha256':frame.source_sha256,
            'retained_native_local_evidence':parsed.get('_fit_native_local_evidence'),
            'native_correction_count':len(corrections),
            'native_correction_fates':[{'correction_index':i,'status':'pending_original_to_edited_finite_geometry_conversion'} for i in range(len(corrections))],
            'executable_mask_seed':'generic public finite masks only; known public-program warm starts are replayed separately',
            'native_source_alignment_claim':False}}


def record_decoded_extents(out,source_shape,target_shape,assigned):
    # Use only the two arrays already decoded after the source-byte guard.
    # Persist before geometry admission so refused geometry retains its fate.
    source_shape=list(source_shape);target_shape=list(target_shape)
    value={'schema':'verified-original-decoded-extents/1','pair_id':assigned['pair_id'],
        'source_shape_hwc':source_shape,'target_shape_hwc':target_shape,
        'same_native_grid':source_shape==target_shape,'native_export_grid':'original source',
        'original_role_sha256':{role:assigned['expected_images'][role]['sha256'] for role in ['before_jpg','final_jpg']},
        'extra_decodes':0,'extra_public_or_native_invocations':0,
        'fate':'native_grid_match' if source_shape==target_shape else 'native_grid_mismatch_pending_actual_target_grid_export',
        'scope':'extent evidence only; geometry admission unchanged; mismatch is not output-space impossibility'}
    atomic_json(out/'decoded_extent_receipt.json',value);return value


def fit_one(assigned,out,renderer,source_registry,args,*,pre_decode=None,context_qualifier=None):
    start=time.monotonic();cpu_start=time.process_time();root=source_path(assigned,args.source_maps);out.mkdir(parents=True,exist_ok=True)
    if pre_decode is not None:pre_decode(assigned,root)
    row,source_binding,stage_receipt=verify(assigned,root_override=root)
    # Every retained native XML and frozen image byte was checked above before
    # either before/final JPEG is decoded.
    source=decode_srgb(root/'before.jpg');target=decode_srgb(root/'final.jpg')
    record_decoded_extents(out,source.shape,target.shape,assigned)
    flags=row.get('flags',{})
    admit_geometry(source.shape,target.shape,flags,renderer.identity)
    template=read(root/'translated_recipe.json') if (root/'translated_recipe.json').exists() else rr.recipe_from_settings({})
    evaluator=PolicyV3Evaluator(renderer,source,target,template,row['pair_id'])
    calls,pending=source_global_calls(row,renderer)
    try:
        source_metric=evaluator(calls);source_output=evaluator.last[1].copy();source_refusal=None
    except Exception as error:
        source_refusal=type(error).__name__+': '+str(error);source_metric=None;source_output=evaluator.context.frame.canonical_rgb.copy()
    neutral=evaluator([])
    binding={'selection_source':assigned,'native_row_sha256':digest(row),'stage_receipt_sha256':digest(stage_receipt),
        'source_registry_sha256':digest(source_registry),'executor_identity_sha256':digest(evaluator.identity),
        'canonical_target_sha256':pixel_sha256(evaluator.target),'decoded_source_sha256':evaluator.original_source_sha256,
        'original_canonical_source_sha256':pixel_sha256(evaluator.original_canonical_rgb),'native_target_sha256':pixel_sha256(evaluator.native_target),
        'geometry_flags':flags,'source_shape':list(source.shape),'target_shape':list(target.shape),
        'actual_geometry_contract':evaluator.identity.get('geometry_contract'),
        'native_action_seed_pending':pending,'native_global_seed_refusal':source_refusal,
        'terminal_native_guard':getattr(args,'native_guard','none'),
        'native_global_seed_metric':source_metric,'neutral_metric':neutral,
        'physical_source_path_binding':{'frozen_path':assigned['path'],'actual_path':str(root),'source_path_maps':args.source_maps},
        'scope':'diagnostic finite witnesses; no SFT/source/prompt admission implied'}
    path=out/'source_binding.json'
    if path.exists() and read(path)!=binding:raise ValueError('frozen source/executor/decoding binding changed across study resume')
    atomic_json(path,binding)
    prior_programs={};prior_metrics={}
    for seed_run in ([args.seed_run] if args.seed_run else [])+args.extra_seed_runs:
        prior_path=Path(seed_run)/row['family_id']/'witness_calls.json'
        prior_binding=prior_path.parent/'source_binding.json'
        if prior_path.exists() and prior_binding.exists():
            old=read(prior_binding)
            if old['canonical_target_sha256']!=pixel_sha256(evaluator.target) or old['decoded_source_sha256']!=evaluator.original_source_sha256:raise ValueError('prior witness belongs to different actual source/target pixels')
            prior_calls=read(prior_path)
            # A changed contract must execute the complete old finite witness
            # before it can be used as a seed; metadata alone is insufficient.
            prior_replay=evaluator.replay(prior_calls)
            seed_name=str(Path(seed_run).resolve());prior_programs[seed_name]=prior_calls;prior_metrics[seed_name]=prior_replay['metrics']
    global_seeds={}
    for name,prior_calls in prior_programs.items():
        if all(c['op']!='mask' and 'target' not in c['params'] for c in prior_calls):global_seeds['prior-actual-witness/'+name]=prior_calls
    global_space=PolicySpace(evaluator.identity,calls,renderer.look_catalog.keys(),seed_programs=global_seeds)
    if args.solver_version=='v4':
        from .solver_v4 import PhysicalFineSearch
        search_class=PhysicalFineSearch
    elif args.solver_version=='v3':
        from .solver_v3 import TopologySearch
        search_class=TopologySearch
    elif args.solver_version=='v2':
        from .solver_v2 import AllocationSearch
        search_class=AllocationSearch
    else:search_class=Search
    global_search=search_class(global_space,evaluator,out/'global',{'budget':args.global_budget,'wall_seconds':args.global_seconds,'per_pair_goal':args.goal,
        **({'allocation_stage':'global','use_jacobian':False} if args.solver_version in {'v2','v3','v4'} else {})})
    global_result=global_search.run()
    if global_result['best'] is None:raise ValueError('no finite global-policy seed found')
    best=global_result['best'];global_calls=best.get('model_calls') or global_space.calls(np.array(best['vector']),best['look'],best['bw'])
    global_replay=evaluator.replay(global_calls)
    atomic_json(out/'global_witness_calls.json',global_replay['model_calls'])
    # Only explicit aligned source-frame metadata guides native mask seeds.
    # Unknown native geometry is recorded as pending; independently valid
    # generic public masks may still be searched against target loss.
    parsed=dict(template)
    if geometry_enabled(evaluator.identity):
        # Preserve raw source evidence without invoking a native geometry/mask
        # translator whose unavailable frame conversion cannot block otherwise
        # valid public warp + generic-mask search.
        evidence_path=root/'parsed_native_local_corrections.json'
        if evidence_path.exists():
            evidence=read(evidence_path);after=evidence.get('after') or {}
            parsed['local']={'corrections':after.get('correction_nodes',[])}
            parsed['_fit_native_local_evidence']={'file_sha256':sha_file(evidence_path),
                'source_xmp_sha256':after.get('source_xmp_sha256'),
                'structural_local_present':after.get('structural_local_present'),
                'coordinate_conversion':'pending; raw source evidence is not an executable local action'}
    elif (root/'translated.xmp').exists():
        import jpath_masks
        parsed=jpath_masks.attach(template,(root/'translated.xmp').read_bytes())
    geometry_binding={'source_sha256_float32':evaluator.original_source_sha256,
        'framing_matches':flags.get('framing_matches'),'needs_homography':flags.get('needs_homography')}
    seed=local_seed_for_frame(parsed,evaluator.context.frame,geometry_binding,evaluator.identity,args.local_models)
    atomic_json(out/'native_local_seed_receipt.json',seed['receipt'])
    joint_calls=calls+seed['source_calls']
    masks=dict(seed['mask_specs'])
    for prior_calls in prior_programs.values():
        for call in prior_calls:
            if call['op']=='mask':masks[call['params']['name']]=call['params']['spec']
    topology=None;untrusted=None;joint_budget=args.joint_budget;joint_seconds=args.joint_seconds
    if args.solver_version in {'v3','v4'}:
        from .topology_v3 import select
        candidates=[(global_replay['metrics'],global_replay['model_calls']),*[(prior_metrics[name],calls) for name,calls in prior_programs.items()]]
        _,base_calls=min(candidates,key=lambda item:item[0]['de00_mean'])
        topology=select(evaluator,base_calls,out/'topology_selection',retained_masks=masks,native_seed_receipt=seed['receipt'],
            budget=args.joint_budget,wall_seconds=args.joint_seconds)
        masks.update(topology['selected_mask_specs']);joint_budget=topology['remaining_joint_budget'];joint_seconds=topology['remaining_joint_wall_seconds']
    if getattr(args,'untrusted_native_masks','none')=='v1':
        from .untrusted_stage_v1 import select as select_untrusted
        candidates=[(global_replay['metrics'],global_replay['model_calls']),*[(prior_metrics[name],calls) for name,calls in prior_programs.items()]]
        if topology is not None and topology['best'] is not None:candidates.append((topology['best']['metrics'],topology['best']['model_calls']))
        _,hypothesis_base=min(candidates,key=lambda item:item[0]['de00_mean'])
        untrusted=select_untrusted(evaluator,template,hypothesis_base,out/'untrusted_native_selection',
            geometry_binding=geometry_binding,retained_masks=masks,model_dir=args.local_models,native_xmp_path=root/'translated.xmp',
            budget=joint_budget,wall_seconds=joint_seconds)
        masks.update(untrusted['selected_mask_specs']);joint_budget=untrusted['remaining_joint_budget'];joint_seconds=untrusted['remaining_joint_wall_seconds']
        if untrusted['selected_mask_specs'] and untrusted['best'] is not None:
            # Only the selected complete geometry/controls enter refinement.
            # Every other hypothesis remains a scored literal, with no branch.
            joint_calls+= [c for c in untrusted['best']['model_calls'] if c['params'].get('target') in untrusted['selected_mask_specs']]
    local=LocalPolicySpace(masks,joint_calls,include_generic=True,look_names=renderer.look_catalog.keys(),identity=evaluator.identity)
    joint_seeds={'executed-global-fit':global_replay['model_calls']}
    for name,prior_calls in prior_programs.items():joint_seeds['prior-actual-witness/'+name]=prior_calls
    if topology is not None:
        if topology['best'] is not None:joint_seeds['topology-best-literal']=topology['best']['model_calls']
        joint_seeds['topology-literal-base']=topology['literal_base']
        joint_seeds.update({'allkind-proposal/'+name:calls for name,calls in topology['programs'].items()})
    if untrusted is not None and untrusted['best'] is not None:
        joint_seeds['untrusted-native-best-literal']=untrusted['best']['model_calls']
    joint_space=PolicySpace(evaluator.identity,joint_calls,renderer.look_catalog.keys(),local_adapter=local,
        seed_programs=joint_seeds)
    if topology is not None:joint_space.initial_only_seed_programs.update(name for name in joint_seeds if name.startswith(('allkind-proposal/','topology-')))
    if untrusted is not None:joint_space.initial_only_seed_programs.update(name for name in joint_seeds if name.startswith('untrusted-native-'))
    joint_search=search_class(joint_space,evaluator,out/'joint',{'budget':joint_budget,'wall_seconds':joint_seconds,'per_pair_goal':args.goal,
        **({'allocation_stage':'joint','use_jacobian':not args.solver_v2_no_jacobian} if args.solver_version in {'v2','v3','v4'} else {})})
    joint_result=joint_search.run()
    if joint_result['best'] is None:raise ValueError('no finite joint-policy witness found')
    best=joint_result['best'];joint_calls=best.get('model_calls') or joint_space.calls(np.array(best['vector']),best['look'],best['bw'])
    final_witness_origin='joint_search'
    if topology is not None and topology['best'] is not None and topology['best']['metrics']['de00_mean']<best['metrics']['de00_mean']:
        joint_calls=topology['best']['model_calls'];final_witness_origin='retained_topology_literal'
    if untrusted is not None and untrusted['best'] is not None:
        # Compare against the currently selected literal, including topology,
        # rather than accidentally replacing a better independent witness.
        current_metric=topology['best']['metrics'] if final_witness_origin=='retained_topology_literal' else best['metrics']
        if untrusted['best']['metrics']['de00_mean']<current_metric['de00_mean']:
            joint_calls=untrusted['best']['model_calls'];final_witness_origin='retained_untrusted_native_literal'
    native_guard=None;final_selected=None
    if getattr(args,'native_guard','none')=='v1':
        from .native_guard_bundle_v1 import terminal_replay
        replay,native_guard,final_selected=terminal_replay(evaluator,joint_calls,out)
    else:replay=evaluator.replay(joint_calls,export=args.export)
    if replay['metrics']['de00_mean']>global_replay['metrics']['de00_mean']+1e-5:raise ValueError('joint study failed to retain its concrete global witness')
    atomic_json(out/'witness_calls.json',replay['model_calls']);atomic_json(out/'witness_receipt.json',replay['receipt'])
    active_frame_verified=not replay.get('cached_guard_resume',False)
    pixels={'source':evaluator.original_canonical_rgb,'target':evaluator.target,'output':replay['output'],'baseline':source_output,'global_fit':global_replay['output']}
    if active_frame_verified:pixels['edited_source']=evaluator.context.frame.canonical_rgb
    np.savez_compressed(out/'witness_pixels.npz',**pixels)
    sheet(out,evaluator.original_canonical_rgb,source_output,replay['output'],evaluator.target)
    from skimage.color import rgb2lab,deltaE_ciede2000
    from policy_masks_v3 import definitions
    specs,_=definitions(replay['model_calls']);mask_registry=evaluator.context._registry(specs) if active_frame_verified else None
    geometry_budget=geometry_point_budget(replay['model_calls'],replay['receipt'])
    de=deltaE_ciede2000(rgb2lab(replay['output']),rgb2lab(evaluator.target));region_metrics={}
    for name in specs:
        if mask_registry is None:
            region_metrics[name]={'status':'pending_cached_resume_frame_restore','reason':'no uncharged geometry replay merely for regional diagnostics'};continue
        weight=mask_registry.canonical(name);inside=weight>=.5;outside=weight==0
        region_metrics[name]={'mean_weight':float(weight.mean()),'half_region_fraction':float(inside.mean()),'exact_zero_fraction':float(outside.mean()),
            'human_final_inside_de00':float(de[inside].mean()) if inside.any() else None,
            'human_final_zero_region_de00':float(de[outside].mean()) if outside.any() else None}
    from PIL import Image
    import cv2
    heat=cv2.applyColorMap(np.rint(np.clip(de/10,0,1)*255).astype('uint8'),cv2.COLORMAP_TURBO)[...,::-1]
    Image.fromarray(heat).save(out/'error_map_de00_0_to_10.png')
    if args.export and native_guard is None:
        from PIL import Image
        Image.fromarray(np.rint(np.clip(replay['native_output'],0,1)*255).astype('uint8')).save(out/'native_export.png')
        atomic_json(out/'native_export_receipt.json',replay['native_receipt'])
    result={'pair_id':row['pair_id'],'family_id':row['family_id'],'stratum':assigned['stratum'],'status':'witness',
        'neutral':neutral,'native_global_seed':source_metric,'global_fit':global_replay['metrics'],'best':replay['metrics'],
        'global_evaluations':global_result['evaluations'],'joint_evaluations':joint_result['evaluations']+(0 if topology is None else topology['phase_cost_units'])+(0 if untrusted is None else untrusted['phase_cost_units']),
        'solver_version':args.solver_version,
        'allocation_ledger':{'global':global_result.get('allocation'),'joint':joint_result.get('allocation')},
        'topology_selection':topology,'untrusted_native_selection':untrusted,'final_witness_origin':final_witness_origin,
        'native_guard':native_guard,'final_selected':final_selected,
        'native_terminal_status':'not_requested' if native_guard is None else native_guard['status'],
        'study_budget_accounting':{'fit_global_units':global_result['evaluations'],
            'fit_joint_units':joint_result['evaluations']+(0 if topology is None else topology['phase_cost_units'])+(0 if untrusted is None else untrusted['phase_cost_units']),
            'terminal_extra_public_invocation_units':0 if native_guard is None else native_guard['invocation_units'],
            'search_plus_terminal_units':global_result['evaluations']+joint_result['evaluations']+(0 if topology is None else topology['phase_cost_units'])+(0 if untrusted is None else untrusted['phase_cost_units'])+(0 if native_guard is None else native_guard['invocation_units']),
            'untrusted_native_literal_phase_units':0 if untrusted is None else untrusted['phase_cost_units'],
            'declared_fit_caps':{'global_units':args.global_budget,'joint_units':args.joint_budget,'global_wall_seconds':args.global_seconds,'joint_wall_seconds':args.joint_seconds},
            'declared_terminal_extra_caps':None if native_guard is None else native_guard['protocol'],
            'terminal_elapsed_seconds':0 if native_guard is None else native_guard['elapsed_seconds'],
            'scope':'terminal phase is extra; source/seed/replay overhead and current-process invocations remain in evaluation_timing and case elapsed_seconds'},
        'per_phase_coverage':{'global':global_result.get('per_phase_coverage'),'joint':joint_result.get('per_phase_coverage')},
        'global_unattempted_dimensions':global_result['dimensions_unattempted'],
        'joint_unattempted_dimensions':joint_result['dimensions_unattempted'],
        'look_categories_unattempted':joint_result.get('look_categories_unattempted'),
        'native_local_seed':seed['receipt'],'public_rl_replay':replay['replay_status'],
        'program_sha256':replay['program_sha256'],'model_calls':len(replay['model_calls']),
        'model_json_bytes':len(canonical(replay['model_calls'])),'executor_identity_sha256':digest(evaluator.identity),
        'mask_count':len(specs),'geometry_points':geometry_budget['total'],'geometry_point_budget':geometry_budget,
        'target_region_metrics':region_metrics,
        'edited_source_frame_status':'actual_primary_frame' if active_frame_verified else 'pending_cached_resume_frame_restore',
        'geometry':replay['receipt'].get('geometry'),
        'source_binding_sha256':digest(binding),'evaluation_timing':evaluator.timing_receipt(),
        'elapsed_seconds':time.monotonic()-start,'export':replay.get('export_diagnostics'),
        'cpu_seconds':time.process_time()-cpu_start,
        'worker_peak_rss_through_case_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)),
        'source_geometry_alignment_claim':('native mask conversion pending; explicit policy masks use the fitted edited-source frame' if geometry_enabled(evaluator.identity) else
            'native metadata confirmed' if flags.get('framing_matches') is True else 'native geometry uncertain; generic public geometry only'),
        'training_admission':'pending separate native/source/quality/prompt gates'}
    if context_qualifier is not None:
        result['model_context']=context_qualifier(evaluator,replay,final_selected,out)
        result['elapsed_seconds']=time.monotonic()-start;result['cpu_seconds']=time.process_time()-cpu_start
        result['worker_peak_rss_through_case_bytes']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',required=True);p.add_argument('--selection-sha256',required=True)
    p.add_argument('--cfg',required=True);p.add_argument('--models',required=True);p.add_argument('--local-models',required=True)
    p.add_argument('--out',required=True);p.add_argument('--global-budget',type=int,default=900);p.add_argument('--joint-budget',type=int,default=3600)
    p.add_argument('--global-seconds',type=float,default=300);p.add_argument('--joint-seconds',type=float,default=1200)
    p.add_argument('--goal',type=float,default=.75);p.add_argument('--seed-run');p.add_argument('--extra-seed-run',dest='extra_seed_runs',action='append',default=[])
    p.add_argument('--solver-version',choices=['v1','v2','v3','v4'],default='v1');p.add_argument('--solver-v2-no-jacobian',action='store_true')
    p.add_argument('--native-guard',choices=['none','v1'],default='none',help='Explicit extra terminal phase: up to24 public invocations/480s, four native exports including verification; canonical witness stays primary')
    p.add_argument('--untrusted-native-masks',choices=['none','v1'],default='none',help='Optional initial-only uncertain native geometry hypotheses: <=4 literal calls and min(60s,10%% remaining joint wall), charged inside joint caps; no alignment/admission claim')
    p.add_argument('--only-family',action='append',default=[])
    p.add_argument('--runtime',choices=['v3','v4','v5','v6'],default='v3');p.add_argument('--source-path-map')
    p.add_argument('--shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0)
    p.add_argument('--stratum',choices=['all','global','local'],default='all');p.add_argument('--export',action='store_true')
    args=p.parse_args()
    if args.untrusted_native_masks!='none' and (args.runtime not in {'v5','v6'} or args.solver_version not in {'v3','v4'}):raise ValueError('uncertain native mask hypotheses require explicit geometry runtime v5/v6 and initial-only solver v3/v4')
    args.source_maps={} if args.source_path_map is None else read(args.source_path_map)
    if not isinstance(args.source_maps,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in args.source_maps.items()):raise ValueError('source path mapping must be an explicit string-to-string JSON object')
    import cv2
    # OpenCV5/GCD on these Macs accepts0 as explicit sequential execution;
    # setNumThreads(1) still reports8. Verified against the actual runtime and
    # official OpenCV core utility docs (GCD supports values<=0).
    cv2.setNumThreads(0)
    if args.shards<1 or not 0<=args.shard_index<args.shards:raise ValueError('invalid deterministic study shard')
    selection,source_registry=registry(args.selection,args.selection_sha256);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    regpath=out/'study_source_registry.json'
    if regpath.exists() and read(regpath)!=source_registry:raise ValueError('source registry changed')
    atomic_json(regpath,source_registry)
    F=jpath_fast.Fast(args.cfg,args.models)
    if args.runtime=='v6':
        from policy_native_v6.runtime import NativePolicyRenderer
        renderer=NativePolicyRenderer(F,source_admission_registry_sha256=digest(source_registry))
    elif args.runtime=='v5':
        from policy_geometry_v5.runtime import GeometryPolicyRenderer
        renderer=GeometryPolicyRenderer(F,source_admission_registry_sha256=digest(source_registry))
    elif args.runtime=='v4':
        from policy_detail_v4.runtime import DetailPolicyRenderer
        renderer=DetailPolicyRenderer(F,source_admission_registry_sha256=digest(source_registry))
    else:renderer=PolicyRenderer(F,source_admission_registry_sha256=digest(source_registry))
    atomic_json(out/'runtime_execution.json',{'python':sys.version,'platform':sys.platform,'opencv_thread_request':0,'opencv_threads':cv2.getNumThreads(),
        'environment':{name:os.environ.get(name) for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']},
        'source_registry_sha256':digest(source_registry),'executor_identity_sha256':digest(renderer.identity),
        'policy_runtime':args.runtime,'source_path_maps':args.source_maps,
        'solver_version':args.solver_version,'only_family':args.only_family,
        'untrusted_native_masks':args.untrusted_native_masks,
        'native_guard':args.native_guard,'native_guard_protocol':None if args.native_guard=='none' else __import__(__package__+'.native_guard_v1',fromlist=['DEFAULTS']).DEFAULTS,
        'scope':'one bounded CPU process; offline target fitting, no model training'})
    assigned=selection['rows'];outcomes=[]
    if args.only_family and not set(args.only_family)<=set(r['family_id'] for r in assigned):raise ValueError('diagnostic family is outside the frozen engineering selection')
    for index,row in enumerate(assigned):
        case=out/row['family_id'];resultpath=case/'result.json'
        if resultpath.exists():outcomes.append(read(resultpath));continue
        if args.only_family and row['family_id'] not in args.only_family:continue
        if index%args.shards!=args.shard_index or (args.stratum!='all' and row['stratum']!=args.stratum):continue
        try:result=fit_one(row,case,renderer,source_registry,args)
        except Exception as error:
            case.mkdir(parents=True,exist_ok=True);(case/'failure_traceback.txt').write_text(traceback.format_exc())
            result={'pair_id':row['pair_id'],'family_id':row['family_id'],'stratum':row.get('stratum'),'status':'pending_or_refused',
                'error_type':type(error).__name__,'error':str(error),'search_failure':'not proof of impossibility'}
        atomic_json(resultpath,result);outcomes.append(result)
        print(__import__('json').dumps({key:value for key,value in result.items() if key not in ['native_local_seed','joint_unattempted_dimensions','global_unattempted_dimensions']}),flush=True)
        atomic_json(out/f'summary_shard_{args.shard_index}.json',summarize(assigned,outcomes))
    atomic_json(out/f'summary_shard_{args.shard_index}.json',summarize(assigned,outcomes))
    return 0

if __name__=='__main__':raise SystemExit(main())
