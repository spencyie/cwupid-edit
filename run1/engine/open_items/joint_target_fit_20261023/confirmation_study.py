"""Explicit root-released confirmation execution; engineering CLI stays gated.

No release is created here. A current externally pinned release, full metadata
preflight, original-role staging receipts and per-source decode ticket precede
every image decoder. All200 source fates remain visible in the host ledger.
"""
import argparse,copy,json,time,traceback
from pathlib import Path
import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from . import confirmation_release_v2 as guard
from .solver import atomic_json
from .sources import read,sha_file


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['release','release-sha256','release-host','source-root','source-path-map','policies','cfg','models','local-models','tokenizer','staging-index','out']:p.add_argument('--'+key,required=True)
    p.add_argument('--global-budget',type=int,default=900);p.add_argument('--joint-budget',type=int,default=1024)
    p.add_argument('--global-seconds',type=float,default=300);p.add_argument('--joint-seconds',type=float,default=300);p.add_argument('--goal',type=float,default=1.2)
    p.add_argument('--solver-v2-no-jacobian',action='store_true')
    # No source/category/shard/easy filter or runtime/backend override exists.
    p.set_defaults(runtime='v6',solver_version='v4',untrusted_native_masks='v1',native_guard='v1',export=True,
        seed_run=None,extra_seed_runs=[],only_family=[],stratum='all')
    return p


def configuration(args):
    from training_renderer import DEFAULT_RECONSTRUCTION
    args.source_maps=read(args.source_path_map)
    return {'backend':args.runtime,'cfg':args.cfg,'models':args.models,'local_models':args.local_models,
        'tokenizer':args.tokenizer,'reconstruction':DEFAULT_RECONSTRUCTION,'source_path_maps':args.source_maps}


def _closed_context(root,evaluator,contract,programs,budget):
    from policy_study_context_v1 import identity as context_identity
    summary=read(root/'summary.json');binding=read(root/'binding.json');closed=read(root/'closed_file_map.json')
    if closed['summary_sha256']!=sha_file(root/'summary.json'):raise ValueError('closed context summary bytes differ')
    for name,row in closed['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or sha_file(path)!=row['sha256'] or path.stat().st_size!=row['bytes']:raise ValueError('closed context artifact bytes differ')
    if (binding['source_float32_sha256']!=pixel_sha256(evaluator.original_canonical_rgb) or binding['executor_identity_sha256']!=digest(evaluator.identity)
        or binding['tool_contract_sha256']!=contract['contract_sha256'] or binding['program_roles']!={k:v['program_sha256'] for k,v in programs.items()}
        or binding['implementation']!=context_identity() or binding['budget_identity']!=budget.identity):raise ValueError('closed context source/program/runtime binding differs')
    return summary


def qualify_context(budget,evaluator,replay,selected,destination):
    from policy_tools_v4 import export_contract
    from policy_study_context_v1 import qualify_programs
    root=Path(destination)/'model_context';contract=export_contract(evaluator.renderer)
    programs={'canonical_primary':{'calls':replay['model_calls'],'program_sha256':replay['program_sha256']}}
    if selected is not None and selected.get('status')=='verified_native_selection':programs['native_selected']={'calls':selected['model_calls'],'program_sha256':selected['program_sha256']}
    try:
        if root.exists():summary=_closed_context(root,evaluator,contract,programs,budget)
        else:summary=qualify_programs(budget,contract,evaluator.original_canonical_rgb,programs,
            expected_source_sha256=pixel_sha256(evaluator.original_canonical_rgb),expected_executor_identity_sha256=digest(evaluator.identity),
            destination=root,program_roles=list(programs))
        if 'native_selected' not in programs:
            summary={**summary,'status':'context_pending_or_refused','missing_role_fates':{'native_selected':'native verification pending; no substituted program'}}
        return summary
    except Exception as error:
        fate={'status':'context_pending_or_refused','reason':type(error).__name__+': '+str(error),'program_roles':{k:v['program_sha256'] for k,v in programs.items()},
            'fresh_public_renderer_invocations':0,'fresh_native_exports':0,'scope':'selected source remains in denominator'}
        atomic_json(Path(destination)/'context_failure.json',fate);return fate


def close_case(case,result,binding):
    """Publish a case map or recover only from an earlier protected result pin.

    No renderer/decoder is called. The result pin is written BEFORE result.json
    by publish_case(), so a crash cannot silently authorize a changed metric.
    """
    case=Path(case);proof=read(case/'result_proof.json')
    if proof['result_semantic_sha256']!=digest(result) or proof['run_binding_sha256']!=digest(binding):raise ValueError('protected result metric/program/release pin differs')
    for name,row in proof['anchors'].items():
        path=(case/name).resolve()
        if not path.is_relative_to(case.resolve()) or sha_file(path)!=row['sha256'] or path.stat().st_size!=row['bytes']:raise ValueError('protected raw result anchor differs')
    path=case/'closed_file_map.json'
    actual={str(p.relative_to(case)):{'sha256':sha_file(p),'bytes':p.stat().st_size} for p in sorted(case.rglob('*')) if p.is_file() and p!=path}
    if path.exists():
        closed=read(path)
        if closed.get('run_binding_sha256')!=digest(binding) or closed.get('files')!=actual:raise ValueError('closed case file map or raw bytes differ; no rerender')
        return closed
    closed={'schema':'released-confirmation-case-closed-files/1','run_binding_sha256':digest(binding),'files':actual}
    atomic_json(path,closed);return closed


def publish_case(case,result,binding):
    case=Path(case);case.mkdir(parents=True,exist_ok=True)
    anchors={name:guard.reference(case/name) for name in ['decoded_extent_receipt.json','source_binding.json','witness_calls.json','witness_receipt.json','final_selected_calls.json','final_selected_bundle.json',
        'native_guard/verified_float32_proof.json','model_context/summary.json','model_context/closed_file_map.json'] if (case/name).is_file()}
    # Anchor keys are relative; physical paths are not trusted from metadata.
    anchors={name:{k:row[k] for k in ['sha256','bytes']} for name,row in anchors.items()}
    proof={'schema':'released-confirmation-result-proof/1','result_semantic_sha256':digest(result),'run_binding_sha256':digest(binding),'anchors':anchors}
    if (case/'result_proof.json').exists() and read(case/'result_proof.json')!=proof:raise ValueError('existing protected result pin differs')
    atomic_json(case/'result_proof.json',proof);atomic_json(case/'result.json',result);return close_case(case,result,binding)


def run(args):
    config=configuration(args);settings=guard.settings_from_args(args,read(args.policies));refs=guard.actual_source_refs(args.source_root)
    # Before even selecting/staging a decode candidate, root authority and all
    # actual arguments/runtime are checked. A missing or old release fails here.
    first=guard.verify_release(args.release,args.release_sha256,refs,host_id=args.release_host,actual_config=config,actual_settings=settings,
        boundary='before_decode',staging_index=args.staging_index,pair_id=_first_assigned(args.release,args.release_sha256,args.release_host))
    selection=guard.sources_v1._json(refs['selection']);rows=selection['rows'];assigned=set(first['assigned_pair_ids'])
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    binding={'release_sha256':args.release_sha256,'host_id':args.release_host,'assigned_pair_ids':first['assigned_pair_ids'],
        'source_snapshot_sha256':first['source_snapshot_sha256'],'actual_runtime_sha256':first['actual_runtime_sha256'],'settings':settings,'config':config}
    if (out/'run_binding.json').exists() and read(out/'run_binding.json')!=binding:raise ValueError('confirmation run binding changed; no results reused')
    atomic_json(out/'run_binding.json',binding);atomic_json(out/'initial_decode_ticket.json',first)
    release=guard.sources_v1._json({'path':args.release,'sha256':args.release_sha256})
    host_runtime=release['allowed_hosts'][args.release_host]
    if digest(host_runtime)!=first['actual_runtime_sha256']:raise ValueError('released full host runtime differs from fresh ticket')
    atomic_json(out/'host_runtime.json',host_runtime)
    ledger={row['pair_id']:{'pair_id':row['pair_id'],'family_id':row['family_id'],'stratum':row.get('stratum'),
        'status':'not_started' if row['pair_id'] in assigned else 'assigned_to_other_host'} for row in rows}
    atomic_json(out/'all200_fate_ledger.json',{'denominator':200,'run_binding':binding,'records':list(ledger.values())})
    import cv2,jpath_fast
    from training_executor import policy_renderer
    from .study import fit_one
    cv2.setNumThreads(0)
    inspection=guard.inspect_sources(refs,source_path_maps=config['source_path_maps']);registry=guard.source_registry(inspection)
    renderer=policy_renderer('v6',jpath_fast.Fast(args.cfg,args.models),registry,reconstruction=config['reconstruction'])
    if digest(renderer.identity)!=first['executor_identity_sha256'] or digest(registry)!=first['source_registry_sha256']:raise ValueError('actual execution renderer differs from release ticket')
    budget=guard.context_budget(config)
    def before_decode(row,physical):
        ticket=guard.verify_release(args.release,args.release_sha256,refs,host_id=args.release_host,actual_config=config,actual_settings=settings,
            boundary='before_decode',staging_index=args.staging_index,pair_id=row['pair_id'])
        if ticket['actual_runtime_sha256']!=binding['actual_runtime_sha256']:raise ValueError('released runtime changed before decoder')
        case=out/row['family_id'];case.mkdir(parents=True,exist_ok=True);atomic_json(case/'predecode_ticket.json',ticket)
    normalized={row['pair_id']:{'pair_id':row['pair_id'],'host_id':args.release_host,'status':'pending','release_sha256':args.release_sha256,
        'fate':{'stage':'assignment','reason':'not_started' if row['pair_id'] in assigned else 'assigned_to_other_host'},'training_admitted':False} for row in rows}
    for row in rows:
        if row['pair_id'] not in assigned:continue
        case=out/row['family_id'];resultpath=case/'result.json';start=time.monotonic()
        if resultpath.exists():
            result=read(resultpath)
            if result.get('confirmation_run_binding_sha256')!=digest(binding):raise ValueError('stored result belongs to another released run')
            close_case(case,result,binding)
        else:
            try:
                result=fit_one(row,case,renderer,registry,args,pre_decode=before_decode,
                    context_qualifier=lambda evaluator,replay,selected,dest:qualify_context(budget,evaluator,replay,selected,dest))
            except Exception as error:
                case.mkdir(parents=True,exist_ok=True);(case/'failure_traceback.txt').write_text(traceback.format_exc())
                result={'pair_id':row['pair_id'],'family_id':row['family_id'],'stratum':row.get('stratum'),'status':'pending_or_refused',
                    'reason':type(error).__name__+': '+str(error),'elapsed_seconds':time.monotonic()-start,'model_context':{'status':'context_pending_or_refused'},'training_admission':'excluded confirmation study source'}
            result['confirmation_run_binding_sha256']=digest(binding);result['release_sha256']=args.release_sha256;result['host_id']=args.release_host
            publish_case(case,result,binding)
        from .confirmation_outcomes import verify_case
        normalized[row['pair_id']]=verify_case(row,case,out,args,refs,config,host_runtime)
        atomic_json(out/'all200_native_outcome_ledger.json',{'denominator':200,'run_binding_sha256':digest(binding),'records':list(normalized.values())})
        ledger[row['pair_id']]=result
        atomic_json(out/'all200_fate_ledger.json',{'denominator':200,'run_binding':binding,'records':list(ledger.values())})
        print(json.dumps({'pair_id':row['pair_id'],'status':result['status'],'canonical':result.get('best'),'native_terminal':result.get('native_terminal_status'),'context':result.get('model_context',{}).get('status')}),flush=True)
    from confirmation_outcome_audit_v1 import audit
    report=audit(Path(refs['selection']['path']).read_bytes(),Path(args.release).read_bytes(),
        [normalized[pair] for pair in assigned],expected_release_sha256=args.release_sha256)
    atomic_json(out/'native_outcome_host_audit.json',report)
    return {'denominator':200,'records':list(ledger.values()),'normalized_records':list(normalized.values()),'run_binding':binding,'native_outcome_host_audit':report}


def _first_assigned(path,sha,host):
    # Reading a trusted release is not pixel access. No inferred host selection.
    release=guard.sources_v1._json({'path':path,'sha256':sha});values=release.get('assignments',{}).get(host,[])
    if not values:raise guard.GuardError('no exact source assignment exists for this host')
    return values[0]


def main():run(parser().parse_args())


if __name__=='__main__':main()
