"""Automatic released-case raw verification; no new renderer invocation.

Every actual verifier path is supplied by the released host and deterministic
case layout. Its once-pinned callable rechecks original bytes, protected floats,
metrics, State events and source-only context. Failures retain the source.
Outputs live outside the immutable closed raw case.
"""
import hashlib,json,time
from pathlib import Path
from action_units_v2 import digest
from .solver import atomic_json
from .sources import read,sha_file


def metadata_paths(case,program):
    case=Path(case);context=case/'model_context'
    return {
        'source_binding':case/'source_binding.json','selected_calls':case/'final_selected_calls.json',
        'selected_bundle':case/'final_selected_bundle.json','native_binding':case/'native_guard/binding.json',
        'native_summary':case/'native_guard/summary.json','native_float_proof':case/'native_guard/verified_float32_proof.json',
        'canonical_state_receipt':case/'native_guard/final_selected_canonical_receipt.json',
        'native_state_receipt':case/'native_guard/final_selected_native_receipt.json',
        'native_candidate_receipt':case/'native_guard'/program/'native_receipt.json',
        'context_binding':context/'binding.json','context_summary':context/'summary.json',
        'context_file_map':context/'closed_file_map.json','context_calls':context/program/'calls.json',
        'context_receipt':context/program/'context_receipt.json','tool_contract':context/'tool_contract.json'}


def verify_case(row,case,run_root,args,refs,config,host_runtime):
    """Call the actual verifier automatically, never ask for case approval."""
    start=time.monotonic();run_root=Path(run_root).resolve();case=Path(case).resolve()
    destination=run_root/'raw_outcome_verification'/row['pair_id']/str(time.time_ns())
    destination.mkdir(parents=True,exist_ok=False)
    record={'pair_id':row['pair_id'],'host_id':args.release_host,'status':'pending','release_sha256':args.release_sha256,
        'executor_identity_sha256':host_runtime['executor_identity_sha256'],'training_admitted':False,
        'fate':{'stage':'actual_raw_outcome_verification','reason':'not_completed'}}
    checked=None;operations=None
    try:
        if not case.is_relative_to(run_root):raise ValueError('raw case escapes released run root')
        calls=read(case/'final_selected_calls.json');program=digest(calls)
        paths=metadata_paths(case,program);raws={};pins={}
        for name,path in paths.items():
            if path.is_symlink() or not path.resolve().is_relative_to(case):raise ValueError('raw metadata path escapes closed case')
            raw=path.read_bytes();raws[name]=raw;pins[name]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
        from confirmation_outcome_loader_v1.loader import inspect_metadata,normalize
        from confirmation_raw_verifier_v1.verifier import Binding,Verifier
        case_binding={'cohort':'confirmation','pair_id':row['pair_id'],'host_id':args.release_host,
            'selection_raw_sha256':refs['selection']['sha256'],'release_sha256':args.release_sha256,
            'executor_identity_sha256':host_runtime['executor_identity_sha256']}
        plan=inspect_metadata(raws,pins,assigned=row,case_binding=case_binding)
        atomic_json(destination/'metadata_plan.json',plan)
        code=host_runtime['frozen_code_snapshot']
        actual=Verifier(Binding(case_root=case,context_root=case/'model_context',closed_root=case,
            closed_map=case/'closed_file_map.json',closed_map_sha256=sha_file(case/'closed_file_map.json'),
            selection_path=Path(refs['selection']['path']).resolve(),selection_sha256=refs['selection']['sha256'],
            source_maps=config['source_path_maps'],tokenizer_root=Path(config['tokenizer']).resolve(),
            code_root=Path(code['root']).resolve(),code_manifest=Path(code['manifest']['path']).resolve(),
            code_manifest_sha256=code['manifest']['sha256'],host_id=args.release_host,
            release_path=Path(args.release).resolve(),release_sha256=args.release_sha256,
            host_runtime=run_root/'host_runtime.json',predecode_ticket=case/'predecode_ticket.json'))
        class Recorded:
            def identity(self):return actual.identity()
            def verify(self,plan,*,metadata):
                nonlocal checked
                checked=actual.verify(plan,metadata=metadata)
                atomic_json(destination/'actual_verification_receipt.json',checked)
                return checked
        record=normalize(plan,metadata=raws,verifier=Recorded(),expected_verifier_identity=host_runtime['raw_outcome_verifier_identity'])
        operations=actual.operations
    except Exception as error:
        record['fate']={'stage':'actual_raw_outcome_verification','reason':type(error).__name__+': '+str(error)}
    atomic_json(destination/'normalized_record.json',record)
    summary={'schema':'released-case-raw-outcome-verification/1','pair_id':row['pair_id'],'status':record['status'],
        'seconds':time.monotonic()-start,'verifier_identity':host_runtime['raw_outcome_verifier_identity'],
        'closed_case_map_sha256':sha_file(case/'closed_file_map.json'),'operations':operations,
        'fresh_renderer_native_or_model_invocations':0,'source_fate_retained':True,
        'scope':'actual raw verification only; no source substitution or training admission'}
    atomic_json(destination/'summary.json',summary)
    mapping={str(p.relative_to(destination)):{'sha256':sha_file(p),'bytes':p.stat().st_size} for p in sorted(destination.rglob('*')) if p.is_file()}
    atomic_json(destination/'closed_file_map.json',{'schema':'raw-outcome-verification-closed-files/1','files':mapping,'file_map_sha256':digest(mapping)})
    return record
