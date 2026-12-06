"""Optional initial-only uncertain-native literal screening, shared joint caps.

Preparation never calls the renderer. Up to four literal programs are each
evaluated once, independently of the fit goal. There are no extra search
branches, label conversions, alignment promises or confirmation privileges.
"""
import copy,hashlib,json,time
from pathlib import Path
from action_units_v2 import digest,canonical
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_masks_v3 import definitions,point_count,MAX_MASKS,MAX_POINTS
from .solver import atomic_json
from . import untrusted_native_v1 as proposals

VERSION='uncertain-finite-native-literal-stage/20261023-v1'


def select(evaluator,recipe,base_calls,destination,*,geometry_binding,retained_masks=None,
           model_dir=None,native_xmp_path=None,budget=3600,wall_seconds=1200,_propose=None):
    """Charge prep plus <=4 public objective calls inside remaining joint caps.

    No base rerender is needed: its actual, independently retained witness
    belongs to the caller. Only the best new literal may expose its complete
    mask set to ordinary refinement; all other proposals remain literal-only.
    """
    started=time.monotonic();propose=proposals.propose if _propose is None else _propose
    retained=copy.deepcopy(retained_masks or {})
    unit_cap=min(4,max(0,int(budget)-1));wall_cap=min(60.,max(0.,float(wall_seconds)*.1))
    binding={'version':VERSION,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'proposer_sha256':hashlib.sha256(Path(proposals.__file__).read_bytes()).hexdigest(),
        'executor_identity_sha256':digest(evaluator.identity),'source_sha256':evaluator.original_source_sha256,
        'target_sha256':pixel_sha256(evaluator.target),'recipe_sha256':digest(recipe),'base_calls':base_calls,
        'geometry_binding':geometry_binding,'retained_masks':retained,'local_model_path':None if model_dir is None else str(Path(model_dir).resolve()),
        'native_xmp':None if native_xmp_path is None else {'path':str(Path(native_xmp_path).resolve()),'object':proposals._file(native_xmp_path) if Path(native_xmp_path).is_file() else None},
        'local_model_resources':{} if model_dir is None else {name:proposals._file(Path(model_dir)/name) for name in ['local_manifest.json','local_geometry.json','local_ops.npz'] if (Path(model_dir)/name).is_file()},
        'joint_budget':budget,'joint_wall_seconds':wall_seconds,'stage_unit_cap':unit_cap,'stage_wall_cap':wall_cap,
        'fixture_proposer':_propose is not None}
    root=Path(destination);root.mkdir(parents=True,exist_ok=True)
    bound=root/'binding.json';saved=root/'summary.json';progress=root/'progress.json'
    if bound.exists():
        if json.loads(bound.read_text())!=binding:raise ValueError('uncertain-native source/target/runtime/protocol binding changed')
        if saved.exists():return json.loads(saved.read_text())
        if not progress.exists():raise ValueError('incomplete uncertain-native stage has no accounting checkpoint')
    else:atomic_json(bound,binding)
    state=json.loads(progress.read_text()) if progress.exists() else {}
    units=int(state.get('units',0));rows=state.get('rows',[]);programs=state.get('programs',{})
    receipt=state.get('proposal_receipt');prep_done=state.get('prep_done',False);prior_elapsed=float(state.get('elapsed',0.))
    prep_seconds=float(state.get('preparation_seconds',0.));interrupted=state.get('in_flight');start=started
    if interrupted:
        # Persisted pre-invocation accounting cannot tell whether pixels were
        # produced. Keep that unit, credit no metric and consume the remaining
        # reservation. Never replay an interrupted preparation or public call.
        prior_elapsed=max(prior_elapsed,wall_cap)
        if interrupted['name']=='preparation':prep_done=True;receipt={'status':'pending_interrupted_source_preparation'}
        else:rows.append({**interrupted,'status':'interrupted_public_trial','public_invocation_status':'unknown_interrupted; charged without metric'})
    def elapsed():return prior_elapsed+time.monotonic()-start
    def checkpoint(in_flight=None):
        atomic_json(progress,{'units':units,'rows':rows,'programs':programs,'proposal_receipt':receipt,'prep_done':prep_done,
            'elapsed':elapsed(),'preparation_seconds':prep_seconds,'in_flight':in_flight})
    if not prep_done and unit_cap and elapsed()<wall_cap:
        checkpoint({'name':'preparation'});before=time.monotonic()
        try:
            generated=propose(evaluator.context,recipe,base_calls,geometry_binding=geometry_binding,model_dir=model_dir,
                deadline=time.monotonic()+max(0.,wall_cap-elapsed()),
                native_xmp=None if native_xmp_path is None else Path(native_xmp_path).read_bytes())
            programs=generated['programs'];receipt=generated['receipt']
            if len(programs)>4:raise ValueError('proposer exceeds four literal hypothesis cap')
            if receipt.get('known_public_renderer_invocations')!=0:raise ValueError('source-only proposer must make zero public renders')
        except Exception as error:
            programs={};receipt={'status':'pending_source_proposer_refused','error_type':type(error).__name__,'reason':str(error)[:1600]}
        prep_seconds=time.monotonic()-before;prep_done=True;checkpoint()
    elif not prep_done:
        receipt={'status':'unattempted_no_stage_reservation'};prep_done=True;checkpoint()
    for name,calls in programs.items():
        if any(row['name']==name for row in rows):continue
        row={'name':name,'model_calls':copy.deepcopy(calls),'program_sha256':digest(calls),'public_evaluator_invoked':False}
        if units>=unit_cap or elapsed()>=wall_cap:
            row['status']='unattempted_budget_or_wall';rows.append(row);checkpoint();continue
        units+=1;checkpoint(row);before=time.monotonic()
        try:
            row['public_evaluator_invoked']=True;row['metrics']=evaluator(calls);row['status']='ok'
        except Exception as error:row.update(status='refused',error_type=type(error).__name__,reason=str(error)[:1600])
        row['seconds']=time.monotonic()-before
        with (root/'trace.jsonl').open('ab') as stream:stream.write(canonical(row)+b'\n')
        rows.append(row);checkpoint()
    good=[row for row in rows if row['status']=='ok'];best=min(good,key=lambda row:row['metrics']['de00_mean']) if good else None
    selected={};refinement={'status':'pending_no_successful_literal'}
    if best is not None:
        try:
            specs,body=definitions(best['model_calls']);union={**retained}
            for name,spec in specs.items():
                if name in union and digest(union[name])!=digest(spec):raise ValueError('mask name conflicts with independent retained geometry')
                union[name]=spec
            normalized=evaluator.renderer.normalize([{'op':'mask','params':{'name':name,'spec':spec}} for name,spec in union.items()]+body)
            points=sum(point_count(spec) for spec in union.values())+4
            if len(union)>MAX_MASKS or points>MAX_POINTS:raise ValueError('complete best-literal refinement union exceeds geometry caps')
            selected=specs;refinement={'status':'complete_best_literal_geometry_available','mask_count':len(specs),'union_points':points}
        except Exception as error:refinement={'status':'literal_only_refinement_union_pending','reason':str(error)[:1600]}
    duration=elapsed();result={'version':VERSION,'binding_sha256':digest(binding),'literal_base':copy.deepcopy(base_calls),
        'programs':programs,'proposal_receipt':receipt,'rows':rows,'best':best,'selected_mask_specs':selected,
        'refinement':refinement,'phase_cost_units':units,'phase_unit_cap':unit_cap,'phase_wall_seconds':duration,
        'phase_wall_cap':wall_cap,'preparation_seconds':prep_seconds,'nonpreemptive_wall_overrun_seconds':max(0.,duration-wall_cap),
        'known_proposer_public_invocations':0,'remaining_joint_budget':max(0,int(budget)-units),
        'remaining_joint_wall_seconds':max(0.,float(wall_seconds)-duration),
        'all_emitted_literals_attempted':bool(programs) and all(row['status'] in {'ok','refused'} for row in rows) and len(rows)==len(programs),
        'interrupted_resume_conservative_charge':interrupted is not None,
        'scope':'uncertain identity-frame finite initialization only; independent literal/global/generic best retained; no native alignment, protection, labels, admission or incapacity claim'}
    atomic_json(saved,result);return result
