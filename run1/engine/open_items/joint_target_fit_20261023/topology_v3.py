"""Bounded source-only literal topology screening before a frozen joint space.

Target loss ranks executable finite programs, never constructs raster masks.
The complete stage is charged against the caller's joint budget and wall time.
"""
import copy,json,time,hashlib
from pathlib import Path
from action_units_v2 import digest
from policy_masks_v3 import definitions,point_count,MAX_MASKS,MAX_POINTS
from .solver import atomic_json

VERSION='joint-source-topology-selection/20261023-v3'
KINDS=('linear','radial','polygon','brush','luminance','color','combine')


def select(evaluator,base_calls,destination,*,retained_masks=None,native_seed_receipt=None,
           budget=3600,wall_seconds=1200,max_refined_kinds=2,_propose=None):
    """Execute base+14 alternatives, then expose at most two kinds to refinement.

    `_propose` is an internal dependency seam for deterministic tests. The
    production entry point always uses the frozen source-only public proposer.
    Every actual replay, refused candidate and base evaluation costs one unit.
    """
    from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
    if _propose is None:
        from joint_target_mask_proposals_v1 import propose,identity as proposal_identity
        proposer_identity=proposal_identity()
    else:
        propose=_propose;proposer_identity={'test_fixture':True}
    if not 0<=max_refined_kinds<=2:raise ValueError('at most two topology kinds may be refined')
    retained=copy.deepcopy(retained_masks or {})
    binding={'version':VERSION,'executor_identity_sha256':digest(evaluator.identity),
        'source_sha256':evaluator.original_source_sha256,'target_sha256':pixel_sha256(evaluator.target),
        'base_calls':base_calls,'retained_masks':retained,'proposer_identity':proposer_identity,
        'native_seed_receipt':native_seed_receipt,'budget':budget,'wall_seconds':wall_seconds,
        'max_refined_kinds':max_refined_kinds,
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    root=Path(destination);root.mkdir(parents=True,exist_ok=True);bound=root/'binding.json';saved=root/'summary.json';progress=root/'progress.json'
    if bound.exists():
        if json.loads(bound.read_text())!=binding:raise ValueError('topology source/target/runtime/protocol binding changed')
        if saved.exists():return json.loads(saved.read_text())
        if not progress.exists():raise ValueError('incomplete topology binding has no accounting checkpoint')
    else:atomic_json(bound,binding)
    state=json.loads(progress.read_text()) if progress.exists() else {}
    start=time.monotonic();units=state.get('units',0);rows=state.get('rows',[]);programs=state.get('programs',{})
    proposal_receipt=state.get('proposal_receipt');refusals=state.get('refusals',[]);prior_elapsed=state.get('elapsed',0.)
    proposer_seconds=state.get('proposer_seconds',0.);proposer_charged=state.get('proposer_charged',0);proposer_done=state.get('proposer_done',False)
    # Reserve at most16 units: one actual proposer context replay, one literal
    # base objective, and14 alternatives. Tight budgets retain unattempted fates.
    unit_cap=min(16,max(0,int(budget)-1));wall_cap=min(120.,max(0.,float(wall_seconds)*.15))
    interrupted=state.get('in_flight')
    if interrupted is not None:
        # A killed invocation cannot be credited with a metric or silently
        # rerun. Conservatively consume the whole remaining topology wall
        # reservation; continue the joint search from completed finite rows.
        prior_elapsed=max(prior_elapsed,wall_cap)
        if interrupted['name']!='proposer':rows.append({**interrupted,'status':'interrupted_public_trial',
            'public_evaluator_invoked':False,'public_invocation_status':'unknown_interrupted; charged, no metric credited'})
        else:proposer_done=True;refusals.append({'status':'interrupted_source_proposer'})
    def elapsed():return prior_elapsed+time.monotonic()-start
    def checkpoint(in_flight=None):
        atomic_json(progress,{'units':units,'rows':rows,'programs':programs,'proposal_receipt':proposal_receipt,
            'refusals':refusals,'elapsed':elapsed(),'proposer_seconds':proposer_seconds,'proposer_charged':proposer_charged,
            'proposer_done':proposer_done,'in_flight':in_flight,'interrupted_resume_conservative_wall_charge':interrupted is not None})
    def exhausted():return units>=unit_cap or elapsed()>=wall_cap
    def evaluate(name,calls,kind=None):
        nonlocal units
        previous=next((row for row in rows if row['name']==name),None)
        if previous is not None:return previous
        if exhausted():
            row={'name':name,'kind':kind,'status':'unattempted_budget_or_wall','model_calls':calls};rows.append(row);checkpoint();return row
        t=time.monotonic();units+=1
        row={'name':name,'kind':kind,'model_calls':copy.deepcopy(calls),'program_sha256':digest(calls),'public_evaluator_invoked':False}
        checkpoint(in_flight=row)
        try:
            row['public_evaluator_invoked']=True;row['metrics']=evaluator(calls);row['status']='ok'
        except Exception as error:row.update(status='refused',error_type=type(error).__name__,error=str(error)[:1600])
        row['seconds']=time.monotonic()-t
        with (root/'trace.jsonl').open('ab') as stream:
            from action_units_v2 import canonical
            stream.write(canonical(row)+b'\n')
        rows.append(row);checkpoint()
        return row
    # Literal base always receives a genuine public objective evaluation before
    # any target-ranked topology selection or goal-based stopping.
    evaluate('literal_base',base_calls)
    if not proposer_done and not exhausted():
        units+=1;proposer_charged+=1;t=time.monotonic();checkpoint(in_flight={'name':'proposer'})
        try:
            generated=propose(evaluator.context,base_calls,native_seed_receipt=native_seed_receipt)
            programs=generated['programs'];proposal_receipt=generated['receipt'];refusals=proposal_receipt.get('refusals',[])
        except Exception as error:
            refusals=[{'status':'proposer_refused','error_type':type(error).__name__,'reason':str(error)[:1600]}]
        proposer_seconds=time.monotonic()-t
        if hasattr(evaluator,'note_external_context_event'):
            evaluator.note_external_context_event('source_topology_proposer',1 if proposal_receipt is not None else 0,
                proposer_seconds,count_uncertain=proposal_receipt is None)
        proposer_done=True;checkpoint()
    elif not proposer_done:refusals=[{'status':'proposer_unattempted_budget_or_wall'}]
    metadata={r['name']:r for r in (proposal_receipt or {}).get('proposals',[])}
    refusal_by_name={row.get('name'):row for row in refusals}
    for kind in KINDS:
        for profile in ['positive','negative']:
            name='source-topology/'+kind+'/'+profile
            if any(row['name']==name for row in rows):continue
            if name in programs:
                row=evaluate(name,programs[name],kind)
            else:
                attempted=not exhausted()
                if attempted:units+=1
                refusal=refusal_by_name.get(name,refusals[0] if refusals else {})
                row={'name':name,'kind':kind,'status':'refused_proposal' if attempted else 'unattempted_budget_or_wall',
                    'public_evaluator_invoked':False,'cost_units':1 if attempted else 0,
                    'reason':refusal.get('reason',refusal.get('status','source proposer did not emit the expected candidate'))}
                rows.append(row);checkpoint()
    good=[row for row in rows if row['status']=='ok'];best=min(good,key=lambda row:row['metrics']['de00_mean']) if good else None
    selected={};selected_rows=[];selection_fates=[];kinds=set();renderer=evaluator.renderer
    base_masks,_=definitions(base_calls)
    for row in sorted((r for r in good if r.get('kind')),key=lambda r:(r['metrics']['de00_mean'],r['name'])):
        kind=row['kind']
        if kind in kinds:continue
        if len(kinds)>=max_refined_kinds:break
        specs,body=definitions(row['model_calls']);added={name:spec for name,spec in specs.items() if name not in base_masks}
        if len(added)!=1:
            selection_fates.append({'name':row['name'],'kind':kind,'status':'pending_expected_one_new_public_mask'});continue
        try:
            if any(name in retained and digest(retained[name])!=digest(spec) for name,spec in added.items()):raise ValueError('new proposal name collides with retained finite mask')
            union={**base_masks,**retained,**selected,**added};mask_calls=[{'op':'mask','params':{'name':name,'spec':spec}} for name,spec in union.items()]
            normalized=renderer.normalize(mask_calls+body)
            points=sum(point_count(spec) for spec in union.values())+(4 if any(c['op']=='warp' for c in normalized) else 0)
            if len(union)>MAX_MASKS or points>MAX_POINTS:raise ValueError('refinement union exceeds finite geometry cap')
        except Exception as error:
            selection_fates.append({'name':row['name'],'kind':kind,'status':'pending_refinement_union_capacity','reason':str(error)[:1600]});continue
        selected.update(added);kinds.add(kind);selected_rows.append({'name':row['name'],'kind':kind,'metrics':row['metrics'],'new_masks':added})
    total_elapsed=elapsed()
    result={'version':VERSION,'binding_sha256':digest(binding),'literal_base':copy.deepcopy(base_calls),'programs':programs,
        'proposal_receipt':proposal_receipt,'rows':rows,'best':best,'selected_mask_specs':selected,'selected_topologies':selected_rows,
        'selection_fates':selection_fates,'kind_fates':{kind:('selected_for_geometry_and_controls' if kind in kinds else
            'literal_only_not_refined' if any(row['status']=='ok' and row.get('kind')==kind for row in rows) else
            'pending_or_refused_no_successful_literal') for kind in KINDS},
        'phase_cost_units':units,'phase_unit_cap':unit_cap,'phase_wall_seconds':total_elapsed,'phase_wall_cap':wall_cap,
        'proposer_public_context_replays_charged':proposer_charged,'proposer_seconds':proposer_seconds,
        'remaining_joint_budget':max(0,int(budget)-units),'remaining_joint_wall_seconds':max(0.,float(wall_seconds)-total_elapsed),
        'all14_and_base_evaluated':len([r for r in rows if r.get('public_evaluator_invoked') and r['status'] in {'ok','refused'}])==15,
        'interrupted_resume_conservative_wall_charge':interrupted is not None,
        'scope':'source-only literal proposals; target loss ranks actual finite public programs; <=2 distinct kinds refined, remaining kinds explicitly literal-only; best literal and base retained regardless encoding; no equal-start allocation'}
    atomic_json(saved,result);return result
