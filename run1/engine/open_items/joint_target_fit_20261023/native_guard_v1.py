"""Optional terminal native selection; never changes renderer or fit objective.

All variants remain literal public programs. The2x export only ranks candidates;
actual native pixels select the final program and public State verifies it.
"""
import copy,json,time,hashlib,os
from pathlib import Path
import numpy as np
from action_units_v2 import digest,canonical
from algorithmic_tools_20261022.resolution_v2.context import resize,pixel_sha256
from .solver import Objective,atomic_json

VERSION='terminal-native-selection/20261023-v1.2'
AMPLITUDES={'blur':'radius','nr_luminance':'LuminanceSmoothing','nr_colour':'ColorNoiseReduction','sharpen':'Sharpness','grain':'GrainAmount'}
RULES=('canonical_winner','all_blur_zero','global_blur_zero','targeted_blur_zero','all_detail_zero','fixed_pixel_detail_zero')
DEFAULTS={'budget':24,'wall_seconds':480.,'verification_reserve_seconds':120.,'max_candidates':6,'max_native_candidates':3}


class NativeGuardPending(RuntimeError):pass


def candidates(renderer,calls):
    """Normalize and exactly dedupe six declared amplitude-neutralization rules."""
    rows=[];keys={}
    for name in RULES:
        program=copy.deepcopy(calls)
        for call in program:
            op=call['op'];key=AMPLITUDES.get(op);target=call['params'].get('target')
            if key is None or float(call['params'].get(key,0))==0:continue
            neutral=(name=='all_detail_zero' or name=='fixed_pixel_detail_zero' and op!='blur'
                or name=='all_blur_zero' and op=='blur' or name=='global_blur_zero' and op=='blur' and target is None
                or name=='targeted_blur_zero' and op=='blur' and target is not None)
            if neutral:call['params'][key]=0
        normalized=renderer.normalize(program);key=digest(normalized)
        if key in keys:keys[key]['aliases'].append(name)
        else:
            row={'name':name,'aliases':[name],'program_sha256':key,'model_calls':normalized};rows.append(row);keys[key]=row
    return rows


def _png(path,rgb):
    from PIL import Image
    Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype('uint8')).save(path)


def _metric_ledger(rows):
    return {row['program_sha256']:{key:row[key] for key in ['canonical','canonical_sha256','screen','screen_sha256','native','native_output_sha256'] if key in row} for row in (rows.values() if isinstance(rows,dict) else rows)}


def _recover_verified(root,row,rows,primary):
    """Recover a completed verification checkpoint without invoking renderer.

    The summary is a derived artifact. Losing it after the protected float
    checkpoint must never grant another native verification invocation.
    """
    cache=root/'verified_float32.npz';proofpath=root/'verified_float32_proof.json'
    if not cache.exists() or not proofpath.exists():raise NativeGuardPending('verified lossless recovery artifact absent; do not silently repeat native exports')
    proof=json.loads(proofpath.read_text())
    if (proof['metric_ledger_sha256']!=digest(_metric_ledger(rows)) or proof['selected_canonical_metrics']!=row['canonical'] or
        proof['selected_native_metrics']!=row['native'] or proof['primary_canonical_metrics']!=primary['canonical'] or
        proof['primary_native_metrics']!=primary.get('native')):raise ValueError('protected outcome metric ledger changed')
    if hashlib.sha256(cache.read_bytes()).hexdigest()!=proof['file_sha256']:raise ValueError('lossless recovery bytes or receipt changed')
    with np.load(cache) as arrays:canonical_rgb=arrays['canonical'].copy();native_rgb=arrays['native'].copy()
    for name in ['canonical','native']:
        receipt=root/('final_selected_'+name+'_receipt.json')
        proofkey='canonical_receipt_file_sha256' if name=='canonical' else 'native_export_receipt_file_sha256'
        if not receipt.exists() or hashlib.sha256(receipt.read_bytes()).hexdigest()!=proof[proofkey]:raise ValueError('lossless recovery bytes or receipt changed')
        if json.loads(receipt.read_text())['program_sha256']!=row['program_sha256']:raise ValueError('lossless recovery program changed')
    if (proof['program_sha256']!=row['program_sha256'] or digest(row['model_calls'])!=row['program_sha256'] or
        pixel_sha256(canonical_rgb)!=row['canonical_sha256'] or pixel_sha256(native_rgb)!=row['native_output_sha256'] or
        proof['canonical_sha256']!=row['canonical_sha256'] or proof['native_sha256']!=row['native_output_sha256'] or
        not np.isfinite(canonical_rgb).all() or not np.isfinite(native_rgb).all()):raise ValueError('lossless recovery bytes or receipt changed')
    return canonical_rgb,native_rgb


def run(evaluator,canonical_calls,destination,protocol=None):
    entry_start=time.monotonic()
    cfg={**DEFAULTS,**(protocol or {})}
    if set(cfg)!=set(DEFAULTS) or type(cfg['budget']) is not int or not 1<=cfg['budget']<=24 or not 0<cfg['wall_seconds']<=480:
        raise ValueError('native guard requires exact declared protocol and bounded24/480 caps')
    if cfg['max_candidates']!=6 or cfg['max_native_candidates']!=3 or not 0<=cfg['verification_reserve_seconds']<cfg['wall_seconds']:
        raise ValueError('native candidate/screen/verification reservation changed')
    planned=candidates(evaluator.renderer,canonical_calls);root=Path(destination);root.mkdir(parents=True,exist_ok=True)
    binding={'version':VERSION,'config':cfg,'candidates':planned,'executor_identity_sha256':digest(evaluator.identity),
        'source_sha256':evaluator.original_source_sha256,'canonical_target_sha256':pixel_sha256(evaluator.target),
        'native_target_sha256':pixel_sha256(evaluator.native_target),
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'primary_objective':'unchanged canonical512 human-final meanDE00','screen_grid':'exact2x actual canonical dimensions; public output_shape validation',
        'native_target':'must equal actual native output shape; no forced aspect/implicit native target resize',
        'budget_scope':'explicit extra terminalphase; fit budgets unchanged; all attempts/time included in fullstudy total'}
    bound=root/'binding.json';summarypath=root/'summary.json';cache=root/'verified_float32.npz';progress=root/'progress.json'
    if bound.exists():
        if json.loads(bound.read_text())!=binding:raise ValueError('native guard source/target/runtime/protocol binding changed')
        if summarypath.exists():
            report=json.loads(summarypath.read_text())
            if not report.get('verified_selected'):return {'report':report,'primary_replay':_primary(root,evaluator),'selected_replay':None}
            recovered_canonical,recovered_native=_recover_verified(root,report['selected'],report['rows'],report['canonical_primary']);primary=_primary(root,evaluator)
            selected=_selected(root,evaluator,report,recovered_canonical,recovered_native)
            primary['cached_guard_resume']=True
            return {'report':report,'primary_replay':primary,'selected_replay':selected}
    else:atomic_json(bound,binding)
    saved=json.loads(progress.read_text()) if progress.exists() else {}
    start=entry_start;prior=float(saved.get('elapsed_seconds',0));units=int(saved.get('invocation_units',0));rows=saved.get('rows',{})
    counts=saved.get('counts',{'canonical_evaluations':0,'canonical_state_steps':0,'aligned_screens':0,'native_candidate_exports':0,'native_state_exports':0})
    events=saved.get('events',[]);in_flight=saved.get('in_flight');interrupted=in_flight is not None
    if interrupted:prior=max(prior,cfg['wall_seconds']);events.append({'status':'interrupted_unknown_result','invocation':in_flight,'metric_credited':False})
    shape=tuple(2*v for v in evaluator.original_canonical_rgb.shape[:2]);screen_objective=Objective(resize(evaluator.native_target,shape));native_objective=Objective(evaluator.native_target)
    for entry in planned:rows.setdefault(entry['program_sha256'],{**entry,'status':'planned'})
    def elapsed():return prior+time.monotonic()-start
    def checkpoint(pending=None):
        atomic_json(progress,{'elapsed_seconds':elapsed(),'invocation_units':units,'rows':rows,'counts':counts,'events':events,'in_flight':pending})
    def invoke(label,key,kind,fn,verify=False):
        nonlocal units
        limit=cfg['budget'] if verify else max(0,cfg['budget']-2)
        wall=cfg['wall_seconds'] if verify else cfg['wall_seconds']-cfg['verification_reserve_seconds']
        if units>=limit or elapsed()>=wall:return None,{'status':'unattempted_budget_or_wall','public_invoked':False}
        kind_cap={'canonical_evaluations':6,'aligned_screens':6,'native_candidate_exports':3,'native_state_exports':1}.get(kind)
        if (kind_cap is not None and counts[kind]>=kind_cap) or (kind in {'native_candidate_exports','native_state_exports'} and counts['native_candidate_exports']+counts['native_state_exports']>=4):
            return None,{'status':'unattempted_fixed_invocation_cap','public_invoked':False,'kind':kind}
        units+=1;counts[kind]+=1;event={'label':label,'program_sha256':key,'kind':kind,'unit':units};checkpoint(event);t=time.monotonic()
        try:
            if kind=='native_candidate_exports':evaluator.native_export_invocations+=1
            if kind in {'canonical_state_steps','native_state_exports'}:evaluator.public_state_step_invocations+=1
            if kind=='native_state_exports':evaluator.native_state_export_invocations=getattr(evaluator,'native_state_export_invocations',0)+1
            value=fn();event.update(status='ok',public_invoked=True)
        except Exception as error:value=None;event.update(status='refused',public_invoked=True,error_type=type(error).__name__,reason=str(error)[:1600])
        event['seconds']=time.monotonic()-t
        if kind=='aligned_screens' and hasattr(evaluator,'note_external_context_event'):
            evaluator.note_external_context_event('native_guard_aligned_export',1,event['seconds'])
        events.append(event);checkpoint(event)
        return value,event
    # Preserve an independently verified canonical primary, including literal
    # calls/receipt/float pixels, before terminal ranking can choose another.
    primary=planned[0];key=primary['program_sha256'];row=rows[key]
    if 'canonical' not in row and 'canonical_failure' not in row:
        metric,event=invoke('canonical_primary',key,'canonical_evaluations',lambda:evaluator(primary['model_calls']))
        if event['status']=='ok':
            _,rgb,receipt=evaluator.last;row.update(canonical=metric,canonical_sha256=pixel_sha256(rgb),canonical_receipt=receipt)
            np.save(root/'canonical_primary.npy',rgb);atomic_json(root/'canonical_primary_calls.json',primary['model_calls']);atomic_json(root/'canonical_primary_receipt.json',receipt)
        else:row['canonical_failure']=event
        checkpoint()
    primary_state=evaluator.context.state()
    if 'primary_state_0' in row and 'primary_state_1' not in row and row['primary_state_0']['status']=='ok':
        # Rebuilding an absolute State after a paused process is an actual
        # charged invocation, not a free cached-pixel recovery.
        value,event=invoke('restore_primary_state',key,'canonical_state_steps',lambda:primary_state.step(primary['model_calls']))
        if event['status']=='ok' and (pixel_sha256(value[0])!=row['canonical_sha256'] or value[1]['program_sha256']!=key):event.update(status='refused',reason='restored primaryState differs')
        row['primary_state_restore']=event;checkpoint()
    for repeat in range(2):
        tag='primary_state_'+str(repeat)
        if tag in row:continue
        if 'canonical' not in row:break
        value,event=invoke(tag,key,'canonical_state_steps',lambda:primary_state.step(primary['model_calls']))
        if event['status']=='ok':
            rgb,receipt=value
            if pixel_sha256(rgb)!=row['canonical_sha256'] or receipt['program_sha256']!=key:event.update(status='refused',reason='canonical primary publicState differs')
        row[tag]=event;checkpoint()
    for entry in planned:
        key=entry['program_sha256'];row=rows[key];folder=root/key;folder.mkdir(exist_ok=True);atomic_json(folder/'calls.json',entry['model_calls'])
        if 'canonical' not in row and 'canonical_failure' not in row:
            metric,event=invoke('candidate_canonical',key,'canonical_evaluations',lambda:evaluator(entry['model_calls']))
            if event['status']=='ok':
                _,rgb,receipt=evaluator.last;row.update(canonical=metric,canonical_sha256=pixel_sha256(rgb),canonical_receipt=receipt);_png(folder/'canonical.png',rgb)
            else:row['canonical_failure']=event
            checkpoint()
        if 'screen' in row or 'screen_failure' in row:continue
        value,event=invoke('aligned2x',key,'aligned_screens',lambda:evaluator.context.render(entry['model_calls'],export=True,output_shape=shape))
        if event['status']=='ok':
            rgb,receipt=value
            try:
                metric=screen_objective(rgb);row.update(screen=metric,screen_sha256=pixel_sha256(rgb));_png(folder/'aligned2x.png',rgb);atomic_json(folder/'aligned2x_receipt.json',receipt)
            except Exception as error:row['screen_failure']={'status':'metric_refused','error_type':type(error).__name__,'reason':str(error)}
        else:row['screen_failure']=event
        checkpoint()
    screens=[rows[e['program_sha256']] for e in planned if 'screen' in rows[e['program_sha256']]]
    screen_winner=min(screens,key=lambda r:(r['screen']['de00_mean'],r['program_sha256'])) if screens else None
    safeguard=next(entry for entry in planned if 'all_blur_zero' in entry['aliases'])
    requested=[]
    for entry in [primary,screen_winner,safeguard]:
        if entry is not None and entry['program_sha256'] not in requested:requested.append(entry['program_sha256'])
    if len(requested)>3:raise AssertionError('native selection exceeded declared3 candidates')
    for key in requested:
        row=rows[key];folder=root/key
        if 'native' in row or 'native_failure' in row:continue
        value,event=invoke('native_candidate',key,'native_candidate_exports',lambda:evaluator.context.render(row['model_calls'],export=True))
        if event['status']=='ok':
            rgb,receipt=value
            try:
                metric=native_objective(rgb);row.update(native=metric,native_output_sha256=pixel_sha256(rgb));_png(folder/'native.png',rgb);atomic_json(folder/'native_receipt.json',receipt)
            except Exception as error:row['native_failure']={'status':'native_metric_refused','error_type':type(error).__name__,'reason':str(error)}
        else:row['native_failure']=event
        checkpoint()
    good=[rows[key] for key in requested if 'native' in rows[key] and 'canonical' in rows[key]]
    chosen=min(good,key=lambda r:(r['native']['de00_mean'],r['canonical']['de00_mean'],r['program_sha256'])) if good else None
    selected_canonical=None;selected_native=None;verified=False;verification_recovered=False
    prior_verification=chosen is not None and ('canonical_verification' in chosen or 'native_verification' in chosen)
    if prior_verification:
        if (chosen.get('canonical_verification',{}).get('status')=='ok' and chosen.get('native_verification',{}).get('status')=='ok'):
            selected_canonical,selected_native=_recover_verified(root,chosen,rows,rows[primary['program_sha256']]);verified=True;verification_recovered=True
        else:events.append({'status':'verification_checkpoint_pending','reason':'partial verification is not silently repeated; fixed native cap preserved','public_invoked':False})
    if chosen is not None and not prior_verification:
        key=chosen['program_sha256'];state=evaluator.context.state()
        value,ce=invoke('selected_canonical_state',key,'canonical_state_steps',lambda:state.step(chosen['model_calls']),verify=True)
        if ce['status']=='ok':
            selected_canonical,cr=value
            if pixel_sha256(selected_canonical)!=chosen['canonical_sha256'] or cr['program_sha256']!=key:ce.update(status='refused',reason='selected canonicalState differs')
            else:atomic_json(root/'final_selected_canonical_receipt.json',cr)
        chosen['canonical_verification']=ce;checkpoint()
        if ce['status']=='ok':
            state=evaluator.context.state()
            value,ne=invoke('selected_native_state',key,'native_state_exports',lambda:state.step(chosen['model_calls'],export=True),verify=True)
            if ne['status']=='ok':
                selected_native,nr=value
                if pixel_sha256(selected_native)!=chosen['native_output_sha256'] or nr['program_sha256']!=key:ne.update(status='refused',reason='native publicState repeat differs from actual nativecandidate')
                else:
                    atomic_json(root/'final_selected_native_receipt.json',nr);atomic_json(root/'final_selected_calls.json',chosen['model_calls']);_png(root/'final_selected_native.png',selected_native)
                    # Lossless arrays are protected recovery/reproducibility
                    # artifacts. No automatic deletion before verified backup.
                    temporary=cache.with_suffix('.npz.tmp')
                    with temporary.open('wb') as handle:np.savez_compressed(handle,canonical=selected_canonical,native=selected_native)
                    os.replace(temporary,cache)
                    atomic_json(root/'verified_float32_proof.json',{'file_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),'canonical_sha256':pixel_sha256(selected_canonical),'native_sha256':pixel_sha256(selected_native),'finite':bool(np.isfinite(selected_canonical).all() and np.isfinite(selected_native).all()),'program_sha256':key,
                        'canonical_receipt_file_sha256':hashlib.sha256((root/'final_selected_canonical_receipt.json').read_bytes()).hexdigest(),
                        'native_export_receipt_file_sha256':hashlib.sha256((root/'final_selected_native_receipt.json').read_bytes()).hexdigest(),
                        'metric_ledger_sha256':digest(_metric_ledger(rows)),'selected_canonical_metrics':chosen['canonical'],'selected_native_metrics':chosen['native'],
                        'primary_canonical_metrics':rows[primary['program_sha256']]['canonical'],'primary_native_metrics':rows[primary['program_sha256']].get('native'),
                        'arrays':{'canonical':{'shape':list(selected_canonical.shape),'dtype':str(selected_canonical.dtype)},'native':{'shape':list(selected_native.shape),'dtype':str(selected_native.dtype)}},
                        'retention':'keep until verified lossless backup; PNG is not equivalent recovery'})
                    verified=True
            chosen['native_verification']=ne;checkpoint()
    primary_row=rows[primary['program_sha256']]
    primary_valid=all(row.get('status')=='ok' for row in [primary_row.get('primary_state_0',{}),primary_row.get('primary_state_1',{}),primary_row.get('primary_state_restore',{'status':'ok'})])
    for row in rows.values():
        row['status']='native_checked' if 'native' in row else 'screened' if 'screen' in row else 'canonical_only' if 'canonical' in row else 'pending_or_refused'
    complete=verified and primary_valid and all('native' in rows[k] for k in requested) and elapsed()<=cfg['wall_seconds'] and not interrupted
    report={'version':VERSION,'status':'verified_native_selection' if complete else 'terminal_pending','binding_sha256':digest(binding),'protocol':cfg,
        'canonical_primary':rows[primary['program_sha256']],'screen_winner_sha256':None if screen_winner is None else screen_winner['program_sha256'],
        'all_blur_zero_safeguard_sha256':safeguard['program_sha256'],'native_requested_sha256':requested,'selected':chosen,'verified_selected':verified,
        'rows':list(rows.values()),'invocation_units':units,'counts':counts,'actual_public_invocations':sum(counts.values()),'events':events,
        'elapsed_seconds':elapsed(),'nonpreemptive_wall_overrun_seconds':max(0.,elapsed()-cfg['wall_seconds']),
        'aligned_grid':list(shape),'grid_fallback':'native canonical+allblurzero if no2xscreen succeeds; no aspect relaxation' if screen_winner is None else 'actualvalidated2x ranking only',
        'primary_objective_unchanged':True,'canonical_pareto':[r['program_sha256'] for r in rows.values() if 'canonical' in r and 'screen' in r and not any(q['canonical']['de00_mean']<=r['canonical']['de00_mean'] and q['screen']['de00_mean']<=r['screen']['de00_mean'] and (q['canonical']['de00_mean']<r['canonical']['de00_mean'] or q['screen']['de00_mean']<r['screen']['de00_mean']) for q in rows.values() if 'canonical' in q and 'screen' in q)],
        'verification_recovered_without_invocation':verification_recovered,
        'lossless_recovery':'verified_float32.npz retained until verified backup; canonical_primary.npy retains original primary',
        'scope':'explicit extra terminalphase; no surrogate-admission threshold, no renderer/action mutation, failed search not impossibility'}
    atomic_json(summarypath,report);primary_replay=_primary(root,evaluator)
    selected_replay=_selected(root,evaluator,report,selected_canonical,selected_native) if verified else None
    return {'report':report,'primary_replay':primary_replay,'selected_replay':selected_replay}


def _primary(root,evaluator):
    if not (root/'canonical_primary.npy').exists():return None
    receipt=json.loads((root/'canonical_primary_receipt.json').read_text());calls=json.loads((root/'canonical_primary_calls.json').read_text());output=np.load(root/'canonical_primary.npy')
    summary=json.loads((root/'summary.json').read_text());row=summary['canonical_primary']
    if pixel_sha256(output)!=row['canonical_sha256'] or receipt!=row['canonical_receipt'] or digest(calls)!=row['program_sha256'] or receipt['program_sha256']!=row['program_sha256']:raise ValueError('canonical primary recovery bytes or receipt changed')
    if evaluator.objective(output)!=row['canonical']:raise ValueError('canonical primary recovered metric changed')
    valid=all(row.get('primary_state_'+str(i),{}).get('status')=='ok' for i in range(2)) and row.get('primary_state_restore',{'status':'ok'})['status']=='ok'
    return {'metrics':row['canonical'],'output':output,'receipt':receipt,'prepared':evaluator.context,'replay_status':'exact repeated public canonical PolicyState replay' if valid else 'pending primaryState replay','program_sha256':row['program_sha256'],'model_calls':calls}


def _selected(root,evaluator,report,canonical_rgb,native_rgb):
    row=report['selected'];cr=json.loads((root/'final_selected_canonical_receipt.json').read_text());nr=json.loads((root/'final_selected_native_receipt.json').read_text())
    if cr['program_sha256']!=row['program_sha256'] or nr['program_sha256']!=row['program_sha256'] or digest(row['model_calls'])!=row['program_sha256']:raise ValueError('selected literal/canonical/native receipts differ')
    return {'metrics':row['canonical'],'output':canonical_rgb,'receipt':cr,'prepared':evaluator.context,'replay_status':'exact actual public canonical and native PolicyState replay',
        'program_sha256':row['program_sha256'],'model_calls':row['model_calls'],'native_output':native_rgb,'native_receipt':nr,'export_diagnostics':{'human_final_native_metrics':row['native'],'native_output_sha256':row['native_output_sha256'],'scope':'same selected public program; actualnativecandidate and nativePolicyState byteexact'}}
