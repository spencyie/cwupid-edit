"""Optional bounded joint refinement of actual policy parameters, never pixels.

Independent engineering prototype; not enabled in a running/frozen study. A
finite-difference, regularized least-squares proposal can compensate correlated
controls that greedy coordinates miss. Every proposal is accepted only after
the public executor improves the true mean human-final CIEDE2000 objective.

Primary numerical reference: SciPy least_squares documentation (TRF/regularized
Jacobian treatment), https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html
This small implementation uses its own bounded damped normal-equation proposal;
it does not claim to reproduce SciPy TRF or to find a global optimum.
"""
import copy,time
from pathlib import Path
import numpy as np
from skimage.color import rgb2lab
from action_units_v2 import digest
from .solver import atomic_json

PROTOCOL={'version':'joint-policy-jacobian-refine/20261023-prototype1',
 'residual':'strided canonical Lab residual, robust pixel weights; proposal only',
 'acceptance':'strict decrease in actual full-canonical human-final mean CIEDE2000',
 'normalized_difference':.01,'normalized_step_cap':.08,'sample_stride':8,
 'damping':.01,'backtracking':[1.,.5,.25,.125],'iterations':4,
 'scope':'finite actual policy parameters; no pixel/weight/image correction'}


def refine(space,evaluator,start_calls,destination,budget=600,goal=1.2,protocol=None,wall_seconds=None):
    cfg={**PROTOCOL,**(protocol or {})};destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    if (destination/'trace.jsonl').exists():raise ValueError('refinement destination already has a trace; preserve it and choose a new experiment')
    vector=space.encode(start_calls)
    look=next((c['params']['name'] for c in start_calls if c['op']=='look' and 'target' not in c['params']),None)
    bw=any(c['op']=='bw' and 'target' not in c['params'] and c['params'].get('ConvertToGrayscale') in [True,'True'] for c in start_calls)
    target_lab=rgb2lab(np.asarray(evaluator.target,np.float64));stride=cfg['sample_stride'];trace=[];start=time.monotonic()
    # Integer categorical choices require separate enumeration, not a local
    # derivative. Integer point-curve ordinates have enough levels to differ.
    indices=[int(i) for i in space.active if not (space.dimensions[int(i)].integer and space.dimensions[int(i)].high-space.dimensions[int(i)].low<=64)]
    active=indices[:];damping=cfg['damping'];frozen=None
    def evaluate(v,phase):
        if len(trace)>=budget or (wall_seconds is not None and time.monotonic()-start>=wall_seconds):return None
        calls=None;before=time.monotonic()
        row={'trial':len(trace),'phase':phase,'vector':[float(x) for x in v],'program_sha256':None}
        try:
            calls=space.calls(np.clip(v,0,1),look,bw);row['program_sha256']=digest(calls)
            metrics=evaluator(calls);output=evaluator.last[1]
            residual=(rgb2lab(np.asarray(output,np.float64))-target_lab)[::stride,::stride]
            if not np.isfinite(residual).all():raise ValueError('nonfinite joint residual')
            row.update(status='ok',metrics=metrics)
        except Exception as error:row.update(status='refused',error=type(error).__name__+': '+str(error));residual=None
        row['seconds']=time.monotonic()-before;trace.append(row)
        with (destination/'trace.jsonl').open('ab') as stream:
            from action_units_v2 import canonical
            stream.write(canonical(row)+b'\n')
        return row,residual,calls
    baseline=evaluate(vector,'initial')
    if baseline is None or baseline[0]['status']!='ok':raise ValueError('joint refinement needs an executable finite seed')
    best=baseline;initial_metric=copy.deepcopy(best[0]['metrics'])
    for iteration in range(cfg['iterations']):
        if best[0]['metrics']['de00_mean']<=goal or len(trace)>=budget or (wall_seconds is not None and time.monotonic()-start>=wall_seconds):break
        residual=best[1];weights=1/np.sqrt(np.maximum(np.linalg.norm(residual,axis=-1),.5))
        r=(residual*weights[...,None]).reshape(-1);columns=[];used=[]
        for index in active:
            if len(trace)>=budget or (wall_seconds is not None and time.monotonic()-start>=wall_seconds):break
            candidate=vector.copy();step=cfg['normalized_difference']
            if candidate[index]+step>1:step=-step
            candidate[index]=np.clip(candidate[index]+step,0,1);actual=candidate[index]-vector[index]
            if actual==0:continue
            result=evaluate(candidate,f'jacobian/{iteration}/{space.dimensions[index].name}')
            if result is None or result[0]['status']!='ok':continue
            column=((result[1]-residual)*weights[...,None]).reshape(-1)/actual
            if float(np.linalg.norm(column))<1e-7:continue
            columns.append(column);used.append(index)
            # Derivative trials are actual feasible programs too. Retain any
            # better witness, even when the linear model later fails.
            if result[0]['metrics']['de00_mean']<best[0]['metrics']['de00_mean']:
                frozen=result if frozen is None or result[0]['metrics']['de00_mean']<frozen[0]['metrics']['de00_mean'] else frozen
        if not columns:break
        J=np.stack(columns,axis=1);gram=J.T@J;diagonal=np.maximum(np.diag(gram),1e-8)
        try:delta=np.linalg.solve(gram+np.diag(damping*diagonal),-(J.T@r))
        except np.linalg.LinAlgError:delta=np.linalg.lstsq(gram+np.diag(damping*diagonal),-(J.T@r),rcond=1e-8)[0]
        cap=cfg['normalized_step_cap'];delta=np.clip(delta,-cap,cap)
        improved=None
        for alpha in cfg['backtracking']:
            proposal=vector.copy();proposal[np.array(used,int)]+=alpha*delta;proposal=np.clip(proposal,0,1)
            result=evaluate(proposal,f'joint-step/{iteration}/{alpha}')
            if result is not None and result[0]['status']=='ok' and result[0]['metrics']['de00_mean']<best[0]['metrics']['de00_mean']:
                if improved is None or result[0]['metrics']['de00_mean']<improved[0]['metrics']['de00_mean']:improved=result
        if frozen is not None and frozen[0]['metrics']['de00_mean']<best[0]['metrics']['de00_mean'] and (improved is None or frozen[0]['metrics']['de00_mean']<improved[0]['metrics']['de00_mean']):improved=frozen
        if improved is None:damping*=10
        else:
            best=improved;vector=np.array(best[0]['vector']);damping=max(.001,damping/2);frozen=None
            atomic_json(destination/'best.json',{'trial':best[0],'model_calls':best[2]})
    replay=evaluator.replay(best[2]);atomic_json(destination/'witness_calls.json',replay.get('model_calls',best[2]))
    result={'protocol':cfg,'budget':budget,'wall_seconds':wall_seconds,'evaluations':len(trace),'elapsed_seconds':time.monotonic()-start,
        'initial':initial_metric,'best':replay['metrics'],'public_replay':replay['replay_status'],
        'program_sha256':digest(best[2]),'parameters_in_last_jacobian':len(used) if 'used' in locals() else 0,
        'claim':'a finite improved program; no optimality or capacity lower bound'}
    atomic_json(destination/'result.json',result)
    return result,replay
