"""Unactivated G=4 estimator candidate; core §§3.3,3.5,7,14.

This arithmetic boundary requires already-authenticated whole-trace scores and
qualified utilities. It does not authenticate traces, supply semantic rewards,
collect candidates, handle retries, step an optimizer or admit training.
"""
import math
import torch


class WholeBatchHeld(ValueError):
    pass


def root_loss(actor_whole_logp,reference_whole_logp,operational_utility,*,statuses,beta):
    """Exact detached raw three-sibling LOO, retaining all four root outcomes.

    Inputs have shape [source/request groups,4]. Stopped/invalid Uop is exactly
    zero. An infrastructure/missing-evidence status holds the complete batch.
    Core §7: d=logpi-logpiSFT; q=stopgrad(Uop-beta*d); A=q-mean(q_siblings).
    The returned mean negative A*logpi is the minimization loss. No clipping,
    ranks, standardization, SFT stage averaging or candidate-dependent masks.
    """
    values=(actor_whole_logp,reference_whole_logp,operational_utility)
    if (any(type(v) is not torch.Tensor or v.ndim!=2 or not v.is_floating_point() for v in values)
            or actor_whole_logp.shape[0]<1 or actor_whole_logp.shape[1]!=4
            or any(v.shape!=actor_whole_logp.shape or v.device!=actor_whole_logp.device for v in values)
            or any(not bool(torch.isfinite(v).all()) for v in values)
            or type(beta) not in (int,float) or not math.isfinite(beta) or beta<0):
        raise WholeBatchHeld('complete finite G=4 whole-trace batch and frozen nonnegative beta required')
    if (type(statuses) not in (tuple,list) or len(statuses)!=actor_whole_logp.shape[0]
            or any(type(row) not in (tuple,list) or len(row)!=4 for row in statuses)):
        raise WholeBatchHeld('four ordered outcome statuses per group required')
    for group,row in enumerate(statuses):
        for sibling,status in enumerate(row):
            if type(status) is not str or status not in ('stopped','invalid','valid_lower_band','valid_measured_pass'):
                raise WholeBatchHeld('infrastructure/missing/unqualified endpoint holds entire fresh batch')
            utility=float(operational_utility[group,sibling].detach())
            if (status in ('stopped','invalid') and utility!=0
                    or status=='valid_lower_band' and not 1<=utility<2
                    or status=='valid_measured_pass' and not 2<=utility<3):
                raise WholeBatchHeld('typed adopted operational utility band mismatch')
    difference=(actor_whole_logp-reference_whole_logp).detach()
    q=(operational_utility.detach()-float(beta)*difference).detach()
    baseline=(q.sum(dim=1,keepdim=True)-q)/3
    advantage=(q-baseline).detach()
    loss=-(advantage*actor_whole_logp).mean()
    if any(not bool(torch.isfinite(v).all()) for v in (difference,q,baseline,advantage,loss)):
        raise WholeBatchHeld('nonfinite coefficient/loss holds complete batch before backward')
    return loss,{'d':difference,'q':q,'sibling_baseline':baseline,'advantage':advantage,
                 'root_groups':actor_whole_logp.shape[0],'roots_per_group':4,
                 'dropped_candidates':0,'coefficient_detached':True}


def conditional_repair_loss(repair_whole_logp,reference_repair_logp,repair_utility,initial_utility,*,beta):
    """Core §3.5 conditional semigradient, separate from four-root baseline.

    Its coefficient is U2-beta*drepair-U1. This is not an unbiased complete
    deployed initial+repair return estimator; selection/context is held fixed.
    """
    values=(repair_whole_logp,reference_repair_logp,repair_utility,initial_utility)
    if (any(type(v) is not torch.Tensor or v.ndim!=1 or not v.is_floating_point() for v in values)
            or repair_whole_logp.numel()<1
            or any(v.shape!=repair_whole_logp.shape or v.device!=repair_whole_logp.device for v in values)
            or any(not bool(torch.isfinite(v).all()) for v in values)
            or any(not bool(((v==0)|((v>=1)&(v<3))).all()) for v in (repair_utility,initial_utility))
            or type(beta) not in (int,float) or not math.isfinite(beta) or beta<0):
        raise WholeBatchHeld('complete finite frozen-selection repair cohort required')
    raw_improvement=(repair_utility-initial_utility).detach()
    coefficient=(raw_improvement-float(beta)*(repair_whole_logp-reference_repair_logp).detach()).detach()
    loss=-(coefficient*repair_whole_logp).mean()
    if any(not bool(torch.isfinite(v).all()) for v in (raw_improvement,coefficient,loss)):
        raise WholeBatchHeld('nonfinite repair coefficient/loss holds complete repair cohort')
    return loss,{'raw_improvement':raw_improvement,
        'regularized_improvement':coefficient,'conditional_semigradient_only':True}
