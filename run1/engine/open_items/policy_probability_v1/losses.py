"""Adopted whole-trace score-function arithmetic, no optimizer or trainer.

Round 13 §4.3–4.4, amendment15 R2/R3 and adopted Learning/assessment:
raw leave-one-out; detached KL coefficient; every attempted trace retained;
conditional repair credit is separate from deployed 1+1 return gradients.
"""
import math
import torch
from action_units_v2.contract import require_sha


class BatchHold(ValueError):
    pass


def _finite(value, name, *, frozen=False):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise BatchHold(name+' must contain complete finite tensor feedback; no candidate dropping')
    if frozen and value.requires_grad: raise BatchHold(name+' must be frozen/detached')
    return value


def verify_on_policy(generation_log_prob, replay_log_prob, *, tolerance):
    _finite(generation_log_prob, 'generation scores', frozen=True)
    _finite(replay_log_prob, 'replay scores')
    if (type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0
            or generation_log_prob.shape != replay_log_prob.shape or generation_log_prob.numel() == 0):
        raise BatchHold('frozen tolerance and exact nonempty replay shape required')
    difference = (generation_log_prob-replay_log_prob.detach()).abs().max()
    if float(difference) > tolerance: raise BatchHold('generation/replay likelihood mismatch holds the entire batch')
    return float(difference)


def rl_batch_loss(root_log_prob, root_reference_log_prob, root_utility, *, beta,
                  expected_groups, expected_repairs, group_condition_sha256, attempt_ids,
                  repair_log_prob, repair_reference_log_prob, repair_utility, incumbent_utility,
                  repair_parents):
    """Pure conditional score loss for a complete root+repair packet.

    Declared condition hashes must bind actual source/request/context upstream.
    Receipt/actor/trace authentication, collection retry and optimizer ownership
    are not supplied by this mathematical helper.
    """
    actor = _finite(root_log_prob, 'root actor scores')
    reference = _finite(root_reference_log_prob, 'root reference scores', frozen=True)
    utility = _finite(root_utility, 'root utility', frozen=True)
    if (type(expected_groups) is not int or expected_groups <= 0
            or type(expected_repairs) is not int or expected_repairs < 0
            or actor.shape != (expected_groups, 4) or reference.shape != actor.shape or utility.shape != actor.shape):
        raise BatchHold('all four siblings in every declared root group are required')
    if type(beta) not in (int, float) or not math.isfinite(beta) or beta < 0:
        raise BatchHold('fixed finite nonnegative calibrated beta required')
    if bool(((utility < 0) | (utility >= 3) | ((utility > 0) & (utility < 1))).any()):
        raise BatchHold('operational utility must be zero or in the declared valid bands [1,3)')
    if len(group_condition_sha256) != expected_groups or len(attempt_ids) != expected_groups:
        raise BatchHold('complete group/attempt binding arrays required')
    all_ids = []
    for conditions, ids in zip(group_condition_sha256, attempt_ids):
        if len(conditions) != 4 or len(set(conditions)) != 1 or len(ids) != 4:
            raise BatchHold('leave-one-out siblings must share the exact declared source/request condition')
        for value in (*conditions, *ids):
            try: require_sha(value, 'condition/attempt')
            except ValueError as error: raise BatchHold(str(error)) from error
        all_ids.extend(ids)
    if len(set(all_ids)) != len(all_ids): raise BatchHold('duplicated delivered attempt is not a new root draw')
    repair = _finite(repair_log_prob, 'repair actor scores')
    repair_reference = _finite(repair_reference_log_prob, 'repair reference scores', frozen=True)
    repair_u = _finite(repair_utility, 'repair utility', frozen=True)
    incumbent = _finite(incumbent_utility, 'incumbent utility', frozen=True)
    if any(t.device != actor.device or t.dtype != actor.dtype
            for t in (reference, utility, repair, repair_reference, repair_u, incumbent)):
        raise BatchHold('all likelihood/feedback tensors need the same explicit device and dtype')
    if (any(value.shape != (expected_repairs,) for value in (repair, repair_reference, repair_u, incumbent))
            or len(repair_parents) != expected_repairs):
        raise BatchHold('every declared attempted repair is required')
    if bool(((repair_u < 0) | (repair_u >= 3) | ((repair_u > 0) & (repair_u < 1))
            | (incumbent < 0) | (incumbent >= 3) | ((incumbent > 0) & (incumbent < 1))).any()):
        raise BatchHold('repair/incumbent utility outside declared bands')
    parents = []
    for item in repair_parents:
        if (not isinstance(item, (tuple, list)) or len(item) != 2 or any(type(i) is not int for i in item)
                or not 0 <= item[0] < expected_groups or not 0 <= item[1] < 4):
            raise BatchHold('repair must bind an actual retained root endpoint')
        parents.append(tuple(item))
    if len(set(parents)) != len(parents): raise BatchHold('repair selection must be without replacement')
    if any(float(incumbent[i]) != float(utility[g, k]) for i, (g, k) in enumerate(parents)):
        raise BatchHold('incumbent utility changed after repair selection')
    # The coefficient, including actor log-ratio, is detached as a whole. The
    # sampled whole-trace log probability alone carries the score gradient.
    q = (utility-beta*(actor-reference)).detach()
    advantage = q-(q.sum(dim=1, keepdim=True)-q)/3
    repair_credit = (repair_u-beta*(repair-repair_reference)-incumbent).detach()
    total = actor.numel()+repair.numel()
    loss = -((advantage*actor).sum()+(repair_credit*repair).sum())/total
    return {'loss': loss, 'root_advantage': advantage, 'root_regularized_utility': q,
        'repair_credit': repair_credit, 'raw_repair_improvement': (repair_u-incumbent).detach(),
        'normalizing_attempt_count': total, 'root_attempt_count': actor.numel(),
        'repair_attempt_count': repair.numel(),
        'scope': 'complete conditional root+repair score-function loss; not unbiased deployed 1+1 return'}
