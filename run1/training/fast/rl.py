"""G4 learning pass on the fast teacher-forced scorer.

Sampled rollouts are compiled to records (engine.compile_log) and scored
teacher-forced like SFT, with three RL-specific changes:

  * one backbone pass per photo group: the four sibling roots (same source,
    same request, same visible context) share a token block in batch.collate,
    and their identical S rows are computed once (share_s_rows)
  * an actor pass with gradients and a frozen-reference pass without them
  * the G4 objectives of training.g4: three-sibling leave-one-out root loss,
    q = utility - beta * (actor - reference), and the conditional repair
    semigradient, reduced as the original (sum of unnormalized group
    numerators divided by the configured denominator)

Repairs have their own context (the failed initial is described in the
prompt), so each repair is its own token block.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import torch

# RL structure. Source: research/jarvisevo_successor/ADOPTED_DESIGN_20261028.md,
# "Owner amendment — 10 November 2026: training allocation" (one visit to each
# RL pair, 32 source/request groups x 4 root attempts per update) and
# "Owner amendment — 10 November 2026 (late): RL structure and reward"
# (repairs, blocks, continuing updates, reflection).
GROUPS_PER_UPDATE = 32               # allocation amendment: "32 source/request groups"
ROOTS_PER_GROUP = 4                  # allocation amendment: "x 4 root attempts"
BLOCK_UPDATES = 250                  # late amendment, Blocks: "250 RL updates per block"
CONTINUING_UPDATES_PER_BLOCK = 170   # late amendment, Continuing updates: NOT IMPLEMENTED in the fast path
REFLECTION_UPDATES = 375             # late amendment, Reflection: NOT IMPLEMENTED in the fast path
FAILED_TERMINALS = ('invalid', 'stopped')


def root_failed(terminal, *, critical_satisfied=None):
    """THE repair rule: does this root attempt get a training repair?

    Late amendment, Repairs ("option B"): "Every failed root attempt gets one
    training repair; a root that passed gets none. A root has failed when it is
    invalid or stopped, or, once the measured contract exists, below full
    critical satisfaction."

    terminal: the root's resolved terminal ('complete', 'invalid', 'stopped').
    critical_satisfied: None while the reward is the engineering-status
    placeholder; the measured contract passes False for an executable root
    that misses a critical requirement, which then also counts as failed.
    Held roots never reach this rule (G4 holds their batch).
    """
    if terminal in FAILED_TERMINALS:
        return True
    return critical_satisfied is False


def repair_reason(terminal):
    """The repair context's ``policy_invalid_initial.reason`` for a failed root.
    Only 'stopped' and 'invalid' have a context today; a contract failure of an
    executable root needs its own repair context before the real reward lands."""
    if terminal not in FAILED_TERMINALS:
        raise ValueError('no repair context is defined for a failed root with terminal %r' % (terminal,))
    return terminal


def _members(n_records, members):
    """The record indices a plan visits: every record, or the given distinct subset."""
    if members is None:
        return list(range(n_records))
    members = [int(i) for i in members]
    if not members or len(set(members)) != len(members) or min(members) < 0 or max(members) >= n_records:
        raise ValueError('plan members must be a nonempty set of distinct record indices')
    return members


def visit_order(members, pass_index, shuffle_seed=None):
    """The record indices ``members`` in the order zero-based pass ``pass_index`` visits them.

    Without a seed: as given (file order), the same in every pass. With a seed: SFT's own
    shuffle law (train.pass_order; plan of record sft.shuffle_each_pass): sorted by the
    SHA-256 of "seed|pass|record index". It depends on nothing but those three numbers, so it
    is the same on every machine and a resumed run rebuilds it exactly. Over all records it
    equals train.pass_order(n, pass_index, seed).
    """
    if shuffle_seed is None:
        return list(members)
    import hashlib
    return sorted(members, key=lambda i: hashlib.sha256(('%d|%d|%d' % (shuffle_seed, pass_index, i)).encode()).digest())


class PassPlan:
    """One ordered visit to every pool record per pass (allocation amendment:
    "one visit to each qualified RL pair"). Update u takes the next
    ``groups`` records; the last update of a pass keeps its real, partial
    size. The record ids of an update are a function of the update index, so
    a resumed run continues the same pass.

    shuffle_seed (adopted proposal of 25 Nov 2026, section 3 "Visit order": in file order
    94.4% of 32-pair batches repeat a photo) visits each pass in ``visit_order``; None keeps
    file order. members limits the plan to those record indices (visits left out of a run)."""
    kind = 'pass'

    def __init__(self, n_records, groups, passes=1, max_updates=None, *, shuffle_seed=None, members=None):
        if n_records <= 0 or groups <= 0 or passes <= 0:
            raise ValueError('positive record, group and pass counts required')
        self.n_records, self.groups, self.passes = n_records, groups, passes
        self.members = _members(n_records, members)
        self.shuffle_seed = shuffle_seed
        self.per_pass = -(-len(self.members) // groups)
        self.updates = self.per_pass * passes if max_updates is None else min(max_updates, self.per_pass * passes)
        self._orders = {}

    def __len__(self):
        return self.updates

    def order(self, pass_index):
        order = self._orders.get(pass_index)
        if order is None:
            order = self._orders[pass_index] = visit_order(self.members, pass_index, self.shuffle_seed)
        return order

    def ids(self, update):
        pass_index, position = divmod(update, self.per_pass)
        return list(self.order(pass_index)[position * self.groups:(position + 1) * self.groups])


class CyclePlan:
    """Timing runs: ``updates`` full updates cycling through the records (or ``members``)."""
    kind = 'cycle'

    def __init__(self, n_records, groups, updates, *, members=None):
        self.n_records, self.groups, self.updates = n_records, groups, updates
        self.members = _members(n_records, members)

    def __len__(self):
        return self.updates

    def ids(self, update):
        n = len(self.members)
        return [self.members[(update * self.groups + g) % n] for g in range(self.groups)]


def no_repeat_updates(order, photo_of, groups, updates=None):
    """Updates of ``groups`` records, taken from ``order``, in which no photo appears twice.

    order: record indices in visit order (``visit_order``). photo_of[i]: record i's photo. The
    order is kept except for one thing: a record whose photo is already in the update being filled
    is postponed and offered again first to the next update (and the one after, as long as its
    photo keeps being there). So a photo with many pairs is spread out, one pair per update, and
    every other record moves up to fill the gap. Nothing is dropped, and with no repeated photo
    the result is the plain order cut into updates.

    No update ever holds a photo twice. updates=None lays out the whole order; once the order is
    used up the postponed records fill further updates, which can then be smaller than ``groups``
    (down to one record each for a photo with more pairs than there were updates). updates=N
    returns the first N updates and stops: records still postponed then are simply not among them.
    Deterministic: a function of ``order`` and ``photo_of`` alone.
    """
    import collections
    if groups <= 0:
        raise ValueError('positive group count required')
    stream = iter(order)
    waiting = collections.deque()              # postponed records, oldest first
    out = []
    exhausted = False
    while updates is None or len(out) < updates:
        current, photos, kept = [], set(), collections.deque()
        while waiting and len(current) < groups:
            i = waiting.popleft()
            if photo_of[i] in photos:
                kept.append(i)
            else:
                current.append(i)
                photos.add(photo_of[i])
        kept.extend(waiting)                   # anything not looked at stays, in order
        waiting = kept
        while len(current) < groups and not exhausted:
            i = next(stream, None)
            if i is None:
                exhausted = True
            elif photo_of[i] in photos:
                waiting.append(i)
            else:
                current.append(i)
                photos.add(photo_of[i])
        if not current:
            break
        out.append(current)
        if exhausted and not waiting:
            break
    return out


class NoRepeatPlan:
    """One pass over the pool in the seeded shuffle, with no photo twice in one update
    (handoff of 26 Nov 2026, A3 setting 1: "the pilot's rule on the whole pool").

    The pilot subsets were laid out by training.fast.rl_subset with ``no_repeat_updates`` and then
    run in file order. On the whole pool the records stay in manifest order, so the trainer lays
    the same thing out itself: ``visit_order(members, 0, shuffle_seed)`` cut by ``no_repeat_updates``
    with each record's photo. Update u's records are a function of (members, seed, the photos, u),
    so a resumed run rebuilds the same pass. The last updates of the pass can be smaller than
    ``groups`` (the pairs still postponed when the order runs out)."""
    kind = 'pass'
    passes = 1

    def __init__(self, n_records, groups, max_updates=None, *, shuffle_seed, members=None, photo_of):
        if n_records <= 0 or groups <= 0:
            raise ValueError('positive record and group counts required')
        if len(photo_of) != n_records:
            raise ValueError('photo_of names %d records; the pool has %d' % (len(photo_of), n_records))
        self.n_records, self.groups, self.shuffle_seed = n_records, groups, shuffle_seed
        self.members = _members(n_records, members)
        self._updates = no_repeat_updates(visit_order(self.members, 0, shuffle_seed), photo_of, groups)
        self.per_pass = len(self._updates)
        self.updates = self.per_pass if max_updates is None else min(max_updates, self.per_pass)

    def __len__(self):
        return self.updates

    def ids(self, update):
        return list(self._updates[update])


def repeat_share(plan, photo_of):
    """How much the plan's updates repeat a photo. photo_of[i] names record i's photo (its
    before_sha256). Sibling pairs of one photo are adjacent in file order.

      updates_with_a_repeated_photo, share   updates holding some photo at least twice (the measure
                                             the proposal quotes for file order)
      distinct_photo_share                   mean over updates of distinct photos / pairs
      most_copies_in_an_update               the most pairs of one photo any update holds
      repeat_pair_share                      pairs that are not the first of their photo in their
                                             update, of all pairs visited

    A uniform shuffle does not forbid a repeat. Where a few photos have very many pairs, "some
    photo twice" stays common after shuffling while the batches are nearly all distinct photos:
    on the 96,841 SFT visit pairs of 24 Nov (one photo has 1,683 pairs), 32-pair updates go from
    share 0.828 / distinct 0.684 / up to 32 copies in file order to 0.285 / 0.989 / 4 shuffled.
    """
    import collections
    repeated, distinct, most, extra, pairs = 0, 0., 0, 0, 0
    for update in range(len(plan)):
        counts = collections.Counter(photo_of[i] for i in plan.ids(update))
        n = sum(counts.values())
        repeated += len(counts) != n
        distinct += len(counts) / n
        most = max(most, max(counts.values()))
        extra += n - len(counts)
        pairs += n
    updates = len(plan)
    return {'updates': updates, 'updates_with_a_repeated_photo': repeated,
            'share': repeated / updates if updates else None,
            'distinct_photo_share': distinct / updates if updates else None,
            'most_copies_in_an_update': most, 'repeat_pair_share': extra / pairs if pairs else None}


def edit_stats(logs):
    """What one update's sampled edits look like (host side, from the rollouts' own logs; the
    scoreboard rows of the adopted proposal, sections 4.1 and 4.5, per update):

      draws                       edits sampled
      decisions_per_edit          mean number of decisions of an edit (forced ones included), and of
      scored_decisions_per_edit   the decisions that carry a probability
      terminal_share              complete / invalid / stopped / held shares; invalid_share on its own
      curves                      point curves (one per channel): how many, points per curve (mean,
                                  largest, histogram), the share of draws with one, and the invalid
                                  share among those draws
      masks                       share of draws with at least one mask, masks per draw, and the share
                                  of draws holding each mask kind
    """
    import collections
    n = len(logs)
    if not n:
        return None
    terminals = collections.Counter(log.terminal for log in logs)
    decisions = [len(log.decisions) for log in logs]
    scored = [sum(d.kind >= 0 for d in log.decisions) for log in logs]
    points, with_curve, invalid_with_curve = [], 0, 0
    with_mask, mask_total, by_kind = 0, 0, collections.Counter()
    for log in logs:
        own = [int(sum(d.value)) for d in log.decisions if d.query[0] == 'coverage_curve_x']
        points.extend(own)
        if own:
            with_curve += 1
            invalid_with_curve += log.terminal == 'invalid'
        structure = getattr(log, 'structure', None) or {}
        count = structure.get('mask_count') or 0
        mask_total += count
        with_mask += count > 0
        for kind in {node['kind'] for node in structure.get('nodes', ())}:
            by_kind[kind] += 1
    histogram = collections.Counter(points)
    return {'draws': n, 'decisions_per_edit': sum(decisions) / n, 'scored_decisions_per_edit': sum(scored) / n,
            'terminal_share': {k: v / n for k, v in sorted(terminals.items(), key=lambda kv: str(kv[0]))},
            'invalid_share': terminals.get('invalid', 0) / n,
            'curves': {'curves': len(points), 'draws_with_a_curve_share': with_curve / n,
                       'points_per_curve': sum(points) / len(points) if points else None,
                       'points_per_curve_largest': max(points) if points else None,
                       'points_histogram': {str(k): histogram[k] for k in sorted(histogram)},
                       'invalid_share_of_draws_with_a_curve': invalid_with_curve / with_curve if with_curve else None},
            'masks': {'draws_with_a_mask_share': with_mask / n, 'masks_per_draw': mask_total / n,
                      'draws_with_kind_share': {k: by_kind[k] / n for k in sorted(by_kind)}}}


def block_of(update, block_updates):
    return update // block_updates


def block_ends(update, total_updates, block_updates):
    """True when ``update`` (0-based) is the last update of its block."""
    return (update + 1) % block_updates == 0 or update + 1 == total_updates


def corpus_summary(n_records, *, groups=GROUPS_PER_UPDATE, block_updates=BLOCK_UPDATES, passes=1):
    """Update/block arithmetic of a corpus pass (252,876 pairs -> 7,903 updates,
    1,011,504 roots, 32 blocks, the last of 153 updates). n_records: the pairs the
    pass visits."""
    plan = PassPlan(n_records, groups, passes)
    updates = len(plan)
    blocks = -(-updates // block_updates)
    return {'records': n_records, 'updates': updates, 'last_update_groups': len(plan.ids(updates - 1)),
            'roots': ROOTS_PER_GROUP * n_records * passes, 'blocks': blocks,
            'last_block_updates': updates - (blocks - 1) * block_updates,
            'continuing_updates_not_implemented': round(CONTINUING_UPDATES_PER_BLOCK / BLOCK_UPDATES * updates),
            'reflection_updates_not_implemented': REFLECTION_UPDATES}


DIAGNOSTIC_REDUCTION = 'diagnostic_trace_count_128_plus_R'
# Decoder query-length bucket ratio for learning/rollout batches (padding only;
# fewer buckets = fewer decoder kernel launches). Set by rl_train --bucket-ratio.
BUCKET_RATIO = 1.5
SEPARATE_REDUCTION = 'root_mean_plus_weighted_repair_sum_per_root'


def root_coefficients(actor, reference, utility, *, beta):
    """training.g4.root_loss coefficients for [G, 4] whole-trace log-probs."""
    difference = (actor - reference).detach()
    q = (utility.detach() - beta * difference).detach()
    baseline = (q.sum(dim=1, keepdim=True) - q) / 3
    return (q - baseline).detach(), {'d': difference, 'q': q, 'sibling_baseline': baseline}


def root_loss(actor, reference, utility, *, beta):
    """Exactly training.g4.root_loss: -(advantage * actor).mean() over [G, 4]."""
    if actor.ndim != 2 or actor.shape[1] != 4 or reference.shape != actor.shape or utility.shape != actor.shape:
        raise ValueError('complete G=4 own-role whole-trace tensors are required')
    advantage, parts = root_coefficients(actor, reference, utility, beta=beta)
    loss = -(advantage * actor).mean()
    return loss, {**parts, 'advantage': advantage}


def repair_loss(actor, reference, repair_utility, initial_utility, *, beta):
    """Exactly training.g4.conditional_repair_loss over a 1-D repair cohort."""
    raw = (repair_utility - initial_utility).detach()
    coefficient = (raw - beta * (actor - reference).detach()).detach()
    return -(coefficient * actor).mean(), {'raw_improvement': raw, 'regularized_improvement': coefficient}


def gradient_denominator(reduction, *, roots, repairs):
    if reduction == DIAGNOSTIC_REDUCTION:
        return roots + repairs
    if reduction == SEPARATE_REDUCTION:
        return roots
    raise ValueError('explicit known reduction required')


@dataclass
class Group:
    """One photo/request: four ordered roots plus optional repairs."""
    block: int                       # backbone item index of the root context
    roots: list                      # 4 compiled records
    utilities: list                  # 4 floats
    repairs: list = field(default_factory=list)      # (root index, record, utility, backbone item index)


def prepare(records, blocks, block_tokens, schema, device, *, share_s_rows=True, kl_atoms=False, labels=False,
            group_heads=None, reward_cap=None, width_scale=None):
    """Collated scoring batch on the device (read-only; reusable across passes:
    the frozen-reference and the actor pass score the same records). kl_atoms
    adds the atom groups ``trace_terms`` needs for the exact per-decision KL;
    labels adds host-only per-decision labels (head, operation) so the tail
    diagnostics can say which decisions carry the log-ratio. group_heads
    (EXPERIMENTAL grouped penalty): head indices whose repeated decisions are
    averaged within their group in the penalty (``group_weights``). reward_cap (EXPERIMENTAL,
    stress test): (head indices, N); the decisions of those heads in one record together count as
    at most N decisions in the REWARD part of the loss (``reward_cap_weights``). width_scale
    (narrowed start policy, ``--beta-by-width``): (narrow.HeadGroups, widths); every decision
    carries width^2 of its head group in the latent penalty (``narrow.penalty_weights``:
    ``penalty_weight``, ``penalty_weight_atoms`` and, for the knot vector, ``rest_weight``)."""
    from .batch import collate
    from .decoder import to_device_packed
    batch = collate(records, schema, loss_denominator=1, blocks=blocks, block_tokens=block_tokens,
                    bucket_ratio=BUCKET_RATIO, share_s_rows=share_s_rows, kl_atoms=kl_atoms,
                    census=labels or group_heads is not None or reward_cap is not None or width_scale is not None)
    batch = to_device_packed(batch, device)
    if reward_cap is not None:
        for c, weight in zip(batch['bank']['kinds'], reward_cap_weights(batch, *reward_cap)):
            if weight is not None:
                c['reward_weight'] = torch.from_numpy(weight).to(device, non_blocking=True)
    if group_heads is not None:
        for c, weight in zip(batch['bank']['kinds'], group_weights(batch, group_heads)):
            if weight is not None:
                c['penalty_weight'] = torch.from_numpy(weight).to(device, non_blocking=True)
    if width_scale is not None:
        from . import narrow
        names = {'penalty': 'penalty_weight', 'atoms': 'penalty_weight_atoms', 'rest': 'rest_weight'}
        for c, weights in zip(batch['bank']['kinds'], narrow.penalty_weights(batch, *width_scale)):
            for key, name in names.items():
                if weights[key] is not None:
                    value = torch.from_numpy(weights[key]).to(device, non_blocking=True)
                    c[name] = c[name] * value if name in c else value
    return batch


def group_weights(batch, group_heads):
    """EXPERIMENTAL grouped penalty. Per bank kind entry, the weight of every decision in the
    penalty: 1 / n for a decision of a head in ``group_heads``, where n is the number of
    decisions of that head in the same mask (target slot) of the same record, and 1 for every
    other decision (None when an entry has no grouped decision). A group's decisions are then
    averaged instead of summed, the way the SFT loss averages the events of a stage."""
    import numpy as np
    labels = batch['census_host']
    as_np = lambda v: v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    head, target, record = (as_np(labels[k]).astype(np.int64) for k in ('head', 'target', 'record'))
    grouped = np.isin(head, np.asarray(sorted(group_heads), np.int64))
    weight = np.ones(len(head), np.float64)
    if grouped.any():
        index = np.flatnonzero(grouped)
        keys = np.stack((record[index], target[index], head[index]), axis=1)
        _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        weight[index] = 1. / counts[inverse.reshape(-1)]
    out = []
    for c in batch['bank']['kinds']:
        members = as_np(c['members_host'])
        out.append(weight[members] if grouped[members].any() else None)
    return out


def reward_cap_weights(batch, heads, cap):
    """EXPERIMENTAL (stress test of the brush excursion). Per bank kind entry, the weight of every
    decision in the REWARD part of the loss: min(1, cap / n) for a decision of a head in ``heads``,
    where n is the number of decisions of those heads in the same record, and 1 for every other
    decision (None when an entry has no such decision). The capped heads' decisions of one edit
    then weigh together as at most ``cap`` decisions, however many there are; the penalty, the
    sampled log-ratio and every diagnostic keep the unweighted sum."""
    import numpy as np
    labels = batch['census_host']
    as_np = lambda v: v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    head, record = (as_np(labels[k]).astype(np.int64) for k in ('head', 'record'))
    capped = np.isin(head, np.asarray(sorted(heads), np.int64))
    weight = np.ones(len(head), np.float64)
    if capped.any():
        index = np.flatnonzero(capped)
        counts = np.bincount(record[index], minlength=int(record.max()) + 1)
        weight[index] = np.minimum(1., float(cap) / counts[record[index]])
    out = []
    for c in batch['bank']['kinds']:
        members = as_np(c['members_host'])
        out.append(weight[members] if capped[members].any() else None)
    return out


class StratifiedPlan:
    """EXPERIMENTAL anchor plan (brush-mask test, second batch): like train.Plan, but ``rare`` of
    every update's ``batch`` originals are taken from ``rare_cycle`` (a round-robin over the
    originals that contain rarely used heads) and the rest in order from the first original."""

    def __init__(self, n_records, updates, batch, microbatch, rare_cycle, rare):
        if not rare_cycle or not 0 < rare <= batch:
            raise ValueError('a nonempty rare cycle and 0 < rare <= batch required')
        self.keys, self.denominators = [], []
        cursor = taken = 0
        for update in range(updates):
            members = [int(rare_cycle[(taken + i) % len(rare_cycle)]) for i in range(rare)]
            members += [(cursor + i) % n_records for i in range(batch - rare)]
            taken += rare
            cursor = (cursor + batch - rare) % n_records
            self.denominators.append(len(members))
            for start in range(0, len(members), microbatch):
                self.keys.append((update, members[start:start + microbatch]))


def replay_kl(actor_bank, reference_bank, batch):
    """EXPERIMENTAL replay penalty (brush-mask test, second batch): per record of a FIXED
    teacher-forced batch (``prepare(kl_atoms=True)``), the latent KL (``kl.latent``: the exact KL
    for the discrete and conditional laws, the latent-draw bound for sliders) of the actor's laws
    from the frozen reference's, summed over the decisions with a closed form. Differentiable in
    the actor. The knot-count law has no closed form and is left out."""
    from . import kl as kl_module
    from .batch import K_UNIF
    total = torch.zeros(batch['records'], dtype=torch.float64, device=actor_bank.device)
    for c in batch['bank']['kinds']:
        if c['kind'] == K_UNIF:
            continue
        index = c['index']
        x_a = actor_bank.index_select(0, index.reshape(-1)).view(index.shape).double()
        with torch.no_grad():
            x_r = reference_bank.index_select(0, index.reshape(-1)).view(index.shape).double()
        if 'pad' in c:
            x_a = torch.where(c['pad'], c['pad_value'], x_a)
            x_r = torch.where(c['pad'], c['pad_value'], x_r)
        value = weighted_latent(c['kind'], x_a, x_r, c, c)
        if value is not None:
            total = total.index_add(0, c['record'], value)
    return total


def weighted_latent(kind, x_a, x_r, c, c_r):
    """``kl.latent`` per decision with the entry's penalty weights, or None for a kind without a
    closed form. Without weights it is ``kl.latent`` itself. ``penalty_weight`` multiplies the
    decision's term; a slider with ``penalty_weight_atoms`` (``--beta-by-width``) carries that
    weight on its "default or set" part and ``penalty_weight`` on its normal part."""
    from . import kl as kl_module
    from .batch import K_CNORM
    weight, atoms = c.get('penalty_weight'), c.get('penalty_weight_atoms')
    if atoms is not None and kind == K_CNORM:
        component, normal = kl_module.latent_parts(x_a, x_r, c, c_r)
        return component * atoms + (normal if weight is None else normal * weight)
    value = kl_module.latent(kind, x_a, x_r, c, c_r)
    return value if value is None or weight is None else value * weight


def head_events(record, match='dab'):
    """Decision events of one compiled record (``engine.compile_log`` or ``records.compile_result``)
    whose head name contains ``match``: the unit of the trainer's sampled-brush counts
    (``head_decisions`` on a labelled batch), computed on the host without collating."""
    import numpy as np
    heads = [i for i, name in enumerate(record['head_names']) if match in name]
    e_row = np.asarray(record['e_row'], np.int64)
    if not heads or not len(e_row):
        return 0
    q_off = np.concatenate(([0], np.cumsum(np.asarray(record['row_q'], np.int64))))
    query = q_off[e_row] + np.asarray(record['e_qpos'], np.int64)
    return int(np.isin(np.asarray(record['q'])[query, 0], heads).sum())


def head_decisions(batch, heads):
    """(decisions, records with at least one) of the given heads in a labelled batch."""
    import numpy as np
    labels = batch['census_host']
    as_np = lambda v: v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    hit = np.isin(as_np(labels['head']), np.asarray(sorted(heads), np.int64))
    return int(hit.sum()), int(len(np.unique(as_np(labels['record'])[hit])))


def score(decoder, records, blocks, block_tokens, schema, taps, *, share_s_rows=True, projected=None,
          return_kinds=False, prepared=None):
    """Whole-trace raw log-probs (and SFT losses) for records over token blocks.

    return_kinds=True also returns detached per-record log-prob sums and event
    counts by law kind, [records, len(records.KINDS)] each (diagnostics; the law
    pass is repeated without autograd). prepared: a batch from ``prepare``.
    """
    from .decoder import decoder_outputs, stage_nll
    device = (taps if taps is not None else projected)[0].device
    batch = prepared if prepared is not None else prepare(records, blocks, block_tokens, schema, device,
                                                          share_s_rows=share_s_rows)
    outputs = decoder_outputs(decoder, batch, taps, projected=projected)
    _, sft, whole = stage_nll(outputs, batch)
    if not return_kinds:
        return whole, sft
    from .decoder import banked_log_probs, event_log_probs
    from .records import KINDS
    with torch.no_grad():
        banked = isinstance(outputs, torch.Tensor)
        raw, _, _, record = (banked_log_probs if banked else event_log_probs)(outputs, batch)
        entries = batch['bank']['kinds'] if banked else batch['kinds']
        kind = torch.cat([torch.full((c['record'].numel(),), c['kind'], dtype=torch.long) for c in entries]
                         ).to(raw.device, non_blocking=True)
        K, B = len(KINDS), batch['records']
        slot = record * K + kind
        sums = raw.new_zeros(B * K).index_add(0, slot, raw.detach()).view(B, K)
        counts = raw.new_zeros(B * K).index_add(0, slot, torch.ones_like(raw)).view(B, K)
    return whole, sft, sums, counts


def microbatch_loss(groups, actor_whole, reference_whole, *, beta, reduction_weight, denominator):
    """Unnormalized G4 numerator of these groups divided by the update denominator.

    actor_whole/reference_whole: [R] in record order = all roots (4 per group,
    group order) then all repairs (group order, repair order).
    """
    G = len(groups)
    device = actor_whole.device
    roots_a = actor_whole[:4 * G].view(G, 4)
    roots_r = reference_whole[:4 * G].view(G, 4)
    utility = torch.tensor([g.utilities for g in groups], dtype=torch.float64).to(device, non_blocking=True)
    root_mean, root_parts = root_loss(roots_a, roots_r, utility, beta=beta)
    numerator = 4 * G * root_mean
    repair_parts = None
    n_rep = sum(len(g.repairs) for g in groups)
    if n_rep:
        rep_a, rep_r = actor_whole[4 * G:], reference_whole[4 * G:]
        rep_u = torch.tensor([u for g in groups for _, _, u, _ in g.repairs],
                             dtype=torch.float64).to(device, non_blocking=True)
        init_u = torch.tensor([g.utilities[i] for g in groups for i, _, _, _ in g.repairs],
                              dtype=torch.float64).to(device, non_blocking=True)
        repair_mean, repair_parts = repair_loss(rep_a, rep_r, rep_u, init_u, beta=beta)
        numerator = numerator + reduction_weight * n_rep * repair_mean
    return numerator / denominator, {'root': root_parts, 'repair': repair_parts}


def learning_step(groups, *, actor_taps, reference_taps, block_tokens, actor_decoder, reference_decoder, schema,
                  beta, reduction_weight, denominator, share_s_rows=True):
    """Backward of one microbatch of groups; returns detached diagnostics.

    actor_taps/reference_taps: callables (indices of backbone items) -> taps of
    those items (grad for the actor). Blocks are local to the microbatch.
    """
    records, blocks, items = [], [], []
    for g in groups:
        if g.block not in items:
            items.append(g.block)
        records.extend(g.roots)
        blocks.extend([items.index(g.block)] * 4)
    for g in groups:
        for _, record, _, item in g.repairs:
            if item not in items:
                items.append(item)
            records.append(record)
            blocks.append(items.index(item))
    tokens = [block_tokens[i] for i in items]
    with torch.no_grad():
        ref_whole, _ = score(reference_decoder, records, blocks, tokens, schema, reference_taps(items),
                             share_s_rows=share_s_rows)
    actor_whole, _ = score(actor_decoder, records, blocks, tokens, schema, actor_taps(items),
                           share_s_rows=share_s_rows)
    loss, parts = microbatch_loss(groups, actor_whole, ref_whole, beta=beta, reduction_weight=reduction_weight,
                                  denominator=denominator)
    loss.backward()
    return {'loss': loss.detach(), 'actor_whole': actor_whole.detach(), 'reference_whole': ref_whole,
            'advantage': parts['root']['advantage']}


def shared_frozen_copy(module):
    """Frozen copy of a backbone that shares every tensor the actor does not train.

    Only tensors with requires_grad are duplicated (full mode: the language
    decoder blocks and final norm, ~7 GB bf16; LoRA: the adapters), so the
    frozen reference costs the trainable set once instead of a second model.
    """
    import copy
    memo = {id(p): p for p in module.parameters() if not p.requires_grad}
    memo.update({id(b): b for b in module.buffers()})
    twin = copy.deepcopy(module, memo)
    shared = sum(p.numel() for p in module.parameters() if not p.requires_grad)
    for p in twin.parameters():
        if id(p) not in memo:
            p.requires_grad_(False)
    return twin.eval(), {'shared_parameters': shared,
                         'copied_parameters': sum(p.numel() for p in module.parameters() if p.requires_grad)}


class ReferenceMemory:
    """Frozen-reference decoder memory (projected taps) of every backbone item.

    The reference is frozen and its backbone reads only the photo context, so
    its projected taps are a constant of (photo, context kind) for the whole
    run. They are computed once, before the first update, with the actor
    itself (actor == reference until the first step): no reference backbone
    ever lives on the GPU and no reference backbone pass runs inside updates.
    Stored flat [sum T, width] per memory layer on ``store`` (the GPU when it
    fits the budget, else pinned host memory or a file-backed tensor).
    """

    def __init__(self, keys, tokens, *, layers, width, dtype, device, gpu_bytes=8 * 2 ** 30, file=None):
        self.device = device
        self.spans, cursor = {}, 0
        for key, n in zip(keys, tokens):
            self.spans[key] = (cursor, cursor + n)
            cursor += n
        self.bytes = layers * cursor * width * torch.empty(0, dtype=dtype).element_size()
        cuda = str(device).startswith('cuda')
        if file is not None:
            self.store_device, self.kind = 'cpu', 'file'
            self.parts = [torch.from_file(str(file) + '.%d' % k, shared=True, size=cursor * width,
                                          dtype=dtype).view(cursor, width) for k in range(layers)]
        elif cuda and self.bytes > gpu_bytes:
            self.store_device, self.kind = 'cpu', 'host_pinned'
            self.parts = [torch.empty((cursor, width), dtype=dtype).pin_memory() for _ in range(layers)]
        else:
            self.store_device, self.kind = device, 'device'
            self.parts = [torch.empty((cursor, width), dtype=dtype, device=device) for _ in range(layers)]

    @torch.no_grad()
    def fill(self, keys, projected):
        """projected: list per layer of [sum T of keys, width] in key order."""
        offset = 0
        for key in keys:
            a, b = self.spans[key]
            for part, value in zip(self.parts, projected):
                part[a:b] = value[offset:offset + b - a].to(part.device)
            offset += b - a

    def get(self, keys):
        spans = [self.spans[key] for key in keys]
        return [torch.cat([part[a:b] for a, b in spans]).to(self.device, non_blocking=True) for part in self.parts]


# ---------------------------------------------------------------------------
# Experimental penalty arms and tail diagnostics (slider tail behind the RL
# drift, sign-off sheet T2). MEASUREMENT ONLY: the adopted estimator is
# root_loss / repair_loss above with the sampled whole-trace log-ratio, and
# rl_train uses these functions only when an arm or --tail-diagnostics is
# asked for. ``sampled`` here reproduces the adopted numerator (test_rl).
PENALTIES = ('sampled', 'exact', 'exact_cross', 'clip', 'latent')


def bank_of(decoder, prepared, taps, *, projected=None):
    """The flat bank of head outputs for a prepared batch (banked heads required)."""
    from .decoder import decoder_outputs
    bank = decoder_outputs(decoder, prepared, taps, projected=projected)
    if not isinstance(bank, torch.Tensor):
        raise RuntimeError('penalty arms and tail diagnostics need the banked head outputs (decoder.BANKED)')
    return bank


def floored_reference(batch, floor):
    """The batch's law constants with the sigma floor raised to ``floor`` x the
    slider range (never below the built-in 1e-3) for the FROZEN REFERENCE only.
    Luminance uses its field range [0, 1]. The actor's constants are untouched."""
    from .batch import K_CCNORM, K_CNORM, K_LUM
    log_f = math.log(floor)
    kinds = []
    for c in batch['bank']['kinds']:
        if c['kind'] in (K_CNORM, K_CCNORM):
            c = dict(c, log_floor=torch.maximum(c['log_floor'], c['log_range'] + log_f))
        elif c['kind'] == K_LUM:
            c = dict(c, log_floor_base=torch.maximum(c['log_floor_base'], torch.full_like(c['log_floor_base'], log_f)))
        kinds.append(c)
    return kinds


def _law(kind, x, c):
    from . import laws
    from .batch import K_BERN, K_CARD, K_CAT, K_CNORM, K_LUM
    if kind == K_BERN:
        return laws.bernoulli(x[:, 0], c['sign'])[0]
    if kind == K_CAT:
        return laws.categorical(x, None, c['target'])[0]
    if kind == K_CARD:
        return laws.cardinality_merged(x, c)[0]
    if kind == K_LUM:
        return laws.luminance(x[:, 0], x[:, 1], c)[0]
    law = laws.censored_normal if kind == K_CNORM else laws.conditional_censored_normal
    return law(x[:, 0], x[:, 1], x[:, 2:], c)[0]


def trace_terms(actor_bank, reference_bank, batch, *, floor=None, clip=None, exact=False, latent=False,
                diagnostics=False):
    """Per-record terms of every penalty arm from the actor's and the frozen
    reference's head outputs over one prepared batch (``kl_atoms=True``).

      actor_whole              sum of the actor's raw log-probs (differentiable)
      actor_reward_whole       only with ``prepare(reward_cap=...)``: the same sum with each decision's
                               reward weight (differentiable); the reward part of the loss uses it
      reference_whole          the unmodified reference's (what the adopted d uses)
      penalty_reference_whole  the reference's with its sigma floored (= reference_whole without a floor)
      clipped                  sum over decisions of clip(d_decision, +-clip) against the penalty reference
      exact_kl                 sum over decisions with a closed form of KL(actor || penalty reference);
                               differentiable when exact=True. With latent=True it is instead the
                               latent-draw upper bound of ``kl.latent`` (differentiable). With a grouped
                               penalty (``prepare(group_heads=...)``) each decision carries its group
                               weight in this sum, and only in this sum. With ``prepare(width_scale=...)``
                               and latent=True each decision carries width^2 of its head group here
                               (``weighted_latent``)
      sampled_rest             the sampled log-ratio of the decisions without a closed form (the knot
                               vector); with ``prepare(width_scale=...)`` each carries its width^2
      exact_kl_true            (diagnostics) the same exact KL against the unmodified reference
      d_kind, n_kind           [records, kinds] sampled log-ratio sums against the unmodified
                               reference and decision counts, by law kind
      decision_abs_max, decision_over_100
                               (diagnostics) [kinds] largest |d| of one decision and how many exceed 100 nats

    Everything except actor_whole (and exact_kl when exact=True) is detached.
    """
    from . import kl as kl_module
    from .batch import K_UNIF
    from .records import KINDS
    B, K = batch['records'], len(KINDS)
    kinds = batch['bank']['kinds']
    floored = floored_reference(batch, floor) if floor else kinds
    exact = exact or latent
    want_kl = exact or diagnostics
    penalty_kl = kl_module.latent if latent else kl_module.exact
    actor_raw, ref_raw, pen_raw, clipped, records, kind_ids = [], [], [], [], [], []
    reward_raw, reward_weighted = [], False
    kl_terms, kl_true, rest = [], [], []
    inputs = []                       # (kind entry, actor head outputs, reference head outputs), for attribution
    for c, cf in zip(kinds, floored):
        kind = c['kind']
        n = c['record'].numel()
        if kind == K_UNIF:
            a = r = rf = c['constant']
            x_a = x_r = None
        else:
            index = c['index']
            x_a = actor_bank.index_select(0, index.reshape(-1)).view(index.shape).double()
            with torch.no_grad():
                x_r = reference_bank.index_select(0, index.reshape(-1)).view(index.shape).double()
            if 'pad' in c:
                x_a = torch.where(c['pad'], c['pad_value'], x_a)
                x_r = torch.where(c['pad'], c['pad_value'], x_r)
            a = _law(kind, x_a, c)
            with torch.no_grad():
                r = _law(kind, x_r, c)
                rf = _law(kind, x_r, cf) if cf is not c else r
        actor_raw.append(a); ref_raw.append(r); pen_raw.append(rf)
        reward_weight = c.get('reward_weight')
        reward_raw.append(a if reward_weight is None else a * reward_weight)
        reward_weighted = reward_weighted or reward_weight is not None
        inputs.append((c, x_a, x_r))
        records.append(c['record'])
        kind_ids.append(torch.full((n,), kind, dtype=torch.long, device=c['record'].device))
        d_pen = (a - rf).detach()
        if clip is not None:
            clipped.append(d_pen.clamp(-clip, clip))
        zero = torch.zeros(n, dtype=torch.float64, device=c['record'].device)
        value = None
        split = latent and c.get('penalty_weight_atoms') is not None      # --beta-by-width: two weights in one slider
        if want_kl and x_a is not None:
            with (contextlib.nullcontext() if exact else torch.no_grad()):
                value = weighted_latent(kind, x_a, x_r, c, cf) if split else penalty_kl(kind, x_a, x_r, c, cf)
        if kind == K_UNIF:
            value = zero
        weight = c.get('penalty_weight') if value is not None and not split else None
        kl_terms.append(zero if value is None else value if weight is None else value * weight)
        rest_weight = c.get('rest_weight')
        rest.append(zero if value is not None else d_pen if rest_weight is None else d_pen * rest_weight)
        if diagnostics:
            if (cf is c and not latent) or value is None or kind == K_UNIF:
                kl_true.append(zero if value is None else value.detach())
            else:
                with torch.no_grad():
                    kl_true.append(kl_module.exact(kind, x_a.detach(), x_r, c, c))
    record = torch.cat(records)
    kind_id = torch.cat(kind_ids)

    def per_record(parts):
        flat = torch.cat(parts)
        return flat.new_zeros(B).index_add(0, record, flat)
    actor_events, ref_events = torch.cat(actor_raw), torch.cat(ref_raw)
    d_events = (actor_events - ref_events).detach()
    slot = record * K + kind_id
    out = {'actor_whole': per_record(actor_raw), 'reference_whole': per_record(ref_raw),
           'penalty_reference_whole': per_record(pen_raw),
           'd_kind': d_events.new_zeros(B * K).index_add(0, slot, d_events).view(B, K),
           'n_kind': d_events.new_zeros(B * K).index_add(0, slot, torch.ones_like(d_events)).view(B, K),
           'sampled_rest': per_record(rest)}
    if reward_weighted:
        out['actor_reward_whole'] = per_record(reward_raw)
    if clip is not None:
        out['clipped'] = per_record(clipped)
    if want_kl:
        out['exact_kl'] = per_record(kl_terms)
        if not exact:
            out['exact_kl'] = out['exact_kl'].detach()
    if diagnostics:
        out['exact_kl_true'] = per_record(kl_true)
        absolute = d_events.abs()
        out['decision_abs_max'] = absolute.new_zeros(K).scatter_reduce(0, kind_id, absolute, 'amax', include_self=True)
        out['decision_over_100'] = absolute.new_zeros(K).index_add(0, kind_id, (absolute > 100.).double())
        if 'census_host' in batch:
            out['attribution'] = _attribute(batch, inputs, d_events, actor_events, ref_events)
    return out


def _attribute(batch, inputs, d_events, actor_events, ref_events, top=8):
    """Which decisions carry the sampled log-ratio: sums per head and the largest single
    decisions with their law parameters (host side; diagnostics only)."""
    import numpy as np
    from .batch import K_CCNORM, K_CNORM, K_LUM
    labels = batch['census_host']
    as_np = lambda v: v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    members = [as_np(c['members_host']) for c, _, _ in inputs]
    order = np.concatenate(members)
    head, operation, kind = (as_np(labels[k])[order] for k in ('head', 'operation', 'kind'))
    d = d_events.double().cpu().numpy()
    n_heads = int(as_np(labels['head']).max()) + 1 if len(order) else 0
    stats = {name: np.zeros(n_heads) for name in ('sum', 'abs', 'max', 'events')}
    np.add.at(stats['sum'], head, d)
    np.add.at(stats['abs'], head, np.abs(d))
    np.maximum.at(stats['max'], head, np.abs(d))
    np.add.at(stats['events'], head, 1.)
    kind_of_head = np.full(n_heads, -1, np.int64)
    kind_of_head[head] = kind
    stats['kind'] = kind_of_head
    offsets = np.concatenate(([0], np.cumsum([len(m) for m in members])))
    picks = np.argsort(-np.abs(d))[:top]
    rows = []
    for e in picks.tolist():
        j = int(np.searchsorted(offsets, e, side='right') - 1)
        i = e - int(offsets[j])
        c, x_a, x_r = inputs[j]
        row = {'d': float(d[e]), 'head': int(head[e]), 'operation': int(operation[e]), 'kind': int(kind[e]),
               'actor_log_prob': float(actor_events[e]), 'reference_log_prob': float(ref_events[e])}
        if c['kind'] in (K_CNORM, K_CCNORM, K_LUM) and x_a is not None:
            if c['kind'] == K_LUM:
                floor = torch.maximum(c['log_floor_base'][i], c['log_floor'][i])
                low, high = float(c['previous'][i]), 1.
                atom = bool(c['at_previous'][i] | c['at_one'][i])
            else:
                floor = c['log_floor'][i]
                low, high = float(c['low'][i]), float(c['high'][i])
                atom = bool(c['is_atom'][i])
            row.update(value=float(c['value'][i]), low=low, high=high, value_on_atom=atom,
                       actor_mean=float(x_a[i, 0]), actor_sigma=float(torch.maximum(x_a[i, 1].detach(), floor).exp()),
                       reference_mean=float(x_r[i, 0]), reference_sigma=float(torch.maximum(x_r[i, 1], floor).exp()),
                       reference_sigma_at_floor=bool(x_r[i, 1] <= floor))
        rows.append(row)
    return {'heads': stats, 'top': rows}


def penalty_per_trace(terms, penalty):
    """(p, pathwise): the detached per-trace quantity an arm puts inside q, and
    the differentiable exact-KL sum it adds to the loss (None for sampled arms)."""
    if penalty == 'sampled':
        return (terms['actor_whole'] - terms['penalty_reference_whole']).detach(), None
    if penalty == 'clip':
        return terms['clipped'], None
    if penalty in ('exact', 'latent'):
        return terms['sampled_rest'], terms['exact_kl']
    if penalty == 'exact_cross':
        return terms['sampled_rest'] + terms['exact_kl'].detach(), terms['exact_kl']
    raise ValueError('unknown penalty %r' % (penalty,))


def penalized_root_parts(terms, utility, *, beta, penalty):
    """Unnormalized root numerator of one microbatch split into its reward part
    and its penalty part (their sum is the numerator). utility [G, 4]; the
    first 4G records of ``terms`` are the roots in group order.

    sampled:  -(sum over roots) (q - leave-one-out(q)) log pi  with q = U - beta p, p = d
              (exactly microbatch_loss; with a reference floor p is d against the floored reference)
    clip:     the same with p = sum of clipped per-decision log-ratios
    exact:    p = the sampled log-ratio of the decisions left sampled only, plus the
              differentiable penalty beta * sum of exact per-decision KLs
    exact_cross: as exact, with the detached exact KL sum also inside p
    latent:   as exact, with the latent-draw upper bound (kl.latent) in place of the exact KL
    """
    G = utility.shape[0]
    actor = terms['actor_whole'][:4 * G].view(G, 4)
    # EXPERIMENTAL reward cap: the reward part scores the reward-weighted sum; the penalty part does not
    rewarded = terms['actor_reward_whole'][:4 * G].view(G, 4) if 'actor_reward_whole' in terms else actor
    p, pathwise = penalty_per_trace(terms, penalty)
    p = p[:4 * G].view(G, 4)

    def centred(x):
        return x - (x.sum(dim=1, keepdim=True) - x) / 3
    a_u = centred(utility.detach()).detach()
    a_p = (-beta * centred(p)).detach()
    reward = -(a_u * rewarded).sum()
    penalty_part = -(a_p * actor).sum()
    if pathwise is not None:
        penalty_part = penalty_part + beta * pathwise[:4 * G].sum()
    return reward, penalty_part, {'p': p, 'advantage_reward': a_u, 'advantage_penalty': a_p}


def penalized_repair_parts(terms, repair_utility, initial_utility, *, beta, penalty):
    """The conditional repair numerator of a repair cohort, split the same way:
    -(sum) (raw - beta p) log pi (+ beta * exact KL sum for the exact arms)."""
    actor = terms['actor_whole']
    p, pathwise = penalty_per_trace(terms, penalty)
    raw = (repair_utility - initial_utility).detach()
    reward = -(raw * terms.get('actor_reward_whole', actor)).sum()
    penalty_part = (beta * p.detach() * actor).sum()
    if pathwise is not None:
        penalty_part = penalty_part + beta * pathwise.sum()
    return reward, penalty_part, {'p': p, 'raw_improvement': raw}


def injected_reward_term(terms, coefficient):
    """EXPERIMENTAL (stress test): the reward part a fixed teacher-forced edit would add to the
    root numerator if it had been sampled with reward coefficient ``coefficient`` (its utility
    minus the leave-one-out mean of its three siblings): -(coefficient) x its log-probability,
    through the same reward-weighted sum a sampled edit uses. No penalty part: the edit is scored
    once, at one update."""
    whole = terms.get('actor_reward_whole', terms['actor_whole'])
    return -(coefficient * whole).sum(), whole.detach()


def attribution_summary(parts, head_names, operation_names, *, heads=12, decisions=10):
    """One update's attribution: the heads carrying most of sum |d| and the largest single decisions."""
    import numpy as np
    from .records import KINDS
    if not parts:
        return {}
    n = max(len(p['heads']['sum']) for p in parts)
    total = {k: np.zeros(n) for k in ('sum', 'abs', 'max', 'events')}
    kind = np.full(n, -1, np.int64)
    for p in parts:
        h = p['heads']
        m = len(h['sum'])
        total['sum'][:m] += h['sum']; total['abs'][:m] += h['abs']; total['events'][:m] += h['events']
        total['max'][:m] = np.maximum(total['max'][:m], h['max'])
        kind[:m] = np.where(h['kind'] >= 0, h['kind'], kind[:m])
    whole = float(total['abs'].sum())
    rows = []
    for i in np.argsort(-total['abs'])[:heads].tolist():
        if total['events'][i] == 0:
            continue
        rows.append({'head': head_names[i], 'kind': KINDS[kind[i]] if kind[i] >= 0 else None,
                     'decisions': int(total['events'][i]), 'sum_d': float(total['sum'][i]),
                     'sum_abs_d': float(total['abs'][i]), 'max_abs_d': float(total['max'][i]),
                     'share_of_abs_d': float(total['abs'][i] / whole) if whole else None})
    top = sorted((row for p in parts for row in p['top']), key=lambda r: -abs(r['d']))[:decisions]
    top = [dict(row, head=head_names[row['head']], operation=operation_names[row['operation']],
                kind=KINDS[row['kind']]) for row in top]
    return {'sum_abs_d_all_decisions': whole, 'by_head': rows, 'top_decisions': top}


def probe_stats(parts, heads, *, amounts_width=None):
    """EXPERIMENTAL probe (brush-mask test): how far the actor's laws have moved from the frozen
    reference's on FIXED teacher-forced batches, whether or not such decisions were sampled in
    the update.

    parts: [(actor bank, reference bank, batch)] with batch = ``prepare(kl_atoms=True, labels=True)``.
    heads: {label: head indices} of censored-normal slider heads to report (dab point, dab radius).
    Per label and for all of them together ('all'):
      decisions                     how many
      centre_outside_range_share    the law's centre (after the centre bound, if one is set) is
                                    below the slider's low or above its high limit
      raw_centre_outside_range_share  the same for the head output before any bound
      reference_centre_outside_range_share  the frozen reference's law centre, same decisions
      distance_sigma_*              |actor centre - reference centre| in reference sigmas
      distance_unnarrowed_sigma_*   only with amounts_width (the reference is a narrowed copy whose
                                    sigma is that width times the SFT editor's): the same distance in
                                    sigmas of the unnarrowed editor (proposal section 4.3: "the probes
                                    of November stated in units of the unnarrowed editor"). The
                                    November limits (2 sigmas) are in these units
      limit_probability_mean        the actor's probability of landing on a range limit
      exact_kl_per_decision_mean    exact KL(actor || reference) of these decisions
    And per probe trace: the exact KL summed over every decision with a closed form
    (``exact_kl_per_trace``), over the reported heads only (``exact_kl_heads_per_trace``), and the
    trace's exact KL divided by its number of such decisions (``exact_kl_per_decision_of_trace``).
    """
    import numpy as np
    from . import kl as kl_module, laws
    from .batch import K_CNORM, K_UNIF
    as_np = lambda v: v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    chosen = np.asarray(sorted(h for hs in heads.values() for h in hs), np.int64)
    columns = {k: [] for k in ('head', 'outside', 'raw_outside', 'reference_outside', 'distance', 'limit', 'kl')}
    per_trace, per_trace_heads, per_trace_decisions = [], [], []
    with torch.no_grad():
        for actor_bank, reference_bank, batch in parts:
            head_of = as_np(batch['census_host']['head'])
            B = batch['records']
            device = actor_bank.device
            trace_kl = torch.zeros(B, dtype=torch.float64, device=device)
            heads_kl = torch.zeros(B, dtype=torch.float64, device=device)
            trace_n = torch.zeros(B, dtype=torch.float64, device=device)
            for c in batch['bank']['kinds']:
                kind = c['kind']
                if kind == K_UNIF:
                    continue
                index = c['index']
                x_a = actor_bank.index_select(0, index.reshape(-1)).view(index.shape).double()
                x_r = reference_bank.index_select(0, index.reshape(-1)).view(index.shape).double()
                if 'pad' in c:
                    x_a = torch.where(c['pad'], c['pad_value'], x_a)
                    x_r = torch.where(c['pad'], c['pad_value'], x_r)
                value = kl_module.exact(kind, x_a, x_r, c, c)
                if value is None:
                    continue
                trace_kl.index_add_(0, c['record'], value)
                trace_n.index_add_(0, c['record'], torch.ones_like(value))
                if kind != K_CNORM:
                    continue
                members = as_np(c['members_host'])
                pick = np.flatnonzero(np.isin(head_of[members], chosen))
                if not len(pick):
                    continue
                rows = torch.from_numpy(pick).to(device)
                take = lambda v: v.index_select(0, rows)
                low, high = take(c['low']), take(c['high'])
                floor = take(c['log_floor'])
                xa, xr = take(x_a), take(x_r)
                sigma_a, sigma_r = torch.maximum(xa[:, 1], floor).exp(), torch.maximum(xr[:, 1], floor).exp()
                centre_a = laws.bound_centre(xa[:, 0], sigma_a, low, high)
                centre_r = laws.bound_centre(xr[:, 0], sigma_r, low, high)
                log_w0 = torch.log_softmax(xa[:, 2:], dim=1)[:, 0]
                limit = (log_w0 + torch.special.log_ndtr((low - centre_a) / sigma_a)).exp() \
                    + (log_w0 + torch.special.log_ndtr((centre_a - high) / sigma_a)).exp()
                picked_kl = take(value)
                heads_kl.index_add_(0, take(c['record']), picked_kl)
                columns['head'].append(head_of[members][pick])
                for name, tensor in (('outside', (centre_a < low) | (centre_a > high)),
                                     ('raw_outside', (xa[:, 0] < low) | (xa[:, 0] > high)),
                                     ('reference_outside', (centre_r < low) | (centre_r > high)),
                                     ('distance', (centre_a - centre_r).abs() / sigma_r), ('limit', limit),
                                     ('kl', picked_kl)):
                    columns[name].append(tensor.double().cpu().numpy())
            per_trace.append(trace_kl.cpu().numpy())
            per_trace_heads.append(heads_kl.cpu().numpy())
            per_trace_decisions.append(trace_n.cpu().numpy())
    cols = {k: np.concatenate(v) if v else np.zeros(0) for k, v in columns.items()}

    def summary(mask):
        n = int(mask.sum())
        if not n:
            return {'decisions': 0}
        distance = cols['distance'][mask]
        row = {'decisions': n, 'centre_outside_range_share': float(cols['outside'][mask].mean()),
               'raw_centre_outside_range_share': float(cols['raw_outside'][mask].mean()),
               'reference_centre_outside_range_share': float(cols['reference_outside'][mask].mean()),
               'distance_sigma_mean': float(distance.mean()), 'distance_sigma_median': float(np.median(distance)),
               'distance_sigma_p99': float(np.percentile(distance, 99)), 'distance_sigma_max': float(distance.max()),
               'limit_probability_mean': float(cols['limit'][mask].mean()),
               'exact_kl_per_decision_mean': float(cols['kl'][mask].mean())}
        if amounts_width is not None:
            row.update(distance_unnarrowed_sigma_mean=float(distance.mean()) * amounts_width,
                       distance_unnarrowed_sigma_max=float(distance.max()) * amounts_width)
        return row
    out = {'traces': int(sum(len(v) for v in per_trace)), 'all': summary(np.ones(len(cols['head']), bool))}
    for label, hs in heads.items():
        out[label] = summary(np.isin(cols['head'], np.asarray(sorted(hs), np.int64)))
    for name, values in (('exact_kl_per_trace', per_trace), ('exact_kl_heads_per_trace', per_trace_heads)):
        v = np.concatenate(values) if values else np.zeros(0)
        out[name] = {'mean': float(v.mean()), 'median': float(np.median(v)), 'max': float(v.max())} if len(v) else None
    # the same per decision: each probe trace's exact KL divided by its number of decisions with a closed form
    if per_trace:
        ratio = np.concatenate(per_trace) / np.maximum(np.concatenate(per_trace_decisions), 1.)
        out['exact_kl_per_decision_of_trace'] = {'mean': float(ratio.mean()), 'median': float(np.median(ratio)),
                                                 'max': float(ratio.max()),
                                                 'decisions_per_trace_mean': float(np.concatenate(per_trace_decisions).mean())}
    return out


def tail_stats(x):
    """Mean and tail of a per-trace quantity (numpy in, floats out)."""
    import numpy as np
    x = np.asarray(x, np.float64).reshape(-1)
    if not x.size:
        return None
    a = np.abs(x)
    return {'n': int(x.size), 'mean': float(x.mean()), 'median': float(np.median(x)),
            'p99': float(np.percentile(x, 99)), 'max': float(x.max()), 'min': float(x.min()),
            'abs_mean': float(a.mean()), 'abs_median': float(np.median(a)),
            'abs_p99': float(np.percentile(a, 99)), 'abs_max': float(a.max())}


def kl_summary(d_trace, events, d_kind, n_kind, utilities, *, beta):
    """Per-update statistics of d = log pi_theta - log pi_ref over root traces.

    d_trace [N], events [N] scored decisions per trace, d_kind/n_kind [N, K]
    (log-prob sums / event counts by law kind), utilities [N/4, 4] (group order).
    """
    import numpy as np
    from .records import KINDS

    def stats(x):
        x = np.asarray(x, np.float64)
        if not x.size:
            return None
        return {'mean': float(x.mean()), 'median': float(np.median(x)), 'p95': float(np.percentile(x, 95)),
                'max': float(x.max()), 'min': float(x.min()), 'abs_median': float(np.median(np.abs(x))),
                'abs_mean': float(np.abs(x).mean())}
    d_trace, events = np.asarray(d_trace, np.float64), np.asarray(events, np.float64)
    u = np.asarray(utilities, np.float64)
    u_dev = np.abs(u - (u.sum(axis=1, keepdims=True) - u) / 3).reshape(-1)
    out = {'traces': int(d_trace.size), 'per_trace': stats(d_trace),
           'per_decision': stats(d_trace / np.maximum(events, 1)),
           'decisions_per_trace': float(events.mean()) if events.size else None,
           'mean_utility': float(u.mean()) if u.size else None,
           'beta_abs_d': stats(beta * np.abs(d_trace)), 'abs_u_minus_loo_baseline': stats(u_dev),
           'beta_abs_d_over_abs_u_dev_median': float(np.median(beta * np.abs(d_trace))
                                                     / max(np.median(u_dev), 1e-12)) if u.size else None,
           'by_kind': {}}
    d_kind, n_kind = np.asarray(d_kind, np.float64), np.asarray(n_kind, np.float64)
    for k, name in enumerate(KINDS):
        present = n_kind[:, k] > 0
        if present.any():
            out['by_kind'][name] = {'traces_with_kind': int(present.sum()),
                                    'events_per_trace': float(n_kind[present, k].mean()),
                                    'per_trace': stats(d_kind[present, k]),
                                    'per_decision': stats(d_kind[present, k] / n_kind[present, k])}
    continuous = [KINDS.index(n) for n in ('censored_normal', 'conditional_censored_normal', 'luminance')
                  if n in KINDS]
    discrete = [k for k in range(len(KINDS)) if k not in continuous]
    for label, ks in (('continuous', continuous), ('discrete', discrete)):
        dk, nk = d_kind[:, ks].sum(axis=1), n_kind[:, ks].sum(axis=1)
        out[label] = {'per_trace': stats(dk), 'per_decision': stats(dk[nk > 0] / nk[nk > 0]),
                      'events_per_trace': float(nk.mean())}
    return out
