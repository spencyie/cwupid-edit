"""RL checkpoints: the trainer's atomic layout (checkpoint.py) plus the RL plan.

``update_NNNNNN/{backbone.pt, decoder.pt, optimizer.pt, STATE.json}`` written
to ``.tmp`` and renamed. The optimizer is the RL optimizer only (its own FP32
masters and moments; SFT and assessment keep theirs). STATE.json also carries
the plan position (the records of an update are a function of its index: rl.PassPlan /
rl.CyclePlan, with the visit-order seed and the visit files when a run has them, so a
checkpoint is refused by a run that would visit other records or in another order).
Sampling streams are a function of (seed, update)
(Sampler.reseed), so no generator state is stored. The frozen reference is
not stored: it is the SFT policy the run started from, named in ``reference``
and rebuilt from it before the checkpoint is loaded.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import checkpoint

# shuffle_seed, request_visits, beta_by_width: absent (None) in every checkpoint written before
# they existed and in every run that does not use them, so those still resume unchanged.
RL_KEYS = ('groups', 'beta', 'seed', 'repairs', 'reference', 'shuffle_seed', 'request_visits', 'beta_by_width',
           'no_repeat_photo')
latest = checkpoint.latest


def run_info(*, records, groups, adaptation, backbone_lr, decoder_lr, rank, beta, seed, repairs, reference,
             passes=None, shuffle_seed=None, request_visits=None, beta_by_width=None, no_repeat_photo=None):
    """passes: the corpus plan's pass count, None for a cycling timing run; a
    checkpoint of one kind of plan is refused by the other. shuffle_seed (the visit order),
    request_visits (the bound visit generation: its file hashes, the kinds kept and the visit
    count) and beta_by_width (the widths the penalty is scaled by) enter the identity only
    when the run uses them."""
    info = {'records': records, 'passes': passes, 'batch': groups, 'stage': 'rl', 'adaptation': adaptation,
            'backbone_lr': backbone_lr, 'decoder_lr': decoder_lr, 'rank': rank, 'groups': groups, 'beta': beta,
            'seed': seed, 'repairs': repairs, 'reference': reference}
    # no_repeat_photo: the visit order is another one with it (rl.NoRepeatPlan); only True is recorded
    for key, value in (('shuffle_seed', shuffle_seed), ('request_visits', request_visits),
                       ('beta_by_width', beta_by_width), ('no_repeat_photo', no_repeat_photo or None)):
        if value is not None:
            info[key] = value
    return info


def save(root, *, update, cursor, backbone, decoder, optimizer, info, keep=2):
    return checkpoint.save(root, update=update, backbone=backbone, decoder=decoder, optimizer=optimizer,
                           info={**info, 'cursor': cursor}, keep=keep)


# The settings a resumed run may be told to change (rl_train --resume-changed): the pull strength only.
# Everything else in RL_KEYS says which data, order and reference the run is, and stays refused.
CHANGEABLE = ('beta',)


def load(path, *, backbone, decoder, optimizer, info, device, changed=()):
    """Restore into live objects; returns (next update index, stored plan position).

    changed: names of CHANGEABLE settings the caller says it changes on purpose. Each must really differ from
    the checkpoint (a change that is named and not made is refused, so the option cannot be left on by habit);
    ``changes(path, info, changed)`` reports them."""
    state = json.loads((Path(path) / 'STATE.json').read_text())
    changes(state, info, changed)
    for key in RL_KEYS:
        if key not in changed and state.get(key) != info.get(key):
            raise ValueError('checkpoint belongs to a different RL run: %s %r != %r'
                             % (key, state.get(key), info.get(key)))
    update = checkpoint.load(path, backbone=backbone, decoder=decoder, optimizer=optimizer, info=info, device=device)
    return update, state['cursor']


def changes(state, info, changed=()):
    """{name: [the checkpoint's value, this run's]} of the settings changed on purpose at a resume."""
    if not isinstance(state, dict):
        state = json.loads((Path(state) / 'STATE.json').read_text())
    unknown = sorted(set(changed) - set(CHANGEABLE))
    if unknown:
        raise ValueError('a resumed run cannot change %s (only %s)' % (', '.join(unknown), ', '.join(CHANGEABLE)))
    same = sorted(key for key in changed if state.get(key) == info.get(key))
    if same:
        raise ValueError('--resume-changed names %s, which this run does not change' % ', '.join(same))
    return {key: [state.get(key), info.get(key)] for key in changed}
