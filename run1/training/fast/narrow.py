"""Narrowed start policy: a rescaled copy of an editor's weights.

RL starts from a narrowed copy of the six-pass SFT editor, and the frozen
reference is that same copy (adopted proposal of 25 Nov 2026,
research/jarvisevo_successor/RL_PROPOSAL_DRAFT_20261125.md section 4.3; plan of
record item rl.start_narrowed: "built as a rescaled copy of its own weights,
which is also the frozen reference"). This module writes the copy. It changes
ONLY the action decoder's output layers (``output_heads.<i>.weight/.bias``); the
backbone and every other decoder tensor are carried over unchanged, so the
sampler, the scorer and every exactness check run on the copy as they are.

Head groups and what "width w" means for each (0 < w <= 1; 1 changes nothing):

  amounts  every numeric value: tool sliders, mask geometry (linear, radial,
           colour, brush dab numbers, the luminance range), the parametric
           curve's four region amounts and its three split positions. The
           value is drawn from a normal with a centre and a sigma, then limited
           to the slider's range. Width w makes sigma w times as large and
           leaves the centre alone.
  choices  every yes/no and pick-one decision: whether a tool is used, which of
           its settings are set, how many masks, mask kinds and modes, counts,
           the look, the HSL colour set, the brush-dab optional fields, and,
           inside each slider that has a default, the weight between "leave it
           at the default" and "set a value". Width w raises every probability
           to the power 1/w and renormalises (logits divided by w). A choice
           made 10% of the time is made 1.2% of the time at w = 0.5.
  curve    the shape of a point curve: which of the 256 x positions carry a
           point (``coverage_curve_x``: this fixes both how many points and
           where) and each point's y value (``coverage_curve_y``, the ordered
           y chain). Width w raises the probability of every whole set of
           positions, and of every y value given the one before, to the power
           1/w and renormalises.

How the copy does it. Every output layer is linear with a bias (SharedDecoder
``output_heads``), and the laws read its outputs like this
(policy_decoder_v1/core.py HeadSpec.distribution; laws.py; sampler.py):

  normal head       [centre, log sigma, (weight logits: set a value, default...)]
  presence head     [logit]
  categorical head  [one logit per value]
  knot-vector head  [one logit per position]

  amounts  bias of the log-sigma output + ln(w)
  choices, curve    weight rows and biases of the logit outputs divided by w

Dividing logits by w is exact for every law that is a function of its logits:
the yes/no law, pick-one, the ordered y chain (a pick-one over the values from
the previous y upward), the weights inside a slider, and the knot-vector law,
whose probability of a set of positions is proportional to exp(sum of the
chosen positions' logits) among the sets with an allowed number of points
(laws.cardinality), so dividing by w gives exactly that law to the power 1/w.

WHERE IT IS NOT EXACT
  1. The sigma floor. sigma = exp(max(log sigma output, log(0.001 x range)))
     (laws._scale; sampler.sample_normal_rows; the luminance law floors at 0.001
     of [0, 1] and of [previous, 1]). A decision whose original log-sigma output
     is less than ln(1/w) above its floor cannot be narrowed all the way: the
     copy's sigma stops at the floor. ``floor_census`` counts these decisions
     on any scored batch; the trainer reports the count for its fixed records
     and for every update's sampled edits.
  2. Stored precision. The real decoder is stored in bfloat16 (about 3
     significant digits). The rescaled rows are rounded to it, so the copy's
     logits and log-sigmas equal the exact narrowed ones only to that rounding.
     ``narrow_state`` measures it (``rounding`` in NARROWING.json). In float64
     (the CPU tests) the copy equals the narrowed law to rounding error ~1e-15.
     The copy is still one consistent policy: the actor starts as it and the
     frozen reference is it, bit for bit.
  3. The fixed uniform law (the grain seed) has no weights and is unchanged.

HOW THIS DIFFERS FROM ``rl_train --sample-noise`` (the preview option of 25 Nov).
``--sample-noise`` changed only how values were DRAWN, left the weights and
therefore every log-probability at full width, and was allowed only in a scan
with no learning. This copy changes the policy itself, so sampling at the normal
setting (sampler.NOISE = 1.0) draws from the narrowed law and the scorer's
log-probabilities are that law's. With one width for all three groups the two
give the same law for yes/no, pick-one, y-chain and slider draws (away from the
sigma floor). They differ in three places:
  - parametric curve split positions: drawn on the host from the raw head
    outputs (sampler.StageResult.split); --sample-noise did not scale them, the
    copy narrows them;
  - brush dab optional fields: drawn on the host (StageResult.categorical for
    the dab law); --sample-noise did not scale them, the copy narrows them;
  - the knot vector: --sample-noise divided each position's yes/no log-odds by
    the noise one position at a time, with the count limits computed from the
    unscaled logits (sampler.sample_cardinality). That is not the full-width
    law to any power. The copy divides the logits themselves, which gives the
    whole-set law to the power 1/w.
And --sample-noise had one scale for everything; the copy takes one width per
group.

Tool (no model and no GPU needed; reads and writes the decoder's weights only):

  python -m training.fast.narrow --source SFT_EXPORT --meta records/META.pkl \
      --out NARROWED --amounts 0.5 --choices 1.0 --curve 0.5

SFT_EXPORT is a ``checkpoint.save_final`` folder (backbone.pt, decoder.pt,
STATE.json). NARROWED gets the same three files (backbone.pt hard-linked or
copied unchanged) plus NARROWING.json; pass it to ``rl_train --init-policy``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
from pathlib import Path

SCHEMA = 'narrowed-policy/1'
RECORD = 'NARROWING.json'
GROUPS = ('amounts', 'choices', 'curve')
AMOUNTS, CHOICES, CURVE = range(len(GROUPS))
# The two heads of a point curve's shape (engine.Tables: 'coverage_curve_x' is the knot vector of
# each channel's x positions, 'coverage_curve_y' the ordered y chain, law LAW_CURVE_Y).
CURVE_HEADS = ('coverage_curve_x', 'coverage_curve_y')


def _field(head, name, default=None):
    return head.get(name, default) if isinstance(head, dict) else getattr(head, name, default)


def output_width(head):
    """HeadSpec.output_width (policy_decoder_v1/core.py), for a HeadSpec or its META.pkl dict."""
    kind = _field(head, 'kind')
    defaults = tuple(_field(head, 'defaults', ()) or ())
    if kind == 'presence':
        return 1
    if kind == 'categorical':
        return len(_field(head, 'values', ()))
    if kind == 'normal':
        return 2 + (1 + len(set(defaults)) if defaults else 0)
    if kind == 'knot_vector':
        return int(_field(head, 'size', 0))
    if kind == 'uniform_integer':
        return 0
    raise ValueError('unknown head kind %r' % (kind,))


def head_parts(head):
    """The rescaled output rows of one head: [(group, 'shift' | 'scale', first row, end row)].

    shift: the bias of that row gets + ln(width) (the log-sigma output of a normal head).
    scale: the weight rows and biases are divided by the width (logits).
    """
    kind, name, width = _field(head, 'kind'), _field(head, 'name'), output_width(head)
    if kind == 'uniform_integer' or width == 0:
        return []
    if kind == 'normal':
        parts = [('amounts', 'shift', 1, 2)]
        if width > 2:
            parts.append(('choices', 'scale', 2, width))
        return parts
    return [('curve' if name in CURVE_HEADS else 'choices', 'scale', 0, width)]


def check_widths(widths):
    """{'amounts': w, 'choices': w, 'curve': w} with every width in (0, 1]."""
    if not isinstance(widths, dict) or sorted(widths) != sorted(GROUPS):
        raise ValueError('one width for each of %s required, found %r' % (', '.join(GROUPS), widths))
    out = {}
    for group in GROUPS:
        w = float(widths[group])
        if not (math.isfinite(w) and 0. < w <= 1.):
            raise ValueError('width of %s must be in (0, 1], found %r' % (group, widths[group]))
        out[group] = w
    return out


class HeadGroups:
    """Which group each decision of each head belongs to (host arrays by head index).

    main[h]       group of the head's decision: amounts for a normal head, else choices or curve
                  (-1 for a head without outputs)
    has_atoms[h]  a normal head with a default: its decision also holds a choices draw (default or set)
    """

    def __init__(self, heads):
        import numpy as np
        self.names = [_field(h, 'name') for h in heads]
        self.parts = [head_parts(h) for h in heads]
        self.main = np.full(len(heads), -1, np.int64)
        self.has_atoms = np.zeros(len(heads), bool)
        for i, (head, parts) in enumerate(zip(heads, self.parts)):
            if not parts:
                continue
            self.main[i] = GROUPS.index(parts[0][0])
            self.has_atoms[i] = _field(head, 'kind') == 'normal' and len(parts) > 1

    def table(self):
        """Per head: its name and the group of every rescaled output row range."""
        return [{'head': name, 'parts': [{'group': g, 'change': op, 'rows': [a, b]} for g, op, a, b in parts]}
                for name, parts in zip(self.names, self.parts)]


def transform_outputs(x, parts, widths):
    """The narrowed law's head outputs from the original's: x [..., W] (a head's raw outputs, or
    the columns a law reads in that order) -> a new tensor. This is the definition the copy must
    reproduce; the tests compare the copy's outputs and probabilities against it."""
    out = x.clone()
    for group, op, a, b in parts:
        w = widths[group]
        if op == 'shift':
            out[..., a:b] = x[..., a:b] + math.log(w)
        else:
            out[..., a:b] = x[..., a:b] / w
    return out


def _narrow_layer(weight, bias, parts, widths):
    """(new weight, new bias, rounding) of one output layer, computed in float64 and stored in
    the layer's own dtype."""
    import torch
    w64, b64 = weight.detach().double().clone(), bias.detach().double().clone()
    for group, op, a, b in parts:
        w = widths[group]
        if op == 'shift':
            b64[a:b] += math.log(w)
        else:
            w64[a:b] /= w
            b64[a:b] /= w
    new_w, new_b = w64.to(weight.dtype), b64.to(bias.dtype)
    rounding = {'scale_relative': 0., 'shift_nats': 0.}
    for group, op, a, b in parts:
        if a == b:
            continue
        if op == 'shift':
            rounding['shift_nats'] = max(rounding['shift_nats'], float((new_b[a:b].double() - b64[a:b]).abs().max()))
        else:
            exact = torch.cat((w64[a:b].reshape(-1), b64[a:b].reshape(-1)))
            stored = torch.cat((new_w[a:b].double().reshape(-1), new_b[a:b].double().reshape(-1)))
            size = float(exact.abs().max())
            if size > 0.:
                rounding['scale_relative'] = max(rounding['scale_relative'], float((stored - exact).abs().max()) / size)
    return new_w, new_b, rounding


def narrow_state(state, heads, widths):
    """A decoder state_dict with its output layers rescaled -> (new state_dict, report).

    Only ``output_heads.<i>.weight`` / ``.bias`` change; every other entry is the same tensor.
    report['rounding']: the largest difference between the stored rows and the exact rescaled
    ones (relative to the largest entry of a logit block; in nats for a log-sigma bias, which
    is the relative error of sigma).
    """
    widths = check_widths(widths)
    out = dict(state)
    worst = {'scale_relative': 0., 'shift_nats': 0.}
    changed = 0
    for i, head in enumerate(heads):
        parts = head_parts(head)
        wkey, bkey = 'output_heads.%d.weight' % i, 'output_heads.%d.bias' % i
        if output_width(head) == 0 and wkey not in state and bkey not in state:
            continue                    # a head without outputs (the fixed uniform law) has no layer
        if wkey not in state or bkey not in state:
            raise ValueError('decoder weights have no output layer %d (%s)' % (i, _field(head, 'name')))
        if state[wkey].shape[0] != output_width(head) or state[bkey].shape[0] != output_width(head):
            raise ValueError('output layer %d (%s) has %d rows; its head specification says %d: the head list '
                             'does not describe these weights'
                             % (i, _field(head, 'name'), state[wkey].shape[0], output_width(head)))
        if not parts or all(widths[g] == 1. for g, _, _, _ in parts):
            continue
        out[wkey], out[bkey], rounding = _narrow_layer(state[wkey], state[bkey], parts, widths)
        worst = {k: max(worst[k], rounding[k]) for k in worst}
        changed += 1
    extra = [k for k in state if k.startswith('output_heads.')
             and int(k.split('.')[1]) >= len(heads)]
    if extra:
        raise ValueError('decoder weights hold %d output tensors beyond the %d heads listed' % (len(extra), len(heads)))
    return out, {'widths': widths, 'heads': len(heads), 'layers_changed': changed,
                 'rounding': {'logit_rows_largest_relative_error': worst['scale_relative'],
                              'log_sigma_bias_largest_error_nats': worst['shift_nats']}}


def narrow_decoder(decoder, widths):
    """A deep copy of a live SharedDecoder with its output layers rescaled -> (copy, report)."""
    import copy
    twin = copy.deepcopy(decoder)
    state, report = narrow_state(decoder.state_dict(), list(decoder.config.heads), widths)
    twin.load_state_dict(state)
    return twin, report


# ---------------------------------------------------------------- scored batches (trainer, tests)

def _np(value):
    import numpy as np
    import torch
    return value.numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def decision_heads(batch, entry):
    """Head index of every decision of one bank kind entry (the batch must carry host labels:
    ``rl.prepare(labels=True)`` or any option that needs them)."""
    if 'census_host' not in batch or 'members_host' not in entry:
        raise ValueError('per-decision head labels are missing: prepare the batch with labels')
    return _np(batch['census_host']['head'])[_np(entry['members_host'])]


def entry_outputs(bank, entry):
    """The head outputs one bank kind entry reads, [decisions, columns] in float64 (padded
    columns replaced as the laws see them)."""
    import torch
    index = entry['index']
    x = bank.index_select(0, index.reshape(-1)).view(index.shape).double()
    if 'pad' in entry:
        x = torch.where(entry['pad'], entry['pad_value'], x)
    return x


def slider_floor(entry):
    """log of the sigma floor of every decision of a slider entry (laws._scale / laws.luminance)."""
    import torch
    from .batch import K_LUM
    if entry['kind'] == K_LUM:
        return torch.maximum(entry['log_floor_base'], entry['log_floor'])
    return entry['log_floor']


def within_reach_of_floor(bank, entry, *, amounts_width, narrowed):
    """Per decision of a slider entry: True when the sigma floor stops the narrowing short (see
    ``floor_census`` for the two ways of asking)."""
    margin = 0. if narrowed else math.log(1. / float(amounts_width))
    return entry_outputs(bank, entry)[:, 1] < slider_floor(entry) + margin


def floor_census(parts, *, amounts_width, narrowed):
    """How many slider decisions cannot be narrowed all the way because of the sigma floor.

    parts: [(bank, batch)] head outputs over scored batches. narrowed=False: the banks are the
    ORIGINAL policy's; a decision counts when its log-sigma output is less than ln(1/width)
    above its floor. narrowed=True: the banks are the narrowed copy's (its log-sigma outputs
    already carry + ln(width)); the same decisions are those whose output is below the floor.
    Returns {'slider_decisions', 'within_reach_of_floor', 'share', 'margin_nats'}.
    """
    import torch
    from .batch import K_CCNORM, K_CNORM, K_LUM
    total = hit = 0
    with torch.no_grad():
        for bank, batch in parts:
            for entry in batch['bank']['kinds']:
                if entry['kind'] not in (K_CNORM, K_CCNORM, K_LUM):
                    continue
                reach = within_reach_of_floor(bank, entry, amounts_width=amounts_width, narrowed=narrowed)
                total += int(reach.numel())
                hit += int(reach.sum())
    return {'slider_decisions': total, 'within_reach_of_floor': hit, 'share': hit / total if total else None,
            'margin_nats': math.log(1. / float(amounts_width))}


def penalty_weights(batch, groups, widths):
    """Per bank kind entry, the weight width^2 of every decision in the latent penalty
    (proposal section 4.3: "beta is carried across widths as beta times the width squared for
    the narrowed decisions ... Decisions that are not narrowed keep their own beta").

    Returns one dict per entry with host arrays or None (None = every weight is 1):
      penalty  the decision's closed-form penalty term: amounts^2 for a slider's normal draw,
               the split positions and the luminance range; choices^2 or curve^2 for a yes/no
               or pick-one decision
      atoms    a slider: choices^2 on its "default or set" draw (given whenever the slider's two
               draws have different weights, so the amounts weight never falls on it)
      rest     the knot vector, whose penalty is its sampled log-ratio: curve^2
               (``coverage_curve_x``) or choices^2 (the HSL colour set)
    """
    import numpy as np
    from .batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM
    squares = np.asarray([check_widths(widths)[g] ** 2 for g in GROUPS], np.float64)
    out = []
    for entry in batch['bank']['kinds']:
        kind = entry['kind']
        row = {'penalty': None, 'atoms': None, 'rest': None}
        if kind in (K_BERN, K_CAT, K_CARD, K_CNORM, K_CCNORM, K_LUM):
            heads = decision_heads(batch, entry)
            main = groups.main[heads]
            if (main < 0).any():
                raise ValueError('a scored decision belongs to a head without outputs')
            weight = squares[main]
            if kind == K_CARD:
                row['rest'] = weight if (weight != 1.).any() else None
            else:
                row['penalty'] = weight if (weight != 1.).any() else None
                if kind == K_CNORM and (row['penalty'] is not None or squares[CHOICES] != 1.):
                    # the "default or set" draw is a choices decision: it never takes the amounts weight
                    row['atoms'] = np.full(len(heads), squares[CHOICES])
        out.append(row)
    return out


class WidthStats:
    """How wide the actor is against the reference, by head group, accumulated over scored
    batches (``add`` once per batch, ``result`` at the end).

    The ratio is the width the narrowing tool would need to turn the reference into the actor,
    so 1.0 = unchanged and 0.8 = the actor has narrowed to 0.8 of the reference:
      amounts  geometric mean over slider decisions of the actor's sigma / the reference's sigma
               (both after the sigma floor); also the smallest and the largest single ratio, and
               how many of the reference's sigmas sit on their floor (for a narrowed reference:
               the decisions ``floor_census`` counts)
      choices  sum |r|^2 / sum <a, r> over yes/no, pick-one, HSL-set and "default or set"
               decisions, where r and a are the reference's and the actor's logits of a decision
               (pick-one logits centred over the decision's allowed values). If the actor's
               logits were the reference's divided by s, this is exactly s.
      curve    the same over the point-curve position logits and the y-chain logits.
    A group with no decision, or whose actor logits no longer point the reference's way
    (sum <a, r> <= 0), reports ratio None.
    """

    def __init__(self, groups):
        self.groups = groups
        self._sliders = []           # per slider entry: device tensor [sum, min, max, count, on floor] of ln ratios
        self._logits = []            # per logit entry: device tensor [3, groups]: sum |r|^2, sum <a, r>, decisions

    def _project(self, x_a, x_r, support, centre, group_of):
        """Queue sum |r|^2 and sum <a, r> of these decisions for their groups (no host read here)."""
        import torch
        if support is not None:
            x_a, x_r = torch.where(support, x_a, 0.), torch.where(support, x_r, 0.)
            if centre:
                n = support.sum(dim=1, keepdim=True).clamp(min=1)
                x_a = torch.where(support, x_a - x_a.sum(dim=1, keepdim=True) / n, 0.)
                x_r = torch.where(support, x_r - x_r.sum(dim=1, keepdim=True) / n, 0.)
        rows = torch.stack(((x_r * x_r).sum(dim=1), (x_a * x_r).sum(dim=1), torch.ones_like(x_r[:, 0])))
        index = torch.from_numpy(group_of).to(rows.device, non_blocking=True)
        self._logits.append(rows.new_zeros(3, len(GROUPS)).index_add_(1, index, rows))

    def add(self, actor_bank, reference_bank, batch):
        """One scored batch (prepared with host labels) under both policies' head outputs. Nothing
        is read back to the host here, so it can sit inside the learning pass; ``result`` reads once."""
        import numpy as np
        import torch
        from .batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM
        groups = self.groups
        with torch.no_grad():
            for entry in batch['bank']['kinds']:
                kind = entry['kind']
                if kind not in (K_BERN, K_CAT, K_CARD, K_CNORM, K_CCNORM, K_LUM):
                    continue
                heads = decision_heads(batch, entry)
                if not len(heads):
                    continue
                x_a, x_r = entry_outputs(actor_bank, entry), entry_outputs(reference_bank, entry)
                if kind in (K_CNORM, K_CCNORM, K_LUM):
                    floor = slider_floor(entry)
                    delta = torch.maximum(x_a[:, 1], floor) - torch.maximum(x_r[:, 1], floor)
                    self._sliders.append(torch.stack((delta.sum(), delta.min(), delta.max(),
                                                      delta.new_tensor(float(delta.numel())),
                                                      (x_r[:, 1] < floor).sum().to(delta.dtype))))
                    if kind != K_LUM and x_a.shape[1] > 2:
                        atoms = np.flatnonzero(groups.has_atoms[heads])
                        if len(atoms):
                            rows = torch.from_numpy(atoms).to(x_a.device, non_blocking=True)
                            a, r = x_a.index_select(0, rows)[:, 2:], x_r.index_select(0, rows)[:, 2:]
                            self._project(a, r, torch.isfinite(r) & torch.isfinite(a), True,
                                          np.full(len(atoms), CHOICES, np.int64))
                    continue
                group_of = groups.main[heads]
                if kind == K_BERN:
                    self._project(x_a[:, :1], x_r[:, :1], None, False, group_of)
                elif kind == K_CAT:
                    self._project(x_a, x_r, ~entry['pad'], True, group_of)
                else:
                    self._project(x_a, x_r, entry['valid'], False, group_of)
        return self

    def result(self):
        """The ratios so far (one host read of everything added)."""
        import torch
        sliders = torch.stack(self._sliders).cpu().numpy() if self._sliders else None
        logits = torch.stack(self._logits).sum(dim=0).cpu().numpy() if self._logits else None
        out = {}
        for g, name in enumerate(GROUPS):
            if name == 'amounts':
                n = int(sliders[:, 3].sum()) if sliders is not None else 0
                out[name] = {'decisions': n, 'ratio': math.exp(float(sliders[:, 0].sum()) / n) if n else None,
                             'smallest': math.exp(float(sliders[:, 1].min())) if n else None,
                             'largest': math.exp(float(sliders[:, 2].max())) if n else None,
                             'reference_sigma_on_floor': int(sliders[:, 4].sum()) if n else 0}
            else:
                n = int(logits[2, g]) if logits is not None else 0
                rr, ar = (float(logits[0, g]), float(logits[1, g])) if n else (0., 0.)
                out[name] = {'decisions': n, 'ratio': rr / ar if n and ar > 0. else None}
        return out


def width_ratio(parts, groups):
    """``WidthStats`` over [(actor bank, reference bank, batch)]."""
    stats = WidthStats(groups)
    for actor_bank, reference_bank, batch in parts:
        stats.add(actor_bank, reference_bank, batch)
    return stats.result()


def width_alarms(ratios, threshold, where):
    """The groups whose width ratio has fallen below ``threshold`` (proposal section 4.3: "a
    width alarm (RL is rewarded for narrowing further, and the rescaled beta holds width less
    firmly)"). One row per group: where it was measured, the group, its ratio, the threshold."""
    return [{'alarm': 'width', 'where': where, 'group': group, 'ratio': row['ratio'], 'threshold': threshold}
            for group, row in (ratios or {}).items() if row.get('ratio') is not None and row['ratio'] < threshold]


# ---------------------------------------------------------------- the tool

def file_sha256(path):
    from .requests import file_sha256 as digest
    return digest(path)


def read_record(policy_dir):
    """NARROWING.json of a policy folder, or None when the folder is not a narrowed copy."""
    path = Path(policy_dir) / RECORD
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get('schema') != SCHEMA:
        raise ValueError('%s: unknown narrowing record %r' % (path, record.get('schema')))
    record['widths'] = check_widths(record['widths'])
    return record


def write_narrowed(source, out, heads, widths, *, link=True):
    """Write a narrowed copy of the SFT export ``source`` to the new folder ``out``.

    backbone.pt is unchanged (hard-linked when ``link`` and the file system allows it, else
    copied); decoder.pt has its output layers rescaled; STATE.json is the source's plus the
    widths; NARROWING.json records the widths, every head's groups, the hashes of the source
    and of the copy, and the rounding. The source's moments.pt, if any, is NOT carried over:
    Adam's second moments of a rescaled row belong to the unscaled row.
    """
    import torch
    source, out = Path(source), Path(out)
    widths = check_widths(widths)
    for name in ('backbone.pt', 'decoder.pt', 'STATE.json'):
        if not (source / name).exists():
            raise ValueError('%s is not an SFT export (checkpoint.save_final): %s is missing' % (source, name))
    if out.exists():
        raise ValueError('%s exists; write a narrowed copy to a new folder' % out)
    if read_record(source) is not None:
        raise ValueError('%s is already a narrowed copy; narrow the SFT export itself' % source)
    state = torch.load(source / 'decoder.pt', map_location='cpu')
    new_state, report = narrow_state(state, heads, widths)
    tmp = out.with_name(out.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(new_state, tmp / 'decoder.pt')
    linked = False
    if link:
        try:
            os.link(source / 'backbone.pt', tmp / 'backbone.pt')
            linked = True
        except OSError:
            pass
    if not linked:
        shutil.copy2(source / 'backbone.pt', tmp / 'backbone.pt')
    info = json.loads((source / 'STATE.json').read_text())
    (tmp / 'STATE.json').write_text(json.dumps({**info, 'narrowing': widths}, indent=1, sort_keys=True))
    record = {'schema': SCHEMA, **report, 'groups': HeadGroups(heads).table(),
              'source': {'path': str(source), 'decoder_sha256': file_sha256(source / 'decoder.pt'),
                         'backbone_sha256': file_sha256(source / 'backbone.pt'),
                         'state': info, 'moments_not_carried': (source / 'moments.pt').exists()},
              'decoder_sha256': file_sha256(tmp / 'decoder.pt'), 'backbone': 'hard link' if linked else 'copy',
              'not_exact': ['a slider whose log-sigma output is less than ln(1/amounts width) above its sigma '
                            'floor stops at the floor (narrow.floor_census counts them on scored records)',
                            'rescaled rows are stored in the decoder\'s own number format (see rounding)',
                            'the fixed uniform law (grain seed) has no weights and is unchanged']}
    (tmp / RECORD).write_text(json.dumps(record, indent=1, sort_keys=True))
    os.replace(tmp, out)
    return record


def meta_heads(meta_path):
    """The head specifications recorded in a records folder's META.pkl (plain dicts)."""
    meta = pickle.loads(Path(meta_path).read_bytes())
    return list(meta['decoder_config']['heads'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', type=Path, required=True, help='SFT export folder (backbone.pt, decoder.pt, STATE.json)')
    ap.add_argument('--meta', type=Path, required=True, help='META.pkl of the records the editor was trained on '
                                                            '(its decoder_config lists the heads)')
    ap.add_argument('--out', type=Path, required=True, help='new folder for the narrowed copy')
    for group, text in (('amounts', 'numeric values: sigma times this'),
                        ('choices', 'yes/no and pick-one decisions: probabilities to the power 1/this'),
                        ('curve', 'point-curve positions and y chain: probabilities to the power 1/this')):
        ap.add_argument('--' + group, type=float, required=True, help='width in (0, 1]; ' + text)
    ap.add_argument('--copy-backbone', action='store_true', help='copy backbone.pt instead of hard-linking it')
    args = ap.parse_args()
    record = write_narrowed(args.source, args.out, meta_heads(args.meta),
                            {g: getattr(args, g) for g in GROUPS}, link=not args.copy_backbone)
    print(json.dumps({k: record[k] for k in ('widths', 'heads', 'layers_changed', 'rounding', 'decoder_sha256',
                                             'backbone')}, indent=1))


if __name__ == '__main__':
    main()
