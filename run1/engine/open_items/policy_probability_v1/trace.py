"""Same-event actor/reference scoring and stopped-prefix accounting.

Adopted Round 13 §§3,4.2–4.3. Counts are necessary completion bounds; the
complete S/T/G/V schema adapter and final executor checks remain separate.
"""
import copy
import hashlib
from functools import wraps
from pathlib import Path
import torch
from action_units_v2 import digest
from action_units_v2.contract import require_sha, clone
from .distributions import Bernoulli, Categorical, CardinalityBernoulli, UniformInteger, CensoredNormal
from .conditional import ConditionalCensoredNormal, LuminanceCensoring

STAGES = ('S', 'T1', 'T2', 'T3', 'T4', 'G', 'V')
_TYPES = (Bernoulli, Categorical, CardinalityBernoulli, UniformInteger, CensoredNormal, ConditionalCensoredNormal, LuminanceCensoring)
VERSION = 'action-event-trace/20261029-v1'


def code_identity():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('__init__.py', 'distributions.py', 'trace.py', 'losses.py', 'conditional.py')}


def distribution_contract(distribution):
    """Freeze support/measure, allowing actor/reference head parameters to differ."""
    kind = type(distribution)
    if kind is Bernoulli: return {'kind': 'presence_bernoulli', 'values': [False, True]}
    if kind is Categorical: return {'kind': 'categorical', 'values': copy.deepcopy(distribution.values)}
    if kind is CardinalityBernoulli:
        return {'kind': 'conditional_knot_vector', 'slots': len(distribution.logits),
            'minimum': distribution.minimum, 'maximum': distribution.maximum}
    if kind is UniformInteger:
        return {'kind': 'fixed_uniform_integer', 'low': distribution.low, 'high': distribution.high}
    if kind is LuminanceCensoring:
        return {'kind': 'ordered_luminance_censoring', 'previous': distribution.previous,
            'original_domain': [0, 1], 'scale_floor_fraction_of_original_range': .001,
            'measure': 'original-unit Lebesgue density plus actual lower-tie/upper atoms; collapsed support forced',
            'normalized_coordinates': 'original field range, not conditional interval'}
    if kind is ConditionalCensoredNormal:
        return {'kind': 'strict_neighbour_conditioned_measure', 'base': distribution_contract(distribution.base),
            'previous': distribution.previous, 'following': distribution.following}
    if kind is CensoredNormal:
        return {'kind': 'censored_normal_with_default_atoms', 'low': distribution.low, 'high': distribution.high,
            'defaults': distribution.defaults, 'scale_floor_fraction': .001,
            'measure': 'original-unit Lebesgue density plus distinct boundary/default atoms'}
    raise ValueError('unknown probability primitive')


def completion_bound(limits, *, operation_calls, masks, fixed_points, unresolved=(), warp=False):
    """Count mask definitions as calls and a warp as four geometry points.

    operation_calls includes a selected warp call, excludes mask definitions.
    fixed_points excludes the warp; unresolved nodes contribute necessary
    minima (leaf>=1, polygon>=3). Caller must derive nodes from the actual tree.
    """
    if (set(limits) != {'calls', 'points', 'masks'}
            or any(type(v) is not int or v < 0 for v in (*limits.values(), operation_calls, masks, fixed_points))
            or type(warp) is not bool or operation_calls < int(warp)):
        raise ValueError('complete literal nonnegative count/limit packet required')
    unresolved = tuple(unresolved)
    minimal = 0
    for kind in unresolved:
        if kind not in ('leaf', 'polygon'): raise ValueError('unknown unresolved-node lower bound')
        minimal += 3 if kind == 'polygon' else 1
    packet = {'limits': copy.deepcopy(limits), 'operation_calls': operation_calls, 'masks': masks,
        'fixed_points': fixed_points, 'unresolved': list(unresolved), 'warp': warp,
        'minimum_calls': operation_calls+masks, 'minimum_points': fixed_points+minimal+4*int(warp)}
    packet['reason'] = ('minimum_calls' if packet['minimum_calls'] > limits['calls'] else
        'minimum_points' if packet['minimum_points'] > limits['points'] else
        'mask_count' if masks > limits['masks'] else None)
    packet['necessary_count_bounds_fit'] = packet['reason'] is None
    return packet


def _hold_on_error(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        try: return method(self, *args, **kwargs)
        except BaseException:
            # A failed open trace cannot be repaired by resampling/dropping an
            # event. Already stopped/complete traces retain their terminal data.
            if self._status == 'open': self._status = 'held'
            raise
    return guarded


class TraceSession:
    def __init__(self, grammar_sha256, distribution_identity_sha256, *, anchor, replay=None):
        require_sha(grammar_sha256, 'grammar'); require_sha(distribution_identity_sha256, 'distribution')
        if not isinstance(anchor, torch.Tensor) or anchor.ndim != 0 or not bool(torch.isfinite(anchor)):
            raise ValueError('finite scalar graph anchor required')
        self.grammar = grammar_sha256; self.distribution = distribution_identity_sha256
        self._code = code_identity(); self._zero = anchor*0
        self._steps = []; self._terms = []; self._paths = set(); self._last = -1
        self._needs_checkpoint = None; self._status = 'open'; self._source = copy.deepcopy(replay)
        if replay is not None:
            body = {k: v for k, v in replay.items() if k != 'trace_sha256'}
            if (replay.get('trace_sha256') != digest(body) or replay.get('schema') != VERSION
                    or replay.get('grammar_sha256') != grammar_sha256 or replay.get('code_sha256') != self._code
                    or replay.get('status') not in ('complete', 'stopped')):
                raise ValueError('replay trace/code/grammar integrity differs')

    def _open(self):
        if self._status != 'open': raise ValueError('closed/stopped trace cannot consume descendants')
        if code_identity() != self._code: raise ValueError('probability implementation changed during trace')

    def _stage(self, stage):
        if stage not in STAGES: raise ValueError('unknown neural stage')
        index = STAGES.index(stage)
        if index < self._last or index > self._last and self._needs_checkpoint is not None:
            raise ValueError('stage order or required completion checkpoint differs')
        self._last = index

    def _expected(self, kind):
        if self._source is None: return None
        if len(self._steps) >= len(self._source['steps']): raise ValueError('extra replay decision/checkpoint')
        step = self._source['steps'][len(self._steps)]
        if step['kind'] != kind: raise ValueError('replay event/checkpoint order differs')
        return step

    @_hold_on_error
    def decision(self, path, stage, distribution, *, generator=None, observed=None, teacher_forced=False):
        self._open(); self._stage(stage)
        if not isinstance(path, str) or not path or path in self._paths or type(distribution) not in _TYPES:
            raise ValueError('unique event path and exact qualified primitive required')
        expected = self._expected('event')
        if expected is not None:
            if teacher_forced or observed is not None: raise ValueError('replay uses the frozen observation only')
            value = copy.deepcopy(expected['value'])
        elif teacher_forced: value = copy.deepcopy(observed)
        else:
            if observed is not None or generator is None: raise ValueError('explicit generator or teacher-forced source value required')
            value = distribution.sample(generator)
        raw = distribution.log_prob(value); normalized = distribution.log_prob(value, normalized=True)
        if raw.ndim != 0 or not bool(torch.isfinite(raw)) or not bool(torch.isfinite(normalized)):
            raise ValueError('observation has no finite scored support; no clamp/drop/resample')
        step = {'kind': 'event', 'path': path, 'stage': stage, 'value': value, 'scored': not distribution.forced,
            'distribution_contract': distribution_contract(distribution)}
        if expected is not None and digest(step) != digest(expected): raise ValueError('replay event path/stage/support/forced status differs')
        self._paths.add(path); self._steps.append(step)
        if step['scored']:
            self._terms.append((stage, raw, normalized))
        if stage != 'V': self._needs_checkpoint = stage
        return value

    @_hold_on_error
    def checkpoint(self, stage, packet):
        self._open()
        if stage == 'V' or self._last < 0 or STAGES[self._last] != stage:
            raise ValueError('completion checkpoint must follow its actual S/T/G prefix')
        # Recompute rather than trusting externally asserted fit/reason fields.
        computed = completion_bound(packet['limits'], **{k: packet[k]
            for k in ('operation_calls', 'masks', 'fixed_points', 'unresolved', 'warp')})
        if computed != packet: raise ValueError('completion bound packet differs from its counts')
        step = {'kind': 'checkpoint', 'stage': stage, 'packet': copy.deepcopy(packet)}
        expected = self._expected('checkpoint')
        if expected is not None and digest(expected) != digest(step): raise ValueError('actor/reference stopping computation differs')
        self._steps.append(step); self._needs_checkpoint = None
        if not packet['necessary_count_bounds_fit']: self._status = 'stopped'
        return packet['necessary_count_bounds_fit']

    @_hold_on_error
    def finish(self):
        if code_identity() != self._code: raise ValueError('probability implementation changed')
        if self._status == 'open' and self._needs_checkpoint is not None:
            raise ValueError('missing final S/T/G completion checkpoint')
        terminal = 'complete' if self._status == 'open' else self._status
        if terminal not in ('complete', 'stopped'): raise ValueError('invalid trace status')
        body = {'schema': VERSION, 'grammar_sha256': self.grammar, 'code_sha256': self._code,
            'steps': clone(self._steps), 'status': terminal}
        receipt = {**body, 'trace_sha256': digest(body)}
        if self._source is not None and digest(receipt) != digest(self._source):
            raise ValueError('replay stopped/finished with missing or changed prefix')
        self._status = terminal
        return receipt

    @_hold_on_error
    def scores(self):
        if self._status not in ('complete', 'stopped'): raise ValueError('only complete/stopped traces publish scores')
        if self._source is not None: self.finish()  # Refuse incomplete replay publication.
        whole = self._zero+sum((raw for _, raw, _ in self._terms), self._zero)
        grouped = {}
        for stage, _, normalized in self._terms:
            grouped.setdefault('T' if stage.startswith('T') else stage, []).append(normalized)
        stage_means = {stage: -torch.stack(terms).mean() for stage, terms in grouped.items()}
        return {'whole_log_prob': whole, 'sft_loss': self._zero+sum(stage_means.values(), self._zero),
            'stage_nll': stage_means, 'stage_event_counts': {k: len(v) for k, v in grouped.items()},
            'scored_events': len(self._terms), 'distribution_identity_sha256': self.distribution,
            'stopped': self._status == 'stopped', 'trace_sha256': self.finish()['trace_sha256']}
