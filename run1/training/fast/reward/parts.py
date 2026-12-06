"""The raw parts of one result's reward: everything measured, nothing weighted.

Register item ``code.reward_now`` (DECIDED, 25 Nov 2026): every raw part
(distances, checks, judge grade, quality) is logged for every result, so the
weights can be changed and the result re-scored without recomputing anything
(proposal section 4.10). A RewardParts holds exactly those raw parts. It does
not depend on the settings file; ``formula.score_parts`` turns it into U.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from .labels import Label

LOG_SCHEMA = 'editor-rl-reward-log/1'

# A result's status. The fast RL trainer's word for a valid result is 'complete'.
VALID_STATUSES = ('valid', 'complete')
FAILED_STATUSES = ('invalid', 'stopped')

# Candidate kinds the reward check of proposal section 4.2 knows. Any other string is allowed in a log.
DO_NOTHING = 'do_nothing'
OWN_EDIT = 'own_edit'
MOST_LIKELY = 'most_likely'
DRAW = 'draw'
OWN_QUARTER, OWN_HALF = 'own_quarter', 'own_half'
MOST_LIKELY_QUARTER, MOST_LIKELY_HALF = 'most_likely_quarter', 'most_likely_half'
SHRUNKEN = (OWN_QUARTER, OWN_HALF, MOST_LIKELY_QUARTER, MOST_LIKELY_HALF)
OWN_OVERDONE = 'own_overdone'         # the person's edit at 1.5 times; reported on its own, not as a shrunken edit


def _numbers(mapping: Optional[Mapping[str, Any]], what: str, *, allow_none: bool = False) -> Optional[dict]:
    if mapping is None:
        return None
    out = {}
    for key, value in mapping.items():
        if value is None and allow_none:
            out[str(key)] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('%s[%r] must be a number' % (what, key))
        # A measurement that came back as NaN or infinite was not measured: record it as missing.
        out[str(key)] = float(value) if math.isfinite(value) else None
    return out


@dataclass(frozen=True)
class RewardParts:
    """Everything measured on one result. ``None`` always means "not measured", never zero.

    distances            result against the comparison image (the Lightroom final): ciede2000, flip, lpips
    untouched_distances  the untouched photo against the same comparison image
    measurements         change id -> size of that change in the result, in the direction the request asks
                         (positive = it went the asked way), in the change's own units
    own_measurements     change id -> the person's own change for that fact (their edit against the untouched photo,
                         the way the request asks), measured like ``measurements``; it moves an unstated check's
                         upper cap under checks.unstated_cap_rule. A property of the pair, carried on every result
                         so a log line can be re-scored alone
    whole_change         scale kind -> size of the whole-picture change between the untouched photo and the result
    judge_grade          the compliance judge's graded level, 1 to 5
    quality_result       quality part -> Cwupid score of the result, standardized
    quality_untouched    the same for the untouched photo
    """
    label: Label
    status: str
    candidate: str = DRAW
    distances: Optional[Mapping[str, Optional[float]]] = None
    untouched_distances: Optional[Mapping[str, Optional[float]]] = None
    measurements: Mapping[str, Optional[float]] = field(default_factory=dict)
    own_measurements: Mapping[str, Optional[float]] = field(default_factory=dict)
    whole_change: Optional[Mapping[str, Optional[float]]] = None
    judge_grade: Optional[float] = None
    quality_result: Optional[Mapping[str, Optional[float]]] = None
    quality_untouched: Optional[Mapping[str, Optional[float]]] = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in VALID_STATUSES + FAILED_STATUSES:
            raise ValueError('unknown result status %r' % (self.status,))
        for name in ('distances', 'untouched_distances', 'whole_change', 'quality_result', 'quality_untouched'):
            object.__setattr__(self, name, _numbers(getattr(self, name), name, allow_none=True))
        object.__setattr__(self, 'measurements', _numbers(self.measurements, 'measurements', allow_none=True) or {})
        object.__setattr__(self, 'own_measurements',
                           _numbers(self.own_measurements, 'own_measurements', allow_none=True) or {})
        grade = self.judge_grade
        if grade is not None:
            if isinstance(grade, bool) or not isinstance(grade, (int, float)):
                raise ValueError('judge_grade must be a number or None')
            object.__setattr__(self, 'judge_grade', float(grade) if math.isfinite(grade) else None)
        object.__setattr__(self, 'extra', dict(self.extra))

    @property
    def valid(self) -> bool:
        return self.status in VALID_STATUSES

    @property
    def pair_id(self) -> str:
        return self.label.pair_id

    def to_json(self) -> dict:
        return {'label': self.label.to_json(), 'status': self.status, 'candidate': self.candidate,
                'distances': self.distances, 'untouched_distances': self.untouched_distances,
                'measurements': dict(self.measurements), 'own_measurements': dict(self.own_measurements),
                'whole_change': self.whole_change,
                'judge_grade': self.judge_grade, 'quality_result': self.quality_result,
                'quality_untouched': self.quality_untouched, 'extra': dict(self.extra)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> 'RewardParts':
        return cls(label=Label.from_json(data['label']), status=data['status'],
                   candidate=data.get('candidate', DRAW), distances=data.get('distances'),
                   untouched_distances=data.get('untouched_distances'),
                   measurements=data.get('measurements') or {},
                   own_measurements=data.get('own_measurements') or {}, whole_change=data.get('whole_change'),
                   judge_grade=data.get('judge_grade'), quality_result=data.get('quality_result'),
                   quality_untouched=data.get('quality_untouched'), extra=data.get('extra') or {})


def log_record(parts: RewardParts, result: Any) -> dict:
    """One log line: the raw parts and what one settings file made of them."""
    return {'schema': LOG_SCHEMA, 'raw': parts.to_json(), 'scored': result.to_json()}


def parts_from_record(record: Mapping[str, Any]) -> RewardParts:
    """The raw parts of a log line written by ``log_record``."""
    if record.get('schema') != LOG_SCHEMA:
        raise ValueError('not a reward log line (schema %r)' % (record.get('schema'),))
    return RewardParts.from_json(record['raw'])
