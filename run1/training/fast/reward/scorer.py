"""The entry point the RL trainer can call. Not wired into the trainer.

    scorer = RewardScorer(Settings.load(), mode='full', metrics=..., effects=..., quality=..., judge=...)
    pair = scorer.prepare_pair(label, untouched, comparison)        # once per photo and request
    parts, result = scorer.score(pair, status='complete', result=rendered)   # once per draw
    result.utility                                                   # U, what RL is paid
    scorer.log_line(parts, result)                                   # one JSON line with every raw part

Inputs per result (proposal section 3: RL pairs carry no edit settings, so the
comparison image is Lightroom's exported final):

    the rendered result, the untouched photo, the comparison image, the label,
    and optionally a judge grade and Cwupid scores computed elsewhere.

Anything can be handed in already measured (``distances=``, ``measurements=``,
``judge_grade=``, ``quality_result=``); what is not handed in is asked of the
adapter for it. In full mode a part the formula needs that has neither a value
nor an adapter is an error, loudly, at the first result. A part whose adapter
answered "could not measure" is not an error: it scores as unresolved and is
named in ``result.unresolved``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .formula import FULL, MODES, RewardResult, score_parts, weights_at
from .interfaces import EffectMeter, Image, ImageMetrics, Judge, QualityScorer
from .labels import Label, checked_changes, names_nothing, pinning
from .parts import DRAW, FAILED_STATUSES, VALID_STATUSES, RewardParts, log_record
from .settings import Settings

COLLECT = ('needed', 'all')


class MissingEvidence(ValueError):
    """Full mode needs a part that was neither handed in nor given an adapter."""


@dataclass(frozen=True)
class PairContext:
    """What is fixed for one photo and one request before any result exists."""
    label: Label
    untouched: Image
    comparison: Image
    untouched_distances: Optional[Mapping[str, Optional[float]]]
    quality_untouched: Optional[Mapping[str, Optional[float]]]


class RewardScorer:
    """Measures a result's raw parts through the adapters and scores them with one settings file.

    mode     'similarity_only' for the first pilot rung, 'full' for section 8.3.
    collect  'needed' measures only what the mode and the label need;
             'all' also measures whatever else an adapter was given for, so a
             log written in one mode can be re-scored in the other.
    """

    def __init__(self, settings: Settings, *, mode: str = FULL, metrics: Optional[ImageMetrics] = None,
                 effects: Optional[EffectMeter] = None, quality: Optional[QualityScorer] = None,
                 judge: Optional[Judge] = None, collect: str = 'needed'):
        if mode not in MODES:
            raise ValueError('mode must be one of %s' % ', '.join(MODES))
        if collect not in COLLECT:
            raise ValueError('collect must be one of %s' % ', '.join(COLLECT))
        self.settings, self.mode, self.collect = settings, mode, collect
        self.metrics, self.effects, self.quality, self.judge = metrics, effects, quality, judge

    # ---- what this label needs ----------------------------------------

    def _wants(self, label: Label) -> Mapping[str, bool]:
        """Which parts the formula will read for this label under these settings."""
        full = self.mode == FULL
        nothing = names_nothing(label, self.settings)
        rules = 'nothing_named_rules.'
        quality_weight = weights_at(label.role, pinning(label, self.settings), self.settings)['quality']
        return {
            'checks': full and bool(checked_changes(label, self.settings)),
            'whole_change': full and nothing and self.settings.get(rules + 'min_visible_change.enabled'),
            'judge': full and self.settings.get('judge.counts_for_role.' + label.role),
            'quality': full and label.quality_applies and quality_weight > 0,
        }

    def _take(self, name: str, wanted: bool, given: Any, adapter: Any, label: Label):
        """Decide where a part comes from: the caller's value, the adapter, or nowhere."""
        if given is not None:
            return 'given'
        if adapter is not None and (wanted or self.collect == 'all'):
            return 'adapter'
        if wanted:
            raise MissingEvidence('the %s reward needs %s for a %s request (pair %s): pass it in or give the '
                                  'scorer an adapter for it' % (self.mode, name, label.role, label.pair_id))
        return None

    # ---- per pair -------------------------------------------------------

    def prepare_pair(self, label: Label, untouched: Image, comparison: Image, *,
                     untouched_distances: Optional[Mapping[str, Optional[float]]] = None,
                     quality_untouched: Optional[Mapping[str, Optional[float]]] = None) -> PairContext:
        """Measure what does not depend on the result: the untouched photo against the comparison
        image (candidate rule (a) and the scoreboard's "closer than the untouched photo"), and the
        untouched photo's Cwupid quality parts (the quality gain is result minus untouched)."""
        if untouched_distances is None:
            if self.metrics is None:
                raise MissingEvidence('distances need to be passed in or the scorer needs an image-metrics adapter')
            untouched_distances = self.metrics.distances(untouched, comparison)
        if self._take('the untouched photo\'s Cwupid scores', self._wants(label)['quality'],
                      quality_untouched, self.quality, label) == 'adapter':
            quality_untouched = self.quality.parts(untouched)
        return PairContext(label=label, untouched=untouched, comparison=comparison,
                           untouched_distances=untouched_distances, quality_untouched=quality_untouched)

    # ---- per result -----------------------------------------------------

    def measure(self, pair: PairContext, *, status: str, result: Optional[Image] = None, candidate: str = DRAW,
                distances: Optional[Mapping[str, Optional[float]]] = None,
                measurements: Optional[Mapping[str, Optional[float]]] = None,
                whole_change: Optional[Mapping[str, Optional[float]]] = None,
                judge_grade: Optional[float] = None,
                quality_result: Optional[Mapping[str, Optional[float]]] = None,
                extra: Optional[Mapping[str, Any]] = None) -> RewardParts:
        """The raw parts of one result. An invalid or stopped result has no image and is not measured."""
        label = pair.label
        if status in FAILED_STATUSES:
            return RewardParts(label=label, status=status, candidate=candidate,
                               untouched_distances=pair.untouched_distances,
                               quality_untouched=pair.quality_untouched, extra=extra or {})
        if status not in VALID_STATUSES:
            raise ValueError('unknown result status %r' % (status,))
        if result is None:
            raise ValueError('a valid result needs its rendered image')
        wants = self._wants(label)

        if distances is None:
            if self.metrics is None:
                raise MissingEvidence('distances need to be passed in or the scorer needs an image-metrics adapter')
            distances = self.metrics.distances(result, pair.comparison)

        asked = checked_changes(label, self.settings)
        if self._take('measured checks', wants['checks'], measurements, self.effects if asked else None,
                      label) == 'adapter':
            measurements = self.effects.measure(pair.untouched, result, asked)
        if self._take('the size of the visible change', wants['whole_change'], whole_change, self.effects,
                      label) == 'adapter':
            whole_change = self.effects.whole_change(pair.untouched, result)
        # reward.judge_rule: the judge runs on every result as a monitor, so with collect='all' it is
        # asked even for roles where its grade does not count.
        if self._take('a judge grade', wants['judge'], judge_grade, self.judge, label) == 'adapter':
            judge_grade = self.judge.grade(pair.untouched, result, label.request)
        if self._take('the result\'s Cwupid scores', wants['quality'], quality_result, self.quality,
                      label) == 'adapter':
            quality_result = self.quality.parts(result)

        return RewardParts(label=label, status=status, candidate=candidate, distances=distances,
                           untouched_distances=pair.untouched_distances, measurements=measurements or {},
                           whole_change=whole_change, judge_grade=judge_grade, quality_result=quality_result,
                           quality_untouched=pair.quality_untouched, extra=extra or {})

    def score(self, pair: PairContext, **kwargs) -> tuple:
        """(raw parts, scored result) for one result. Keyword arguments as for ``measure``."""
        parts = self.measure(pair, **kwargs)
        return parts, score_parts(parts, self.settings, self.mode)

    def utility(self, pair: PairContext, **kwargs) -> float:
        """U alone, for a caller that does not log."""
        return self.score(pair, **kwargs)[1].utility

    @staticmethod
    def log_line(parts: RewardParts, result: RewardResult) -> str:
        """One JSON line holding every raw part and every scored part of one result."""
        return json.dumps(log_record(parts, result), sort_keys=True, allow_nan=False)
