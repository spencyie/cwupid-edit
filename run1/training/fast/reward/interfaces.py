"""The four things the reward needs measured, as small interfaces, and fakes for CPU tests.

The reward arithmetic (``formula.py``) never touches an image or a model. The
scorer (``scorer.py``) gets its numbers through these interfaces:

    ImageMetrics   CIEDE2000, FLIP and LPIPS between two images     (reward.metrics)
    EffectMeter    how far each asked change went in a result      (the measured checks)
    QualityScorer  frozen Cwupid's quality parts of one image      (reward.quality_score)
    Judge          the compliance judge's graded level, 1 to 5     (judge.model: H1b)

Images are whatever the adapters agree on; the scorer only passes them through.
The editor's own self-assessment has no interface here and must never get one
(reward.self_assessment_out).

The fakes at the bottom return numbers given to them. They exist so that every
test of the arithmetic runs on a CPU; they are never a default for real scoring.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from .labels import Change

Image = Any


class ImageMetrics(Protocol):
    def distances(self, image: Image, reference: Image) -> Mapping[str, Optional[float]]:
        """Distances of ``image`` from ``reference``, keyed 'ciede2000', 'flip', 'lpips'.

        A metric that was not computed is left out or None. Lower is closer; 0 is identical.
        """


class EffectMeter(Protocol):
    def measure(self, untouched: Image, result: Image, changes: Sequence[Change]) -> Mapping[str, Optional[float]]:
        """For each change, how far the result moved that way from the untouched photo.

        Keyed by change id, in the change's own units, signed so that positive
        means "the way the request asks" (the change's ``direction``). None where
        it cannot be measured on this result.
        """

    def whole_change(self, untouched: Image, result: Image) -> Mapping[str, Optional[float]]:
        """Size of the whole-picture change, keyed by scale kind ('dL', 'cast', 'chroma', 'contrast')."""


class QualityScorer(Protocol):
    def parts(self, image: Image) -> Mapping[str, Optional[float]]:
        """Cwupid's quality parts of one image, standardized, keyed as in ``quality.part_weight``."""


class Judge(Protocol):
    def grade(self, untouched: Image, result: Image, request: str) -> Optional[float]:
        """The judge's graded level for this result and request, 1 to 5; None if it gave none.

        It sees the untouched photo, the result and the request, never the
        comparison image or any measured value (plan section 1).
        """


# --------------------------------------------------------------------------
# Fakes for CPU tests. Explicit values in, the same values out.
# --------------------------------------------------------------------------

class FakeMetrics:
    """Distances looked up by (image, reference). Images are plain hashable tokens in tests."""

    def __init__(self, table: Mapping[tuple, Mapping[str, Optional[float]]]):
        self.table = dict(table)
        self.calls = 0

    def distances(self, image, reference):
        self.calls += 1
        return dict(self.table[(image, reference)])


class FakeEffects:
    """Measured changes looked up by result token."""

    def __init__(self, measurements: Mapping[Any, Mapping[str, Optional[float]]],
                 whole: Optional[Mapping[Any, Mapping[str, Optional[float]]]] = None):
        self.measurements = dict(measurements)
        self.whole = dict(whole or {})
        self.calls = 0

    def measure(self, untouched, result, changes):
        self.calls += 1
        table = self.measurements.get(result, {})
        return {change.id: table.get(change.id) for change in changes}

    def whole_change(self, untouched, result):
        self.calls += 1
        return dict(self.whole.get(result, {}))


class FakeQuality:
    """Quality parts looked up by image token."""

    def __init__(self, table: Mapping[Any, Mapping[str, Optional[float]]]):
        self.table = dict(table)
        self.calls = 0

    def parts(self, image):
        self.calls += 1
        return dict(self.table[image])


class FakeJudge:
    """Grades looked up by result token, or computed by a function of (untouched, result, request)."""

    def __init__(self, grades: Mapping[Any, Optional[float]] | Callable[[Any, Any, str], Optional[float]]):
        self.grades = grades
        self.calls = 0

    def grade(self, untouched, result, request):
        self.calls += 1
        if callable(self.grades):
            return self.grades(untouched, result, request)
        return self.grades.get(result)
