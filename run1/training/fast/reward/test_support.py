"""Builders shared by the reward's CPU tests. No image, no model.

Numbers in the tests are read from the default settings file or computed from
it, so a test states a rule of the plan and not a copy of a value.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from .labels import Change, Label
from .parts import DRAW, RewardParts
from .settings import METRICS, Settings

DEFAULT = Settings.load()


def change(id: str = 'c1', attribute: str = 'lightness', direction: int = 1, tier: Optional[str] = 'strong', *,
           asked: bool = True, amount: bool = False, check: Optional[bool] = None, scope=None) -> Change:
    return Change(id=id, attribute=attribute, direction=direction, tier=tier,
                  scope=scope or {'type': 'whole'}, asked=asked, amount_stated=amount,
                  check=asked if check is None else check)


def label(role: str = 'specific', style: str = 'plain', changes: Sequence[Change] = (), *, pair_id: str = 'pair-1',
          request: str = 'make it brighter', slot: Optional[str] = 'A', quality_applies: bool = True) -> Label:
    return Label(pair_id=pair_id, role=role, request=request, changes=changes, wording_style=style, source='luna',
                 length_class='short', language='en', slot=slot, quality_applies=quality_applies)


def open_label(changes: Sequence[Change] = (), **kwargs) -> Label:
    """An open request ("make this better"): the edit has visible changes, the request asks for none."""
    changes = changes or (change('c1', asked=False), change('c2', 'warmth', tier='moderate', asked=False))
    return label('open', 'bank phrase', changes, request='make this better', slot=None, **kwargs)


def distances_at(d: float, settings: Settings = DEFAULT) -> Mapping[str, float]:
    """Metric distances that add up to D = d: each metric sits d times its own scale away."""
    scales = settings.get('similarity.metric_scale')
    return {metric: d * scales[metric] for metric in METRICS}


def quality_at(gain: float, settings: Settings = DEFAULT) -> tuple:
    """(result parts, untouched parts) whose quality gain is ``gain`` z."""
    names = settings.get('quality.part_weight')
    return {name: gain for name in names}, {name: 0.0 for name in names}


def parts(the_label: Label, *, status: str = 'valid', candidate: str = DRAW, d: Optional[float] = 0.5,
          d_untouched: Optional[float] = 2.0, measurements: Optional[Mapping[str, Optional[float]]] = None,
          grade: Optional[float] = None, gain: Optional[float] = 0.0, whole: Optional[Mapping[str, float]] = None,
          settings: Settings = DEFAULT) -> RewardParts:
    """Raw parts of one result, described by plain numbers: D, the measured changes, the grade, the gain."""
    quality_result, quality_untouched = quality_at(gain, settings) if gain is not None else (None, None)
    return RewardParts(label=the_label, status=status, candidate=candidate,
                       distances=None if d is None else distances_at(d, settings),
                       untouched_distances=None if d_untouched is None else distances_at(d_untouched, settings),
                       measurements=measurements or {}, whole_change=whole, judge_grade=grade,
                       quality_result=quality_result, quality_untouched=quality_untouched)
