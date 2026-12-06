"""What the reward reads from one request's label.

Plan section 6 and register items ``label.requirements_from_message`` (DECIDED,
17 Nov) and ``label.pinning_formula_human`` (DECIDED, 25 Nov Pacific):

* what a request asks for is Luna's own list of the notes it is built on;
* a general plain request asks for the notes on its list, a specific request for
  every clearly seen note, feeling and scene requests get no measured check;
* pinning is the share of the edit the message spells out.

A label here is the request plus every visible change of the person's edit (a
"fact" of the pair's fact sheet). For each change the label says whether the
request asks for it, whether it also says how much, and whether a measured check
applies. Nothing in this module is a weight or a threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from .settings import CRITICAL_RULES, ROLES, TIERS, Settings

# Sources of a request as the visit files name them (production_visits.py of the labeling run).
OLD_RIGID_STYLE = 'old_rigid'
# Wording styles that get no measured check from Luna's list (label.requirements_from_message).
NO_CHECK_STYLES = ('feeling', 'scene')


@dataclass(frozen=True)
class Change:
    """One visible change of the person's edit, and what the request says about it.

    direction is the way the person's edit went: +1 up, -1 down. tier is its
    measured size on the label ('slight', 'moderate', 'strong') or None where the
    label has none (a black-and-white conversion).
    asked: the request asks for this change. amount_stated: it also says how
    much. check: a measured check applies (the request names it outright).
    note: the number of the plain-word note the change was grouped into on the
    label (one note can hold several measured changes), or None if not known.
    """
    id: str
    attribute: str
    direction: int
    tier: Optional[str] = None
    scope: Mapping[str, Any] = field(default_factory=lambda: {'type': 'whole'})
    asked: bool = False
    amount_stated: bool = False
    check: bool = False
    note: Optional[int] = None
    note_position: Optional[int] = None

    def __post_init__(self):
        if self.tier is not None and self.tier not in TIERS:
            raise ValueError('unknown size tier %r on change %s' % (self.tier, self.id))
        if self.direction not in (-1, 1):
            raise ValueError('change %s needs a direction of +1 or -1' % self.id)
        if (self.amount_stated or self.check) and not self.asked:
            raise ValueError('change %s: an amount or a check needs the change to be asked for' % self.id)

    def to_json(self) -> dict:
        return {'id': self.id, 'attribute': self.attribute, 'direction': self.direction, 'tier': self.tier,
                'scope': dict(self.scope), 'asked': self.asked, 'amount_stated': self.amount_stated,
                'check': self.check, 'note': self.note, 'note_position': self.note_position}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> 'Change':
        return cls(id=data['id'], attribute=data['attribute'], direction=data['direction'], tier=data.get('tier'),
                   scope=dict(data.get('scope') or {'type': 'whole'}), asked=bool(data.get('asked')),
                   amount_stated=bool(data.get('amount_stated')), check=bool(data.get('check')),
                   note=data.get('note'), note_position=data.get('note_position'))


@dataclass(frozen=True)
class Label:
    """One request for one pair, as the reward needs it.

    The five label fields of ``axes.separate_fields`` stay separate: role drives
    the reward; wording_style, source, length_class and language are kept for
    reporting only. quality_applies is False for a request whose look Cwupid
    would score down for the wrong reason (``reward.quality_off_looks``); no
    rule sets it yet, so it is True unless the caller says otherwise.
    """
    pair_id: str
    role: str
    request: str
    changes: Sequence[Change] = ()
    wording_style: Optional[str] = None
    source: Optional[str] = None
    length_class: Optional[str] = None
    language: Optional[str] = None
    slot: Optional[str] = None
    quality_applies: bool = True

    def __post_init__(self):
        if self.role not in ROLES:
            # mix.selective_share: no selective requests in the first run. roles.numeric: dropped.
            raise ValueError('role %r is not scored by this package (built: %s)' % (self.role, ', '.join(ROLES)))
        object.__setattr__(self, 'changes', tuple(self.changes))
        ids = [change.id for change in self.changes]
        if len(ids) != len(set(ids)):
            raise ValueError('change ids must be unique on a label')
        if self.role == 'open' and any(change.asked for change in self.changes):
            raise ValueError('an open request pins nothing (plan section 3)')

    def to_json(self) -> dict:
        return {'pair_id': self.pair_id, 'role': self.role, 'request': self.request,
                'changes': [change.to_json() for change in self.changes], 'wording_style': self.wording_style,
                'source': self.source, 'length_class': self.length_class, 'language': self.language,
                'slot': self.slot, 'quality_applies': self.quality_applies}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> 'Label':
        return cls(pair_id=data['pair_id'], role=data['role'], request=data.get('request', ''),
                   changes=[Change.from_json(item) for item in data.get('changes', ())],
                   wording_style=data.get('wording_style'), source=data.get('source'),
                   length_class=data.get('length_class'), language=data.get('language'), slot=data.get('slot'),
                   quality_applies=bool(data.get('quality_applies', True)))


def checked_changes(label: Label, settings: Settings) -> Sequence[Change]:
    """The changes that get a measured check: named by the request and of a kind the settings can measure."""
    return tuple(change for change in label.changes if change.check and settings.kind_of(change.attribute))


def critical_changes(label: Label, settings: Settings, *, rule: Optional[str] = None) -> Sequence[Change]:
    """Choose representatives from the label alone, then apply the existing critical-tier threshold.

    The export records each fact's measured size tier. Within a tier the note's
    original fact order breaks ties. Historical logs without that order use the
    label's fact order. Old clause lists name individual requirements directly.
    """
    if rule is None:
        # Settings documents written before the 25 Nov decision used per-fact checks.
        rule = settings.get('checks.critical_rule') if settings.has('checks.critical_rule') else 'per_fact'
    if rule not in CRITICAL_RULES:
        raise ValueError('unknown critical-check rule %r' % rule)
    candidates = checked_changes(label, settings)
    untiered = settings.get('pinning.untiered_counts_as')
    if rule == 'whole_only':
        candidates = [c for c in candidates if c.scope.get('type') == 'whole']
    elif rule.startswith('per_note') and label.wording_style != OLD_RIGID_STYLE:
        def priority(c):
            return (rule == 'per_note_whole_first' and c.scope.get('type') == 'whole',
                    TIERS.index(c.tier or untiered),
                    -c.note_position if c.note_position is not None else -float('inf'))

        representatives = {}
        for c in candidates:
            key = ('note', c.note) if c.note is not None else ('fact', c.id)
            if key not in representatives or priority(c) > priority(representatives[key]):
                representatives[key] = c
        candidates = representatives.values()
    tiers = settings.get('checks.critical_tiers')
    return tuple(c for c in candidates if (c.tier or untiered) in tiers)


def names_nothing(label: Label, settings: Settings) -> bool:
    """True for a request with no measured check: open, feeling and scene requests (proposal section 4.8)."""
    return not checked_changes(label, settings)


def pinning(label: Label, settings: Settings) -> float:
    """The share of the edit the message spells out, 0 to 1 (label.pinning_formula_human, DECIDED).

    Every visible change of the person's edit counts with the weight of its size.
    It scores ``pinning.not_asked`` if the request is not about it,
    ``pinning.asked`` if it is, ``pinning.asked_with_amount`` if it also says how
    much. Pinning is the weighted average. An open request has pinning 0.
    """
    weights = settings.get('pinning.tier_weight')
    untiered = settings.get('pinning.untiered_counts_as')
    values = (settings.get('pinning.not_asked'), settings.get('pinning.asked'),
              settings.get('pinning.asked_with_amount'))
    total = share = 0
    for change in label.changes:
        weight = weights[change.tier or untiered]
        total += weight
        share += weight * values[int(change.asked) + int(change.asked and change.amount_stated)]
    return share / total if total else values[0]


def _fact_change(fact: Mapping[str, Any], *, asked: bool, amount_stated: bool, check: bool,
                 note: Optional[int] = None, note_position: Optional[int] = None) -> Change:
    return Change(id=str(fact['id']), attribute=fact['attribute'], direction=int(fact['direction']),
                  tier=fact.get('tier'), scope=dict(fact.get('scope') or {'type': 'whole'}),
                  asked=asked, amount_stated=amount_stated, check=check, note=note, note_position=note_position)


def label_from_export(row: Mapping[str, Any], edit_facts: Sequence[Mapping[str, Any]], *,
                      amount_stated: Optional[Mapping[str, bool]] = None,
                      quality_applies: bool = True, notes: Optional[Sequence[Mapping[str, Any]]] = None) -> Label:
    """Build a Label from one row of the labeling run's files and the pair's fact sheet.

    row: a visit row (``visits/rl-1/current/rl-1.jsonl.gz``) or a label row
    (``rl-labels.jsonl.gz``). edit_facts: the pair's measured changes, from its
    note decision (``note-decisions.jsonl.gz``, field ``edit_facts``): id, scope,
    attribute, direction, tier.

    * open (a phrase from the bank): asks for nothing.
    * feeling and scene: no measured check and nothing pinned by list.
    * Luna's plain and vision requests: asks for the facts in ``measured_facts``
      (the notes on Luna's list that its note check saw clearly), each with a check.
    * old clause lists: asks for the facts in ``verified_fact_ids``; a clause
      written with an amount word (``mode == 'word'``) states an amount.

    amount_stated: optional map fact id -> whether the request says how much.
    Luna's rows carry no such field, so without this map every Luna-written
    request counts as "asked for, no amount". See the README: this is a gap in
    the labels, not a decision.

    notes: optional, the pair's plain-word notes (``notes`` of its note
    decision: each with ``n`` and ``facts``), to record which note each change
    was grouped into and its order within that note.
    """
    role = row['role']
    style = row.get('wording_style')
    amounts = dict(amount_stated or {})
    asked: dict = {}
    if role == 'open':
        pass
    elif style == OLD_RIGID_STYLE:
        verified = row.get('verified_fact_ids') or {}
        for requirement in row.get('requirements') or ():
            fact_id = verified.get(requirement['rid'])
            if fact_id is not None:
                asked[str(fact_id)] = requirement.get('mode') == 'word'
    elif style not in NO_CHECK_STYLES:
        for fact_id in row.get('measured_facts') or ():
            asked[str(fact_id)] = False
    for fact_id, stated in amounts.items():
        if str(fact_id) in asked:
            asked[str(fact_id)] = bool(stated)
    known = {str(fact['id']) for fact in edit_facts}
    missing = sorted(set(asked) - known)
    if missing:
        raise ValueError('label for %s asks for facts its fact sheet does not hold: %s'
                         % (row.get('pair_id'), ', '.join(missing)))
    note_of = {str(fid): (note.get('n'), pos) for note in (notes or ())
               for pos, fid in enumerate(note.get('facts') or ())}
    changes = []
    for fact in edit_facts:
        fact_id = str(fact['id'])
        note, position = note_of.get(fact_id, (None, None))
        changes.append(_fact_change(fact, asked=fact_id in asked, amount_stated=asked.get(fact_id, False),
                                    check=fact_id in asked, note=note, note_position=position))
    return Label(pair_id=str(row['pair_id']), role=role, request=row.get('request', ''), changes=changes,
                 wording_style=style, source=row.get('source'), length_class=row.get('length_class'),
                 language=row.get('language'), slot=row.get('slot'), quality_applies=quality_applies)


# The fields this module reads from one line of a per-pair label file (the shape agreed for the full reward).
PAIR_ROW_FIELDS = {
    'pair_id': 'the pair',
    'edit_facts': 'from the pair\'s note decision: id, scope, attribute, direction, tier (weight is not read)',
    'notes': 'optional, from the pair\'s note decision: n and facts of each note',
    'visit': 'the request: role, wording_style, source, slot, length_class, language, request, and measured_facts '
             '(Luna rows) or requirements (rid, mode) and verified_fact_ids (old clause lists)',
}


def label_from_pair_row(row: Mapping[str, Any], *, amount_stated: Optional[Mapping[str, bool]] = None,
                        quality_applies: bool = True) -> Label:
    """The label of one line of a per-pair file: {'pair_id', 'edit_facts', 'notes'?, 'visit'}."""
    visit = dict(row['visit'])
    if visit.get('pair_id') not in (None, row['pair_id']):
        raise ValueError('the visit of %s names another pair (%s)' % (row['pair_id'], visit.get('pair_id')))
    visit['pair_id'] = row['pair_id']
    return label_from_export(visit, row['edit_facts'], amount_stated=amount_stated, quality_applies=quality_applies,
                             notes=row.get('notes'))
