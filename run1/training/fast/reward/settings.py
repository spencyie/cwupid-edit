"""The reward's one settings file: loading, checking and listing.

Plan of record: CURRENT_PLAN_LABELS_AND_REWARD.md, section 8, and its register
(labels_reward_plan/register.json). Register item ``code.reward_now`` (DECIDED,
25 Nov 2026) allows this code on the condition that every weight and threshold
lives in one settings file. That file is ``settings.json`` beside this module.

Each entry there is ``{"value", "register_id", "status"}``. This module holds
no weight, threshold or scale of its own; it only reads and checks the file.

    python -m training.fast.reward.show_settings            every entry
    python -m training.fast.reward.show_settings --open     entries that are not DECIDED or MEASURED
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

# Plan section 0, rule 5: code that implements the plan declares the version it was written against.
PLAN_VERSION = '2026-11-24.80'
SCHEMA = 'editor-rl-reward-settings/1'
DEFAULT_PATH = Path(__file__).with_name('settings.json')

# Plan section 0: the statuses of the register.
STATUSES = ('DECIDED', 'DECIDED-BUNDLE', 'OWNER-VIEW', 'PLACEHOLDER', 'OPEN', 'PROPOSAL', 'MEASURED')
SETTLED = ('DECIDED', 'MEASURED')
# An entry the register does not hold must say why it exists (CLAUDE.md: placeholders carry a reason).
UNREGISTERED_STATUSES = ('PLACEHOLDER', 'PROPOSAL')

# Roles this package scores. Plan section 3 keeps four roles (roles.kept); selective requests
# are not in the first run (mix.selective_share) and the exact-number role is dropped (roles.numeric).
ROLES = ('specific', 'general', 'open')
TIERS = ('slight', 'moderate', 'strong')
METRICS = ('ciede2000', 'flip', 'lpips')                 # reward.metrics (DECIDED, 14 Oct)
COMPONENTS = ('similarity', 'measured_effect', 'quality')  # the parts of v in section 8.3 that are built
BAND_MODES = ('ramp', 'hard')
CRITICAL_RULES = ('per_fact', 'per_note_largest', 'per_note_whole_first', 'whole_only')
UNSTATED_CAP_RULES = ('plan', 'none', 'own_factor')
RULE_B_ACTS = ('critical_check', 'quality_gate')
SCALE_FIELDS = ('visible', 't1', 't2', 'plausible')


class SettingsError(ValueError):
    """The settings file is malformed or holds a value the formula cannot use."""


def _is_entry(node: Any) -> bool:
    return isinstance(node, dict) and 'value' in node and 'status' in node


def _walk(node: Any, prefix: str = '') -> Iterator[tuple]:
    if _is_entry(node):
        yield prefix, node
        return
    if not isinstance(node, dict):
        raise SettingsError('%s is neither a group nor an entry with value and status' % (prefix or '<root>'))
    for key, child in node.items():
        yield from _walk(child, key if not prefix else prefix + '.' + key)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class Settings:
    """A checked, read-only view of one settings document.

    ``get('gate2.loose_midpoint')`` returns a value; ``entry(...)`` returns the
    value with its register id and status. ``sha256`` identifies the document,
    so a log line can say which settings scored it.
    """

    def __init__(self, document: Mapping[str, Any], source: Optional[str] = None):
        self._document = copy.deepcopy(dict(document))
        self.source = source
        if self._document.get('schema') != SCHEMA:
            raise SettingsError('settings schema must be %r' % SCHEMA)
        self.plan_version = self._document.get('plan_version')
        if self.plan_version != PLAN_VERSION:
            raise SettingsError('settings are for plan %r, this code is written against %r; '
                                'read the plan change before using them together'
                                % (self.plan_version, PLAN_VERSION))
        values = self._document.get('values')
        if not isinstance(values, dict):
            raise SettingsError('settings need a "values" group')
        self._entries = dict(_walk(values))
        for name, entry in self._entries.items():
            self._check_entry(name, entry)
        self._check_values()
        canonical = json.dumps(self._document, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
        self.sha256 = hashlib.sha256(canonical.encode('utf-8')).hexdigest()

    # ---- reading -------------------------------------------------------

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> 'Settings':
        path = Path(path) if path is not None else DEFAULT_PATH
        with path.open('r', encoding='utf-8') as handle:
            return cls(json.load(handle), source=str(path))

    def entry(self, name: str) -> Mapping[str, Any]:
        try:
            return self._entries[name]
        except KeyError:
            raise SettingsError('no setting named %r' % name) from None

    def get(self, name: str) -> Any:
        return self.entry(name)['value']

    def has(self, name: str) -> bool:
        return name in self._entries

    def entries(self) -> Sequence[tuple]:
        return tuple(sorted(self._entries.items()))

    def open_entries(self) -> Sequence[tuple]:
        """Entries that are not DECIDED or MEASURED: what is still to be settled."""
        return tuple((name, entry) for name, entry in self.entries() if entry['status'] not in SETTLED)

    def document(self) -> Mapping[str, Any]:
        return copy.deepcopy(self._document)

    def replace(self, overrides: Mapping[str, Any]) -> 'Settings':
        """A copy with some values changed, for what-if scoring and tests. Statuses are kept."""
        document = self.document()
        for name, value in overrides.items():
            node = document['values']
            for key in name.split('.'):
                if not isinstance(node, dict) or key not in node:
                    raise SettingsError('no setting named %r' % name)
                node = node[key]
            if not _is_entry(node):
                raise SettingsError('%r is a group, not an entry' % name)
            node['value'] = value
        return Settings(document, source=self.source)

    # ---- derived lookups the formula uses -----------------------------

    def scale(self, kind: str) -> Mapping[str, Optional[float]]:
        return {field: self.get('checks.scales.%s.%s' % (kind, field)) for field in SCALE_FIELDS}

    def unstated_cap_rule(self) -> str:
        """checks.unstated_cap_rule; 'plan' for a settings document written before it existed."""
        return self.get('checks.unstated_cap_rule') if self.has('checks.unstated_cap_rule') else 'plan'

    def kind_of(self, attribute: str) -> Optional[str]:
        return self.get('checks.attribute_kind').get(attribute)

    def scale_kinds(self) -> Sequence[str]:
        prefix = 'checks.scales.'
        return tuple(sorted({name[len(prefix):].split('.')[0] for name in self._entries if name.startswith(prefix)}))

    # ---- checking ------------------------------------------------------

    @staticmethod
    def _check_entry(name: str, entry: Mapping[str, Any]) -> None:
        status = entry.get('status')
        if status not in STATUSES:
            raise SettingsError('%s: unknown status %r' % (name, status))
        if 'register_id' not in entry:
            raise SettingsError('%s: every entry names its register item (or null with a reason)' % name)
        register_id = entry['register_id']
        if register_id is None:
            if status not in UNREGISTERED_STATUSES:
                raise SettingsError('%s: an entry outside the register must be PLACEHOLDER or PROPOSAL' % name)
            if not entry.get('reason'):
                raise SettingsError('%s: an entry outside the register must give a reason' % name)
        elif not isinstance(register_id, str) or not register_id:
            raise SettingsError('%s: register_id must be a register item id or null' % name)

    def _number(self, name: str, *, low: Optional[float] = None, high: Optional[float] = None,
                low_open: bool = False) -> float:
        value = self.get(name)
        if not _finite(value):
            raise SettingsError('%s must be a finite number' % name)
        if low is not None and (value <= low if low_open else value < low):
            raise SettingsError('%s must be %s %s' % (name, 'above' if low_open else 'at least', low))
        if high is not None and value > high:
            raise SettingsError('%s must be at most %s' % (name, high))
        return float(value)

    def _mapping(self, name: str, keys: Sequence[str]) -> Mapping[str, float]:
        value = self.get(name)
        if not isinstance(value, dict) or set(value) != set(keys):
            raise SettingsError('%s must give exactly %s' % (name, ', '.join(keys)))
        for key, number in value.items():
            if not _finite(number) or number < 0:
                raise SettingsError('%s.%s must be a finite number, not negative' % (name, key))
        return value

    def _check_values(self) -> None:
        self._number('bands.invalid_value')
        base = self._number('bands.valid_base')
        if base <= self.get('bands.invalid_value'):
            raise SettingsError('bands.valid_base must be above bands.invalid_value')
        if self.get('bands.mode') not in BAND_MODES:
            raise SettingsError('bands.mode must be one of %s' % ', '.join(BAND_MODES))
        self._number('bands.u_headroom', low=0, low_open=True, high=1)

        self._mapping('pinning.tier_weight', TIERS)
        if any(weight <= 0 for weight in self.get('pinning.tier_weight').values()):
            raise SettingsError('pinning.tier_weight values must be positive')
        low = self._number('pinning.not_asked', low=0, high=1)
        mid = self._number('pinning.asked', low=0, high=1)
        top = self._number('pinning.asked_with_amount', low=0, high=1)
        if not low <= mid <= top:
            raise SettingsError('pinning needs not_asked <= asked <= asked_with_amount')
        if self.get('pinning.untiered_counts_as') not in TIERS:
            raise SettingsError('pinning.untiered_counts_as must be a size tier')

        self._number('checks.unresolved_satisfaction', low=0, high=1)
        self._mapping('checks.salience_weight', TIERS)
        if any(weight <= 0 for weight in self.get('checks.salience_weight').values()):
            raise SettingsError('checks.salience_weight values must be positive')
        if self.has('checks.critical_rule') and self.get('checks.critical_rule') not in CRITICAL_RULES:
            raise SettingsError('checks.critical_rule must be one of %s' % ', '.join(CRITICAL_RULES))
        if self.has('checks.unstated_cap_rule') and self.get('checks.unstated_cap_rule') not in UNSTATED_CAP_RULES:
            raise SettingsError('checks.unstated_cap_rule must be one of %s' % ', '.join(UNSTATED_CAP_RULES))
        if self.has('checks.unstated_cap_own_factor'):
            self._number('checks.unstated_cap_own_factor', low=1)
        critical = self.get('checks.critical_tiers')
        if not isinstance(critical, list) or any(tier not in TIERS for tier in critical):
            raise SettingsError('checks.critical_tiers must list size tiers')
        for name in ('visible_edge_fraction', 'tier_edge_fraction', 'plausible_edge_fraction'):
            self._number('checks.ramp.' + name, low=0, high=1)
        kinds = self.scale_kinds()
        attribute_kind = self.get('checks.attribute_kind')
        if not isinstance(attribute_kind, dict) or any(kind not in kinds for kind in attribute_kind.values()):
            raise SettingsError('checks.attribute_kind must map each kind of change to a scale in checks.scales')
        for kind in kinds:
            scale = self.scale(kind)
            ordered = [scale[field] for field in SCALE_FIELDS if scale[field] is not None]
            if any(scale[field] is None for field in SCALE_FIELDS[:-1]):
                raise SettingsError('checks.scales.%s: only the plausible cap may be null' % kind)
            if any(not _finite(v) for v in ordered) or ordered[0] <= 0 or ordered != sorted(set(ordered)):
                raise SettingsError('checks.scales.%s needs 0 < visible < t1 < t2 < plausible' % kind)

        weights = self._mapping('similarity.metric_weight', METRICS)
        if not math.isclose(math.fsum(weights.values()), 1):
            raise SettingsError('similarity.metric_weight must add to 1, so that D keeps its unit')
        scales = self._mapping('similarity.metric_scale', METRICS)
        if any(scale <= 0 for scale in scales.values()):
            raise SettingsError('similarity.metric_scale values must be positive')

        strict = self._number('gate2.strict_midpoint', low=0, low_open=True)
        loose = self._number('gate2.loose_midpoint', low=0, low_open=True)
        if strict > loose:
            raise SettingsError('gate2.strict_midpoint must not be above gate2.loose_midpoint')
        self._number('gate2.smoothness', low=0, low_open=True)
        if not isinstance(self.get('gate2.general_uses_loose_window'), bool):
            raise SettingsError('gate2.general_uses_loose_window must be true or false')

        self._number('quality.unchanged_value', low=0, high=1)
        self._number('quality.full_gain', low=0, low_open=True)
        part_weight = self.get('quality.part_weight')
        part_outputs = self.get('quality.part_outputs')
        if not isinstance(part_weight, dict) or not part_weight or set(part_weight) != set(part_outputs):
            raise SettingsError('quality.part_weight and quality.part_outputs must name the same parts')
        if any(not _finite(w) or w < 0 for w in part_weight.values()) or math.fsum(part_weight.values()) <= 0:
            raise SettingsError('quality.part_weight values must be non-negative and not all zero')
        if any(not isinstance(outputs, list) or not outputs for outputs in part_outputs.values()):
            raise SettingsError('quality.part_outputs must list at least one Cwupid output per part')

        cap = self._number('judge.weight_cap', low=0, high=1)
        for role in ROLES:
            total = [0.0, 0.0]
            for component in COMPONENTS:
                name = 'weights.%s.%s' % (role, component)
                pair = self._mapping(name, ('at_pinning_0', 'at_pinning_1'))
                total[0] += pair['at_pinning_0']
                total[1] += pair['at_pinning_1']
            if min(total) <= 0:
                raise SettingsError('weights.%s must give some weight at both ends of pinning' % role)
            if not isinstance(self.get('judge.counts_for_role.' + role), bool):
                raise SettingsError('judge.counts_for_role.%s must be true or false' % role)
            if self._number('judge.weight.' + role, low=0) > cap:
                raise SettingsError('judge.weight.%s is above judge.weight_cap' % role)
        levels = self.get('judge.level_range')
        if not isinstance(levels, dict) or set(levels) != {'lowest', 'highest'} \
                or not all(_finite(v) for v in levels.values()) or levels['lowest'] >= levels['highest']:
            raise SettingsError('judge.level_range needs lowest < highest')
        if self._number('judge.score_zero_at_level') >= self._number('judge.score_one_at_level'):
            raise SettingsError('judge.score_zero_at_level must be below judge.score_one_at_level')
        if self._number('judge.quality_closed_at_level') > self._number('judge.quality_open_from_level'):
            raise SettingsError('judge.quality_closed_at_level must not be above judge.quality_open_from_level')

        self._number('similarity_only_mode.c_value', low=0, high=1)
        for rule in ('closer_than_untouched', 'min_visible_change'):
            if not isinstance(self.get('nothing_named_rules.%s.enabled' % rule), bool):
                raise SettingsError('nothing_named_rules.%s.enabled must be true or false' % rule)
        rule_kinds = self.get('nothing_named_rules.min_visible_change.kinds')
        if not isinstance(rule_kinds, list) or not rule_kinds or any(kind not in kinds for kind in rule_kinds):
            raise SettingsError('nothing_named_rules.min_visible_change.kinds must list scales in checks.scales')
        if self.get('nothing_named_rules.min_visible_change.acts_as') not in RULE_B_ACTS:
            raise SettingsError('nothing_named_rules.min_visible_change.acts_as must be one of %s'
                                % ', '.join(RULE_B_ACTS))
