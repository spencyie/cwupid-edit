"""The reward check of proposal section 4.2, run before any RL update.

Register item ``reward.check_before_update`` (DECIDED, 25 Nov 2026): on held-out
pairs the reward is computed for a do-nothing edit, the person's own edit, the
editor's most likely edit, random draws, and the most likely edit and the
person's settings shrunk to a quarter and a half. The person's own edit must
rank first; if a do-nothing or shrunken edit ranks above it, the reward is fixed
before RL.

This tool does the counting. It reads a reward log (one line per candidate, as
``RewardScorer.log_line`` writes them), scores every line from its raw parts
under the settings file given, and reports, by role and wording style:

* how often the person's own edit ranks first;
* how often a do-nothing edit, or a shrunken edit, ranks above it;
* how often the person's own edit passes its own measured checks, which shows
  how noisy the labels make the bands.

Each line's ``candidate`` says what it is: do_nothing, own_edit, most_likely,
draw (any number), own_quarter, own_half, most_likely_quarter, most_likely_half.
Lines are grouped by pair and request. Nothing is rendered or measured here.

    python -m training.fast.reward.reward_check --log check.jsonl [--settings s.json] [--mode full]

The plan sets the bar ("the person's own edit ranks first") and no pass rate, so
this tool reports rates and gives no verdict.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from typing import Any, Iterable, Mapping, Optional, Sequence

from .formula import FULL, MODES, run_check, score_parts
from .labels import checked_changes, critical_changes
from .parts import (DO_NOTHING, DRAW, MOST_LIKELY, OWN_EDIT, OWN_OVERDONE, SHRUNKEN, RewardParts,
                    parts_from_record)
from .rescore import read_log
from .settings import CRITICAL_RULES, UNSTATED_CAP_RULES, Settings

ALL = 'all'
SINGLE_KINDS = (DO_NOTHING, OWN_EDIT, MOST_LIKELY) + SHRUNKEN + (OWN_OVERDONE,)
SEPARATE = (OWN_OVERDONE,)    # ranked against the own edit on their own, not among its competitors


def _rate(count: int, of: int) -> dict:
    return {'count': count, 'of': of, 'rate': (count / of if of else None)}


class _Tally:
    """Counts for one row of the report (one role and wording style, or a total)."""

    def __init__(self):
        self.count = defaultdict(int)
        self.of = defaultdict(int)
        self.sums = defaultdict(float)
        self.pairs = 0
        self.no_own_edit = 0
        self.critical_rule_counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        self.cap_rule_counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))     # rule -> rate name -> counts

    def add(self, name: str, hit: bool) -> None:
        self.of[name] += 1
        self.count[name] += int(bool(hit))

    def mean(self, name: str, value: float) -> None:
        self.of[name] += 1
        self.sums[name] += value

    def to_json(self) -> dict:
        out = {'pairs': self.pairs, 'pairs_without_own_edit': self.no_own_edit}
        for name in sorted(self.of):
            if name in self.sums:
                out[name] = {'mean': self.sums[name] / self.of[name], 'of': self.of[name]}
            else:
                out[name] = _rate(self.count[name], self.of[name])
        out['critical_rule_comparison'] = {
            candidate: {rule: _rate(*counts[rule]) for rule in CRITICAL_RULES}
            for candidate, counts in self.critical_rule_counts.items()}
        out['cap_rule_comparison'] = {rule: {name: _rate(*counts) for name, counts in sorted(rates.items())}
                                      for rule, rates in self.cap_rule_counts.items()}
        return out


def group_key(parts: RewardParts) -> tuple:
    label = parts.label
    return (label.pair_id, label.slot if label.slot is not None else label.request)


def compare_critical_rules(label, candidates, settings, tallies):
    """Count passes among requests with at least one critical fact under each rule."""
    critical = {rule: {c.id for c in critical_changes(label, settings, rule=rule)} for rule in CRITICAL_RULES}
    for kind in (OWN_EDIT,) + SHRUNKEN:
        parts = candidates.get(kind)
        if parts is None:
            continue
        passed = {c.id for c in checked_changes(label, settings)
                  if parts.valid and run_check(c, parts.measurements.get(c.id), settings,
                                               own=parts.own_measurements.get(c.id)).passed}
        for tally in tallies:
            counts = tally.critical_rule_counts[kind]
            for rule, ids in critical.items():
                if ids:
                    counts[rule][0] += int(ids <= passed)
                    counts[rule][1] += 1


def cap_rule_settings(settings: Settings) -> Mapping[str, Settings]:
    """The settings under each checks.unstated_cap_rule, for the side-by-side table (none for a settings
    document written before the rule existed)."""
    if not settings.has('checks.unstated_cap_rule'):
        return {}
    return {rule: settings.replace({'checks.unstated_cap_rule': rule}) for rule in UNSTATED_CAP_RULES}


def compare_cap_rules(singles, variants, mode, tallies):
    """Under each cap rule: does the own edit pass every critical check, and does a shrunken edit outrank it."""
    own = singles.get(OWN_EDIT)
    for rule, variant in variants.items():
        critical = [check for check in score_parts(own, variant, FULL).checks if check.critical]
        mine = score_parts(own, variant, mode).utility
        theirs = {kind: score_parts(singles[kind], variant, mode).utility for kind in SHRUNKEN + SEPARATE
                  if kind in singles}
        above = {kind: value > mine and not math.isclose(value, mine) for kind, value in theirs.items()}
        for tally in tallies:
            counts = tally.cap_rule_counts[rule]
            if critical:
                counts['own_edit_passes_all_critical_checks'][0] += all(check.passed for check in critical)
                counts['own_edit_passes_all_critical_checks'][1] += 1
            shrunken = [hit for kind, hit in above.items() if kind in SHRUNKEN]
            if shrunken:
                counts['any_shrunken_above_own'][0] += any(shrunken)
                counts['any_shrunken_above_own'][1] += 1
            for kind, hit in above.items():
                counts[kind + '_above_own'][0] += hit
                counts[kind + '_above_own'][1] += 1


def reward_check(parts_list: Iterable[RewardParts], settings: Settings, mode: str = FULL) -> dict:
    """The report of proposal section 4.2 as a dictionary. See the module text for what each rate means."""
    if mode not in MODES:
        raise ValueError('mode must be one of %s' % ', '.join(MODES))
    groups: dict = defaultdict(lambda: {'label': None, 'single': {}, 'draws': []})
    for parts in parts_list:
        group = groups[group_key(parts)]
        group['label'] = parts.label
        if parts.candidate == DRAW:
            group['draws'].append(parts)
        elif parts.candidate in SINGLE_KINDS:
            if parts.candidate in group['single']:
                raise ValueError('pair %s has two %s results for one request' % (parts.pair_id, parts.candidate))
            group['single'][parts.candidate] = parts
        else:
            raise ValueError('unknown candidate kind %r (pair %s)' % (parts.candidate, parts.pair_id))

    tallies: dict = defaultdict(_Tally)
    variants = cap_rule_settings(settings)
    for group in groups.values():
        label = group['label']
        rows = [tallies[(label.role, label.wording_style or '')], tallies[(label.role, ALL)], tallies[(ALL, ALL)]]
        for tally in rows:
            tally.pairs += 1
        own = group['single'].get(OWN_EDIT)
        if own is None:
            for tally in rows:
                tally.no_own_edit += 1
            continue
        utility = {kind: score_parts(parts, settings, mode).utility for kind, parts in group['single'].items()}
        draws = [score_parts(parts, settings, mode).utility for parts in group['draws']]
        mine = utility[OWN_EDIT]
        others = [value for kind, value in utility.items() if kind != OWN_EDIT and kind not in SEPARATE] + draws

        def above(value: float) -> bool:
            return value > mine and not math.isclose(value, mine)

        # The checks are a property of the label and the bands, so they are read in full mode
        # whatever mode the ranking uses.
        checked = score_parts(own, settings, FULL)
        critical = [check for check in checked.checks if check.critical]
        compare_critical_rules(label, group['single'], settings, rows)
        compare_cap_rules(group['single'], variants, mode, rows)
        for tally in rows:
            if others:
                tally.add('own_edit_first', not any(above(value) or math.isclose(value, mine) for value in others))
                tally.add('own_edit_first_or_tied', not any(above(value) for value in others))
            if DO_NOTHING in utility:
                tally.add('do_nothing_above_own', above(utility[DO_NOTHING]))
                tally.add('do_nothing_tied_with_own', math.isclose(utility[DO_NOTHING], mine))
            shrunken = [kind for kind in SHRUNKEN if kind in utility]
            if shrunken:
                tally.add('any_shrunken_above_own', any(above(utility[kind]) for kind in shrunken))
            for kind in shrunken:
                tally.add(kind + '_above_own', above(utility[kind]))
            if OWN_OVERDONE in utility:
                tally.add('own_overdone_above_own', above(utility[OWN_OVERDONE]))
            for kind in SHRUNKEN + SEPARATE:
                if kind in group['single']:
                    # how many of these candidates were made by the check tool as CIELAB blends, not rendered
                    tally.add(kind + '_is_blend', bool(group['single'][kind].extra.get('blend')))
            if MOST_LIKELY in utility:
                tally.add('most_likely_above_own', above(utility[MOST_LIKELY]))
            if draws:
                tally.add('any_draw_above_own', any(above(value) for value in draws))
                tally.mean('share_of_draws_above_own', sum(above(value) for value in draws) / len(draws))
            if critical:
                tally.add('own_edit_passes_all_critical_checks', all(check.passed for check in critical))
            if checked.checks:
                tally.mean('share_of_own_checks_passed',
                           sum(check.passed for check in checked.checks) / len(checked.checks))
                tally.add('own_edit_has_unmeasured_check', any(check.value is None for check in checked.checks))
            for kind, value in utility.items():
                tally.mean('mean_U_' + kind, value)
            if draws:
                tally.mean('mean_U_draw', math.fsum(draws) / len(draws))

    rows_out = []
    for (role, style), tally in sorted(tallies.items(), key=lambda item: (item[0][0] == ALL, item[0][0],
                                                                         item[0][1] == ALL, item[0][1])):
        rows_out.append(dict({'role': role, 'wording_style': style}, **tally.to_json()))
    return {'mode': mode, 'settings': settings.source, 'settings_sha256': settings.sha256,
            'plan_version': settings.plan_version, 'rows': rows_out,
            'critical_rule': settings.get('checks.critical_rule') if settings.has('checks.critical_rule') else 'per_fact',
            'unstated_cap_rule': settings.unstated_cap_rule()}


COLUMNS = (('own first', 'own_edit_first'), ('do-nothing above', 'do_nothing_above_own'),
           ('shrunken above', 'any_shrunken_above_own'), ('most likely above', 'most_likely_above_own'),
           ('own passes checks', 'own_edit_passes_all_critical_checks'), ('overdone above', 'own_overdone_above_own'))


def format_report(report: Mapping[str, Any]) -> str:
    """A plain-text table of the main rates. The JSON report holds every count."""
    def cell(row, name):
        entry = row.get(name)
        if not entry or entry.get('rate') is None:
            return '-'
        return '%d of %d (%.0f%%)' % (entry['count'], entry['of'], 100 * entry['rate'])

    header = ['role', 'wording', 'pairs'] + [title for title, _ in COLUMNS]
    lines = [header]
    for row in report['rows']:
        lines.append([row['role'], row['wording_style'], str(row['pairs'])] + [cell(row, name) for _, name in COLUMNS])
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    text = ['  '.join(value.ljust(width) for value, width in zip(line, widths)).rstrip() for line in lines]
    text.extend(['', 'All critical checks passed (requests with at least one critical check):',
                 'role / wording / candidate    ' + '    '.join(CRITICAL_RULES)])
    for row in report['rows']:
        for kind, counts in row['critical_rule_comparison'].items():
            cells = [cell(counts, rule) for rule in CRITICAL_RULES]
            text.append('%s / %s / %s    %s' % (row['role'], row['wording_style'], kind, '    '.join(cells)))
    if any(row.get('cap_rule_comparison') for row in report['rows']):
        text.extend(['', 'Upper cap of a check whose request states no amount (critical rule %s):'
                     % report.get('critical_rule'),
                     'role / wording    ' + '    '.join('%s: own passes, shrunken above own, overdone above own'
                                                        % rule for rule in UNSTATED_CAP_RULES)])
        for row in report['rows']:
            rates = row.get('cap_rule_comparison') or {}
            cells = ['%s, %s, %s' % (cell(rates.get(rule, {}), 'own_edit_passes_all_critical_checks'),
                                     cell(rates.get(rule, {}), 'any_shrunken_above_own'),
                                     cell(rates.get(rule, {}), 'own_overdone_above_own')) for rule in UNSTATED_CAP_RULES]
            text.append('%s / %s    %s' % (row['role'], row['wording_style'], '    '.join(cells)))
    return '\n'.join(['reward check, mode %s, settings %s' % (report['mode'], report['settings_sha256'][:16])] + text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='The reward check of proposal section 4.2, from a reward log.')
    parser.add_argument('--log', required=True, help='reward log with one line per candidate (JSON lines, optionally .gz)')
    parser.add_argument('--settings', default=None, help='settings file to score with (default: the package\'s own)')
    parser.add_argument('--mode', choices=MODES, default=FULL)
    parser.add_argument('--json', default=None, help='also write the full report here as JSON')
    args = parser.parse_args(argv)
    settings = Settings.load(args.settings)
    report = reward_check((parts_from_record(record) for record in read_log(args.log)), settings, args.mode)
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write('\n')
    print(format_report(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
