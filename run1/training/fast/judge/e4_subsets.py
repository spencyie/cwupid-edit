"""DESIGN amendment A6: split the frozen-judge test's pairs by whether every item of the program-derived
request is confirmed by the labeling session's measured sheet. Standard library only.

  subsets   {pair_id: {'role', 'items', 'confirmed', 'all_confirmed', 'outcomes'}} for every pair whose seed-0
            request has items (the 1,920 pairs of the test), from the manifest and the measurement records.
  frozen    balanced accuracy of the frozen judges' stored verdicts (results_20261111_e4/VERDICTS_*.jsonl,
            branch claude/step1-frozen-control-20261111) on all pairs, the confirmed subset and the rest.

  python3 -m training.fast.judge.e4_subsets subsets --manifest heldout.jsonl.gz --measurements M.jsonl.gz --out SUBSETS.json
  python3 -m training.fast.judge.e4_subsets frozen --subsets SUBSETS.json --verdicts V1.jsonl V2.jsonl --out FROZEN.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter

from .vendor import fact_sheet as fs
from .vendor import measured_sheet as ms

KINDS = ('human', 'source', 'flipped')
ROLES = ('general', 'specific', 'selective', 'numeric')
NUMERIC_NAME = {label: (op, param) for op, param, label in fs.NUMERIC}


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def item_outcome(fact, direction, colour=None):
    """confirmed, or why not, for one stated item against its measured fact."""
    if fact is None:
        return 'no_fact'
    if not fact.get('wordable'):
        return fact.get('status') or 'not_wordable'
    if fact['attribute'] == 'monochrome':
        return 'confirmed'
    if fact['attribute'] == 'tint_colour':
        return 'confirmed' if fact.get('colour_worded') == colour else 'visible_other_colour'
    return 'confirmed' if fact['direction_measured'] == direction else 'visible_other_direction'


def pair_subset(row, record):
    label = fs.build_label(row, seed=0)
    if label['role'] not in ROLES:
        return None
    sheet = ms.build_measured_sheet(row, record)
    measured = {f['id']: f for f in sheet['facts'] if f.get('origin') == 'program'}
    program = {f['id']: f for f in label['fact_sheet']['facts']}
    outcomes = []
    for exact in label.get('exact') or []:
        op, param = NUMERIC_NAME[exact['parameter']]
        fact = next((f for f in measured.values() if any(s['op'] == op and s.get('param') == param and 'target' not in s
                                                          for s in f.get('sources', []))), None)
        outcomes.append(item_outcome(fact, fact['program_direction'] if fact else 0, (fact or {}).get('colour')))
    for requirement in label['requirements']:
        outcomes.append(item_outcome(measured.get(requirement['fact']), requirement['direction'],
                                     program[requirement['fact']].get('colour')))
    if not outcomes:
        return None
    confirmed = sum(o == 'confirmed' for o in outcomes)
    return {'role': label['role'], 'items': len(outcomes), 'confirmed': confirmed,
            'all_confirmed': confirmed == len(outcomes), 'outcomes': dict(Counter(outcomes))}


def subsets(manifest, measurements):
    rows = {}
    for line in _open(manifest):
        if line.strip():
            row = json.loads(line)
            rows[row['pair_id']] = row
    out = {}
    for line in _open(measurements):
        record = json.loads(line)
        row = rows.get(record.get('pair_id'))
        if row is None:
            continue
        entry = pair_subset(row, record)
        if entry is not None:
            out[row['pair_id']] = entry
    return out


def balanced(records, pairs=None):
    """records: [{'pair_id', 'kind', 'correct'}]. Mean of the three per-kind accuracies."""
    tally = {k: [0, 0] for k in KINDS}
    for r in records:
        if pairs is not None and r['pair_id'] not in pairs:
            continue
        tally[r['kind']][0] += bool(r['correct'])
        tally[r['kind']][1] += 1
    rates = {k: (round(v[0] / v[1], 4) if v[1] else None) for k, v in tally.items()}
    known = [x for x in rates.values() if x is not None]
    return {'by_kind': rates, 'packets': {k: v[1] for k, v in tally.items()},
            'balanced_accuracy': round(sum(known) / len(known), 4) if known else None}


def by_subset(records, table):
    confirmed = {p for p, e in table.items() if e['all_confirmed']}
    rest = set(table) - confirmed
    return {'all': balanced(records, set(table)), 'confirmed': balanced(records, confirmed), 'rest': balanced(records, rest),
            'pairs': {'all': len(table), 'confirmed': len(confirmed), 'rest': len(rest)}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('subsets', 'frozen'))
    ap.add_argument('--manifest')
    ap.add_argument('--measurements')
    ap.add_argument('--subsets')
    ap.add_argument('--verdicts', nargs='*')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.command == 'subsets':
        table = subsets(a.manifest, a.measurements)
        json.dump(table, open(a.out, 'w'))
        outcomes = Counter()
        for entry in table.values():
            outcomes.update(entry['outcomes'])
        print(json.dumps({'pairs': len(table), 'all_confirmed': sum(e['all_confirmed'] for e in table.values()),
                          'items': sum(e['items'] for e in table.values()), 'item_outcomes': dict(outcomes),
                          'by_role': {role: [sum(e['all_confirmed'] for e in table.values() if e['role'] == role),
                                             sum(e['role'] == role for e in table.values())] for role in ROLES}}))
    else:
        table = json.load(open(a.subsets))
        result = {}
        for path in a.verdicts:
            records = []
            for line in open(path):
                if line.strip():
                    r = json.loads(line)
                    records.append({'pair_id': r['pair_id'], 'kind': r['kind'], 'correct': r['verdict'] == r['expected']})
            name = path.split('VERDICTS_')[-1].rsplit('.jsonl', 1)[0]
            result[name] = by_subset(records, table)
        json.dump(result, open(a.out, 'w'), indent=1)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
