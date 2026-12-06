"""The tests of DESIGN.md section 8, recomputed from per-example predictions. Standard library only.

  python3 -m training.fast.judge.metrics --examples EXAMPLES_heldout.jsonl --pred RUN/PRED_items.jsonl \
      [--pred-noitems RUN/PRED_noitems.jsonl] [--subsample E4B_SUBSAMPLE_500.json] --out RUN/METRICS.json

Every rule is the one written in DESIGN.md before any result existed:
  accept        the judge accepts a candidate when its expected grade is at least 3.0
  T1            the frozen-judge test: balanced accuracy = mean of the three per-kind accuracies
  T2            request swap: is the own request scored above the opposite one / an unrelated one graded <= 2
  T3            within every held-out group, over member pairs with different measured grades: is the higher
                grade scored higher (ties count half)
  T4            2x2 groups: is score(A,Ra) + score(B,Rb) above score(A,Rb) + score(B,Ra)
  T7            per requirement, three-way accuracy (fulfilled / partial / not)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

ACCEPT_AT = 3.0
HUMAN_MADE = ('human', 'sibling', 'transplant', 'source')
ITEM_CLASSES = ('met', 'under', 'over', 'absent', 'reversed')
THREE = {'met': 'fulfilled', 'under': 'partial', 'over': 'partial', 'absent': 'not', 'reversed': 'not'}
E4_KINDS = ('human', 'source', 'flipped')
INTERACTION_MIN = 2


def read(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def rate(right, total):
    return None if not total else round(right / total, 4)


def _wins(a, b):
    return 1.0 if a > b else 0.5 if a == b else 0.0


def e4(examples, pred, pairs=None):
    """T1. Returns per-kind accuracy, the balanced accuracy and counts."""
    by_kind = {k: [0, 0] for k in E4_KINDS}
    for example in examples:
        kind = example.get('e4_kind')
        if kind is None or example['id'] not in pred or (pairs is not None and example['pair_id'] not in pairs):
            continue
        accepts = pred[example['id']]['grade'] >= ACCEPT_AT
        by_kind[kind][0] += accepts == (example['e4_expected'] == 'follows')
        by_kind[kind][1] += 1
    rates = {k: rate(*v) for k, v in by_kind.items()}
    known = [r for r in rates.values() if r is not None]
    return {'by_kind': rates, 'packets': {k: v[1] for k, v in by_kind.items()},
            'balanced_accuracy': round(sum(known) / len(known), 4) if known else None}


def e4_by_role(examples, pred):
    out = {}
    for role in sorted({e.get('e4_role') for e in examples if e.get('e4_kind')}):
        out[role] = e4([e for e in examples if e.get('e4_role') == role], pred)
    return out


def e4_measurement(examples):
    """The measurement code's own verdict on the frozen-judge test (accept at measured grade >= 3)."""
    by_kind = {k: [0, 0, 0] for k in E4_KINDS}
    for example in examples:
        kind = example.get('e4_kind')
        if kind is None:
            continue
        by_kind[kind][2] += 1
        if example.get('grade') is None:
            continue
        by_kind[kind][0] += (example['grade'] >= ACCEPT_AT) == (example['e4_expected'] == 'follows')
        by_kind[kind][1] += 1
    rates = {k: rate(v[0], v[1]) for k, v in by_kind.items()}
    known = [r for r in rates.values() if r is not None]
    return {'by_kind': rates, 'graded': {k: v[1] for k, v in by_kind.items()}, 'packets': {k: v[2] for k, v in by_kind.items()},
            'balanced_accuracy_where_graded': round(sum(known) / len(known), 4) if known else None}


def measured_requests(examples, pred):
    """T1b: the same three candidate kinds under the measured (visibility-checked) request."""
    expected = {'human': True, 'source': False, 'flipped': False}
    by_kind = {k: [0, 0] for k in expected}
    for example in examples:
        if example.get('e4_kind') or example['req_kind'] != 'own' or example['cand_kind'] not in expected \
                or example['role'] in ('none', 'open') or example['id'] not in pred:
            continue
        accepts = pred[example['id']]['grade'] >= ACCEPT_AT
        by_kind[example['cand_kind']][0] += accepts == expected[example['cand_kind']]
        by_kind[example['cand_kind']][1] += 1
    rates = {k: rate(*v) for k, v in by_kind.items()}
    known = [r for r in rates.values() if r is not None]
    return {'by_kind': rates, 'packets': {k: v[1] for k, v in by_kind.items()},
            'balanced_accuracy': round(sum(known) / len(known), 4) if known else None}


def request_swap(examples, pred, own_grade_min=None):
    """T2. own_grade_min: also require the own request's measured grade to be at least this (secondary)."""
    own, others = {}, defaultdict(list)
    for example in examples:
        if example.get('e4_kind') or example['cid'] != 'human' or example['id'] not in pred:
            continue
        if example['req_kind'] == 'own':
            own[example['pair_id']] = example
        elif example['req_kind'] in ('opposite', 'unrelated'):
            others[example['pair_id']].append(example)
    out = {}
    for kind in ('opposite', 'unrelated'):
        right, total = 0.0, 0
        for pair, mine in own.items():
            if mine['role'] in ('none', 'open'):
                continue
            if own_grade_min is not None and (mine.get('grade') is None or mine['grade'] < own_grade_min):
                continue
            for other in others.get(pair, []):
                if other['req_kind'] != kind:
                    continue
                if kind == 'unrelated' and (other.get('grade') is None or other['grade'] > 2):
                    continue
                right += _wins(pred[mine['id']]['z'], pred[other['id']]['z'])
                total += 1
        out[kind] = {'accuracy': rate(right, total), 'pairs': total}
    return out


def _group_members(examples, pred, prefixes=('G1|', 'G1n|', 'G2|', 'G3|')):
    groups = defaultdict(list)
    for example in examples:
        if example.get('e4_kind') or example.get('grade') is None or example['id'] not in pred:
            continue
        for group in example['groups']:
            if group.startswith(prefixes):
                groups[group].append(example)
    return groups


def ranking(examples, pred):
    """T3: pairwise accuracy within groups, overall and by slice; pooled rank correlation."""
    seen = set()
    tallies = defaultdict(lambda: [0.0, 0])
    for group, members in _group_members(examples, pred).items():
        kind = group.split('|')[0]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if a['grade'] == b['grade']:
                    continue
                key = (a['id'], b['id']) if a['id'] < b['id'] else (b['id'], a['id'])
                if key in seen:
                    continue
                seen.add(key)
                hi, lo = (a, b) if a['grade'] > b['grade'] else (b, a)
                win = _wins(pred[hi['id']]['z'], pred[lo['id']]['z'])
                slices = ['overall', 'group_' + kind, 'gap_%d' % (hi['grade'] - lo['grade'])]
                if hi['cand_kind'] in HUMAN_MADE and lo['cand_kind'] in HUMAN_MADE:
                    slices.append('human_made_only')
                if hi['id'].split('|')[1] == lo['id'].split('|')[1]:
                    slices.append('same_edit_varied_request')
                elif hi['request'] == lo['request']:
                    slices.append('same_request_varied_edit')
                    slices.append('same_request:%s_vs_%s' % tuple(sorted((hi['cand_kind'], lo['cand_kind']))))
                for name in slices:
                    tallies[name][0] += win
                    tallies[name][1] += 1
    out = {name: {'accuracy': rate(*v), 'pairs': v[1]} for name, v in sorted(tallies.items())}
    graded = [e for e in examples if not e.get('e4_kind') and e.get('grade') is not None and e['id'] in pred]
    out['rank_correlation'] = spearman([pred[e['id']]['grade'] for e in graded], [e['grade'] for e in graded])
    out['graded_examples'] = len(graded)
    confusion = defaultdict(Counter)
    for e in graded:
        confusion[e['grade']][min(5, max(1, int(round(pred[e['id']]['grade']))))] += 1
    out['confusion_measured_by_predicted'] = {str(g): dict(sorted(c.items())) for g, c in sorted(confusion.items())}
    out['exact_grade_accuracy'] = rate(sum(c[g] for g, c in confusion.items()), len(graded))
    out['within_one_grade'] = rate(sum(n for g, c in confusion.items() for p, n in c.items() if abs(p - g) <= 1), len(graded))
    return out


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx, vy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return None if vx == 0 or vy == 0 else round(cov / (vx * vy) ** 0.5, 4)


def two_by_two(examples, pred):
    """T4 over groups whose measured interaction is at least 2 grades."""
    groups = defaultdict(list)
    for example in examples:
        for group, value in (example.get('interaction') or {}).items():
            if value >= INTERACTION_MIN and example['id'] in pred:
                groups[group].append(example)
    tallies = defaultdict(lambda: [0.0, 0, 0])
    for group, members in groups.items():
        if len(members) != 4:
            continue
        cell = {}
        for m in members:
            cell[(m['cid'] == 'human', m['req_kind'] == 'own')] = pred[m['id']]['z']
        if len(cell) != 4:
            continue
        diagonal = cell[(True, True)] + cell[(False, False)]
        crossed = cell[(True, False)] + cell[(False, True)]
        strict = (cell[(True, True)] > cell[(True, False)] and cell[(True, True)] > cell[(False, True)]
                  and cell[(False, False)] > cell[(True, False)] and cell[(False, False)] > cell[(False, True)])
        for name in ('all', group.split('|')[2].rstrip('0123456789')):
            tallies[name][0] += _wins(diagonal, crossed)
            tallies[name][1] += 1
            tallies[name][2] += strict
    return {name: {'interaction_accuracy': rate(v[0], v[1]), 'all_four_orders_right': rate(v[2], v[1]), 'groups': v[1]}
            for name, v in sorted(tallies.items())}


def items(examples, pred):
    """T7 from the predictions made WITH the clause list."""
    right, total = 0, 0
    family = defaultdict(lambda: [0, 0])
    truth_counts, confusion = Counter(), defaultdict(Counter)
    for example in examples:
        record = pred.get(example['id'])
        outcomes = example.get('clause_outcomes')
        if example.get('e4_kind') or record is None or not outcomes or not record.get('items'):
            continue
        for index, (outcome, probabilities) in enumerate(zip(outcomes, record['items'])):
            if outcome not in THREE:
                continue
            guess = THREE[ITEM_CLASSES[max(range(len(probabilities)), key=probabilities.__getitem__)]]
            ok = guess == THREE[outcome]
            right += ok
            total += 1
            truth_counts[THREE[outcome]] += 1
            confusion[THREE[outcome]][guess] += 1
            for attribute in (example.get('clause_attrs') or [[]] * (index + 1))[index]:
                family[attribute][0] += ok
                family[attribute][1] += 1
    return {'three_way_accuracy': rate(right, total), 'items': total, 'truth': dict(truth_counts),
            'confusion_truth_by_guess': {k: dict(v) for k, v in confusion.items()},
            'by_attribute': {a: {'accuracy': rate(*v), 'items': v[1]} for a, v in sorted(family.items(), key=lambda kv: -kv[1][1])}}


def e4_records(examples, pred):
    """The frozen-judge test's packets as {'pair_id', 'kind', 'correct'} under the accept rule."""
    out = []
    for example in examples:
        if example.get('e4_kind') and example['id'] in pred:
            accepts = pred[example['id']]['grade'] >= ACCEPT_AT
            out.append({'pair_id': example['pair_id'], 'kind': example['e4_kind'],
                        'correct': accepts == (example['e4_expected'] == 'follows')})
    return out


def measured_records(examples, pred):
    """The same three candidate kinds under the measured request (T1b), as records for the subset split."""
    expected = {'human': True, 'source': False, 'flipped': False}
    out = []
    for example in examples:
        if example.get('e4_kind') or example['req_kind'] != 'own' or example['cand_kind'] not in expected \
                or example['role'] in ('none', 'open') or example['id'] not in pred:
            continue
        accepts = pred[example['id']]['grade'] >= ACCEPT_AT
        out.append({'pair_id': example['pair_id'], 'kind': example['cand_kind'], 'correct': accepts == expected[example['cand_kind']]})
    return out


def all_metrics(examples, pred, pred_noitems=None, subsample=None, subsets=None):
    out = {'T1_e4': e4(examples, pred), 'T1_e4_by_role': e4_by_role(examples, pred),
           'T1b_measurement_ceiling': e4_measurement(examples), 'T1b_measured_requests': measured_requests(examples, pred),
           'T2_request_swap': request_swap(examples, pred),
           'T2_request_swap_own_grade_4_plus': request_swap(examples, pred, own_grade_min=4),
           'T3_ranking': ranking(examples, pred), 'T4_two_by_two': two_by_two(examples, pred), 'T7_items': items(examples, pred),
           'predictions': len(pred), 'examples': len(examples)}
    if subsample is not None:
        out['T1b_e4_500_subsample'] = e4(examples, pred, set(subsample))
    if subsets is not None:                                 # DESIGN amendment A6
        from .e4_subsets import by_subset
        out['A6_T1_by_request_visibility'] = by_subset(e4_records(examples, pred), subsets)
        out['A6_T1b_measured_requests_by_request_visibility'] = by_subset(measured_records(examples, pred), subsets)
        if pred_noitems is not None:
            out['A6_T1_no_clause_list_by_request_visibility'] = by_subset(e4_records(examples, pred_noitems), subsets)
    if pred_noitems is not None:
        out['no_clause_list'] = {'T1_e4': e4(examples, pred_noitems), 'T2_request_swap': request_swap(examples, pred_noitems),
                                 'T3_ranking': {k: v for k, v in ranking(examples, pred_noitems).items()
                                                if k in ('overall', 'human_made_only', 'gap_1', 'rank_correlation')},
                                 'T4_two_by_two': two_by_two(examples, pred_noitems)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--pred-noitems', default=None)
    ap.add_argument('--subsample', default=None)
    ap.add_argument('--subsets', default=None, help='e4_subsets.py output (DESIGN amendment A6)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    examples = read(a.examples)
    pred = {r['id']: r for r in read(a.pred)}
    noitems = {r['id']: r for r in read(a.pred_noitems)} if a.pred_noitems else None
    subsample = json.load(open(a.subsample))['pairs'] if a.subsample else None
    subsets = json.load(open(a.subsets)) if a.subsets else None
    result = all_metrics(examples, pred, noitems, subsample, subsets)
    with open(a.out, 'w') as handle:
        json.dump(result, handle, indent=1)
    brief = {'T1': result['T1_e4']['balanced_accuracy'], 'T2': {k: v['accuracy'] for k, v in result['T2_request_swap'].items()},
             'T3': result['T3_ranking'].get('overall', {}).get('accuracy'), 'T4': result['T4_two_by_two'].get('all', {}).get('interaction_accuracy'),
             'T7': result['T7_items']['three_way_accuracy']}
    print(json.dumps(brief))


if __name__ == '__main__':
    main()
