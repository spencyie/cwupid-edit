"""H1 readings (H1_PLAN_20261115.md section 4, written before any H1 score). Standard library only.

A comparison is two examples of one panel group with different levels: panel A, one request against two candidate
images; panel B, the person's edit against two requests. It is right when the judge's z orders them as their levels
do (a tie counts half). Comparisons are grouped by category: the panel and the two labels, e.g.
"A | edit > edit 50%" or "B | exact > opposite". Intervals resample pairs (1,000 draws, seed 20261115).

    python -m training.fast.judge.h1_recount --examples EX.jsonl ... --pred NAME=PRED.jsonl[+PRED_MIRROR.jsonl] ...
        [--compare H1=D2 ...] [--quick] --out OUT.json

A run given as A+B (two prediction files) is scored on the mean z of the two (the mirrored-photo option).
--quick prints only each run's category mean (the mid-run checks).

Rule H (section 4): the candidate replaces D2 as the judge when, on the test split,
  (a) its unweighted mean over categories is at least D2's + 2.0 points, with the interval's lower bound above 0;
  (b) no category is below D2 by more than 2.0 points with its interval excluding 0;
  (c) every category is present for both judges.
Reported beside it, not ruled: each category against the 90% and 95% lines, by request kind and by pool.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random

DRAWS, SEED, POINTS = 1000, 20261115, 2.0


def _lines(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_pred(spec):
    files = spec.split('+')
    sums, counts = collections.defaultdict(float), collections.Counter()
    for f in files:
        for r in _lines(f):
            sums[r['id']] += float(r['z'])
            counts[r['id']] += 1
    return {i: sums[i] / counts[i] for i in sums if counts[i] == len(files)}


def _b_label(e):
    """Panel B's label: the wrong-request kind, or 'exact' for the request written for the edit (which may also sit in
    panel A, merged, with its panel A kind)."""
    rk = e['req_kind']
    return rk[2:].replace('_', ' ') if rk.startswith('B:') else 'exact'


def comparisons(examples):
    """[(category, pair_id, req_kind, pool, hi_id, lo_id)] for every in-group pair with different levels."""
    groups = collections.defaultdict(list)
    for e in examples:
        for g in e['groups']:
            groups[g].append(e)
    out = []
    for g, members in sorted(groups.items()):
        panel = 'A' if g.startswith('HA|') else 'B'
        for x in members:
            for y in members:
                if x['grade'] > y['grade']:
                    if panel == 'A':
                        cat = 'A | %s > %s' % (x['level_label'], y['level_label'])
                        kind = x['req_kind']
                    else:
                        cat = 'B | %s > %s' % (_b_label(x), _b_label(y))
                        kind = 'B'
                    out.append((cat, x['pair_id'], kind, x.get('pool'), x['id'], y['id']))
    return out


def score(comps, pred):
    """{category: [(pair_id, right)]} over the comparisons this judge scored."""
    out = collections.defaultdict(list)
    for cat, pair, kind, pool, hi, lo in comps:
        if hi in pred and lo in pred:
            d = pred[hi] - pred[lo]
            out[cat].append((pair, 1.0 if d > 0 else 0.5 if d == 0 else 0.0))
    return out


def share(rows):
    return 100.0 * sum(r for _, r in rows) / len(rows) if rows else None


def summary(by_cat):
    shares = {c: share(v) for c, v in by_cat.items()}
    a = [v for c, v in shares.items() if c.startswith('A |')]
    b = [v for c, v in shares.items() if c.startswith('B |')]
    return {'categories': {c: {'share': round(v, 2), 'comparisons': len(by_cat[c]), 'line_90': v >= 90, 'line_95': v >= 95}
                           for c, v in sorted(shares.items())},
            'mean_A': round(sum(a) / len(a), 2) if a else None, 'mean_B': round(sum(b) / len(b), 2) if b else None,
            'mean_all': round(sum(shares.values()) / len(shares), 2) if shares else None,
            'pooled': round(share([r for v in by_cat.values() for r in v]), 2) if by_cat else None}


def _interval(diff_by_pair, rng):
    ids = sorted(diff_by_pair)
    draws = []
    for _ in range(DRAWS):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        n = sum(diff_by_pair[i][1] for i in pick)
        draws.append(100.0 * sum(diff_by_pair[i][0] for i in pick) / n if n else 0.0)
    draws.sort()
    return [round(draws[int(0.025 * DRAWS)], 2), round(draws[int(0.975 * DRAWS) - 1], 2)]


def compare(comps, pa, pb):
    """Category by category, and the unweighted mean, A - B with pair-bootstrap intervals, over the comparisons both
    judges scored."""
    rng = random.Random(SEED)

    def right(pred, hi, lo):
        d = pred[hi] - pred[lo]
        return 1.0 if d > 0 else 0.5 if d == 0 else 0.0

    per_cat_pairs = collections.defaultdict(dict)
    totals = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for cat, pair, kind, pool, hi, lo in comps:
        if hi in pa and lo in pa and hi in pb and lo in pb:
            ra, rb = right(pa, hi, lo), right(pb, hi, lo)
            d, n = per_cat_pairs[cat].get(pair, (0.0, 0))
            per_cat_pairs[cat][pair] = (d + ra - rb, n + 1)
            t = totals[cat]
            t[0] += ra
            t[1] += rb
            t[2] += 1
    cats = sorted(set(c for c, *_ in comps))
    out = {}
    for c in cats:
        t = totals.get(c)
        if not t or not t[2]:
            out[c] = None
            continue
        out[c] = {'A': round(100 * t[0] / t[2], 2), 'B': round(100 * t[1] / t[2], 2),
                  'points': round(100 * (t[0] - t[1]) / t[2], 2), 'comparisons': t[2],
                  'interval95': _interval(per_cat_pairs[c], rng)}
    # The unweighted mean over categories, resampling pairs jointly across categories.
    pairs = sorted({p for both in per_cat_pairs.values() for p in both})
    cat_items = [list(per_cat_pairs[c].items()) for c in cats if per_cat_pairs.get(c)]

    def mean_diff(weight):
        vals = []
        for items in cat_items:
            d = n = 0.0
            for p, (dp, np_) in items:
                w = weight(p)
                if w:
                    d += w * dp
                    n += w * np_
            if n:
                vals.append(100.0 * d / n)
        return sum(vals) / len(vals) if vals else 0.0

    draws = []
    for _ in range(DRAWS if pairs else 0):
        picks = collections.Counter(rng.choices(pairs, k=len(pairs)))
        draws.append(mean_diff(picks.get))
    draws = sorted(draws) or [0.0]
    point = mean_diff(lambda p: 1)
    shown = [v for v in out.values() if v]
    mean = {'A': round(sum(v['A'] for v in shown) / len(shown), 2) if shown else None,
            'B': round(sum(v['B'] for v in shown) / len(shown), 2) if shown else None, 'points': round(point, 2),
            'interval95': [round(draws[int(0.025 * len(draws))], 2), round(draws[int(0.975 * len(draws)) - 1], 2)]}
    failing_b = [c for c, v in out.items() if v and v['points'] < -POINTS and v['interval95'][1] < 0]
    present = all(out[c] for c in cats)
    rule = {'Ha_mean_at_least_2_above_lower_bound_above_0': mean['points'] >= POINTS and mean['interval95'][0] > 0,
            'Hb_no_category_below_by_more_than_2_interval_excluding_0': not failing_b,
            'Hc_every_category_present': present, 'categories_failing_Hb': failing_b}
    rule['A_replaces_B'] = rule['Ha_mean_at_least_2_above_lower_bound_above_0'] and not failing_b and present
    return {'categories': out, 'mean': mean, 'rule_H': rule}


def by(comps, pred, index):
    groups = collections.defaultdict(list)
    for c in comps:
        groups[c[index]].append(c)
    return {k: summary(score(v, pred)) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', nargs='+', required=True)
    ap.add_argument('--pred', action='append', required=True, help='NAME=FILE or NAME=FILE+MIRRORED_FILE')
    ap.add_argument('--compare', action='append', default=[], help='A=B')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    examples = [e for path in a.examples for e in _lines(path)]
    comps = comparisons(examples)
    preds = {}
    for spec in a.pred:
        name, files = spec.split('=', 1)
        preds[name] = load_pred(files)
    if a.quick:
        print(json.dumps({name: summary(score(comps, p))['mean_all'] for name, p in preds.items()}))
        return 0
    out = {'version': 'h1-recount-v1', 'comparisons': len(comps), 'runs': {}, 'compare': {}}
    for name, p in preds.items():
        out['runs'][name] = {'summary': summary(score(comps, p)), 'by_request_kind': by(comps, p, 2), 'by_pool': by(comps, p, 3)}
    for spec in a.compare:
        x, y = spec.split('=')
        out['compare']['%s_vs_%s' % (x, y)] = compare(comps, preds[x], preds[y])
    if a.out:
        with open(a.out, 'w') as handle:
            json.dump(out, handle, indent=1, sort_keys=True)
    for name, r in out['runs'].items():
        s = r['summary']
        print(name, 'mean %.2f (A %.2f, B %.2f)' % (s['mean_all'], s['mean_A'] or 0, s['mean_B'] or 0))
    for name, c in out['compare'].items():
        print(name, json.dumps(c['mean']), 'replaces:', c['rule_H']['A_replaces_B'], c['rule_H']['categories_failing_Hb'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
