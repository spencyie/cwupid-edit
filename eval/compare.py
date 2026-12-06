"""Builds the grid from the score files (grid RULES.md): the mean of each score for each model, and paired differences.
Only tasks that every model in that set has a score for are used; the rest are listed. Runs only once everything is in.
    python compare.py TASKS_GRID.json SCORES.jsonl [SCORES.jsonl ...] --out RESULT.json"""
import collections, json, sys
from pathlib import Path
import numpy as np
METRICS = {'l1': -1, 'l2': -1, 'psnr': 1, 'ssim': 1, 'lpips': -1}; SEED, B = 20261129, 10000; MODELS = ('ours', 'jarvisevo', 'no_edit')


def paired(a, b, sign, groups):
    """Mean difference a - b and its 95% interval. Tasks that share a photo are resampled together."""
    d = np.asarray(a) - np.asarray(b); g = collections.defaultdict(list)
    for i, k in enumerate(groups): g[k].append(i)
    s = np.array([d[v].sum() for v in g.values()]); n = np.array([len(v) for v in g.values()]); rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(s), (B, len(s))); m = s[pick].sum(1) / n[pick].sum(1); lo, hi = np.percentile(m, [2.5, 97.5])
    return {'difference': float(d.mean()), 'ci95': [float(lo), float(hi)], 'better': ('first' if lo * sign > 0 and hi * sign > 0 else 'second' if lo * sign < 0 and hi * sign < 0 else 'no clear difference')}


def verdict(c, metrics):
    b = [c[m]['better'] for m in metrics]
    return 'first' if set(b) == {'first'} else 'second' if set(b) == {'second'} else 'mixed' if {'first', 'second'} <= set(b) else 'no clear difference'


def main():
    files = sys.argv[2:sys.argv.index('--out')]; out = Path(sys.argv[sys.argv.index('--out') + 1]); tasks = {t['id']: t for t in json.loads(Path(sys.argv[1]).read_text())}
    got, dup = collections.defaultdict(dict), collections.defaultdict(list)
    for f in files:
        for r in map(json.loads, Path(f).read_text().splitlines()):
            assert r['id'] in tasks, r['id']; dup[(r['model'], r['id'])].append(r); got[r['set']].setdefault(r['id'], {})[r['model']] = r
    both = [v for (m, _), v in dup.items() if len(v) > 1]; assert all(m == 'no_edit' for (m, _), v in dup.items() if len(v) > 1), 'a model was scored twice'
    res = {'boxes_agree_on_no_edit': {'tasks': len(both), 'largest_difference': {k: max((max(x[k] for x in v) - min(x[k] for x in v) for v in both), default=None) for k in METRICS}}, 'sets': {}}
    for s, rows in sorted(got.items()):
        want = {i for i, t in tasks.items() if t['set'] == s}; ids = sorted(i for i in want if set(rows.get(i, {})) >= set(MODELS))
        if not ids: continue
        group = [tasks[i]['prepared_sha256'] for i in ids]; v = {m: {k: [rows[i][m][k] for i in ids] for k in METRICS} for m in MODELS}
        cmp = {'%s vs %s' % (a, b): {k: paired(v[a][k], v[b][k], sg, group) for k, sg in METRICS.items()} for a, b in (('ours', 'jarvisevo'), ('ours', 'no_edit'), ('jarvisevo', 'no_edit'))}
        res['sets'][s] = {'tasks_planned': len(want), 'tasks_compared': len(ids), 'not_compared': sorted(want - set(ids)), 'different_photos': len(set(group)),
                          'fallback_to_original': {m: sum(rows[i][m]['fallback'] for i in ids) for m in MODELS if m != 'no_edit'}, 'means': {m: {k: float(np.mean(x)) for k, x in v[m].items()} for m in MODELS},
                          'differences': cmp, 'verdict': {n: verdict(c, ('l1', 'l2') if s != 'fivek' else tuple(METRICS)) for n, c in cmp.items()}}
    out.write_text(json.dumps(res, indent=1)); print('saved', out, {s: x['tasks_compared'] for s, x in res['sets'].items()})


if __name__ == '__main__': main()
