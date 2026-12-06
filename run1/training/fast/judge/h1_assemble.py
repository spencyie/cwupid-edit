"""H1: the judge's examples from human requests (owner, 15 Nov; H1_PLAN_20261115.md). Standard library only.

Two panels per pair, at the levels whose order the owner approved ("Order looks right", DECISION_LOG "Judge level
order, 15 Nov"). Every level NUMBER is a PLACEHOLDER; the order is what the ranking loss uses.

  A. one request against the pair's existing candidate renders (as the earlier judges' candidates: the person's edit,
     weaker versions, the edit with one unrequested change, one requested change reversed, everything reversed,
     unedited). Requests: the v2.4 human requests (stage 1) and, for about a tenth of the examples, the old rigid
     photo-worded request (owner: "drop that down to 10").
  B. the person's edit against requests that are wrong in set ways (stage 2: Luna wrote them from one stage-1 base),
     plus a base request written for a different photo.

    python -m training.fast.judge.h1_assemble --pairs H1_PAIRS.jsonl.gz --split train --raw RAW.jsonl ... \
        --stage1 RESULTS_STAGE1.jsonl.gz --stage2 RESULTS_STAGE2.jsonl.gz --old OLD.jsonl ... --out EXAMPLES.jsonl \
        --report REPORT.json [--all-kinds]

--split dev / test: the first DEV_PAIRS test pairs in hashed order, then the next TEST_PAIRS (the rest are unused). --all-kinds puts
every human kind (and the old request) into panel A, as the dev and test files do; training samples two kinds a pair.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re

from .candidates import TIMID
from .label import h

VERSION = 'h1-assemble-v1'
KINDS = ('feeling', 'scene', 'vision', 'plain')
WRONG = ('amount_off', 'extra_change', 'main_missing', 'one_reversed', 'opposite')
DEV_PAIRS = 400                   # PLACEHOLDER: test pairs set aside for the mid-run checks and the checkpoint choice
TEST_PAIRS = 4000                 # PLACEHOLDER: test pairs scored at the end (scoring time: about 25 min a judge)
TRAIN_KINDS_PER_PAIR = 2          # PLACEHOLDER: panel A requests a training pair gets (about D4's size; owner: "Alright")
OLD_PAIR_SHARE = 0.30             # PLACEHOLDER: training pairs whose second panel A request is the old one (~10% of examples)
# PLACEHOLDER level numbers (owner approved the order only).
LEVEL_B = {'exact': 5, 'amount_off': 3, 'extra_change': 3, 'main_missing': 2, 'one_reversed': 2, 'opposite': 1, 'unrelated': 1}
_OPACITY = re.compile(r'^opacity_(\d+)$')


def candidate_level(pair_id, cid, kind):
    """(level, label) of one candidate for a request written for the person's edit, or None to leave it out."""
    if kind == 'human':
        return 5, 'edit'
    if kind == 'timid':
        factor = TIMID[h(pair_id, 'timid') % len(TIMID)]
        return (3, 'edit 50%') if factor >= 0.5 else (2, 'edit 25%')
    m = _OPACITY.match(cid)
    if kind == 'opacity' and m:
        v = int(m.group(1)) / 100.0
        if v > 1.2:
            return 3, 'overdone %d%%' % round(100 * v)
        if v >= 0.65:
            return 4, 'edit %d%%' % round(100 * v)
        if v >= 0.4:
            return 3, 'edit %d%%' % round(100 * v)
        return 2, 'edit %d%%' % round(100 * v)
    if kind == 'extra' and cid == 'extra':
        return 3, 'edit + unrequested change'
    if kind == 'single':
        return 2, 'one change reversed'
    if kind == 'source':
        return 1, 'unedited'
    if kind == 'flipped':
        return 1, 'reversed'
    return None                   # mixed, globalised, sibling, transplant, e4: not in this run


def _lines(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def split_of(row, test_rank):
    """train; dev (the first DEV_PAIRS test pairs in hashed order); test (the next TEST_PAIRS); or unused."""
    if row['split'] == 'train':
        return 'train'
    rank = test_rank[row['pair_id']]
    if rank < DEV_PAIRS:
        return 'dev'
    return 'test' if rank < DEV_PAIRS + TEST_PAIRS else 'unused'


def test_ranks(rows):
    order = sorted((r['pair_id'] for r in rows if r['split'] != 'train'), key=lambda p: h('h1-dev', p))
    return {p: i for i, p in enumerate(order)}


def catalogue(raw_paths, wanted):
    """{pair_id: {cid: {'image', 'original', 'kind', 'photo'}}} from raw example files, first sighting wins."""
    out = collections.defaultdict(dict)
    for path in raw_paths:
        for e in _lines(path):
            p = e.get('pair_id')
            if p not in wanted or e['cid'] in out[p] or not e.get('image') or not e.get('original'):
                continue
            out[p][e['cid']] = {'image': e['image'], 'original': e['original'], 'kind': e.get('cand_kind'), 'photo': e.get('photo')}
    for p, cands in out.items():   # the unedited photo as a candidate where a file has no 'source' row (heldout_ladders)
        if 'source' not in cands and cands:
            any_c = next(iter(cands.values()))
            cands['source'] = {'image': any_c['original'], 'original': any_c['original'], 'kind': 'source', 'photo': any_c['photo']}
    return dict(out)


def old_requests(paths, wanted):
    """{pair_id: request} the old rigid photo-worded request written for the person's edit (the closer kept)."""
    out, rank = {}, {}
    for path in paths:
        for e in _lines(path):
            p = e.get('pair_id')
            if p not in wanted or e.get('cand_kind') != 'human' or e.get('wording') != 'photo':
                continue
            order = {'L:exact': 0, 'own': 1}.get(e.get('req_kind'), 9)
            if order < 9 and (p not in out or order < rank[p]):
                out[p], rank[p] = e['request'], order
    return out


def build(pairs, cat, stage1, stage2, old, all_kinds):
    """The examples of one split, and counts."""
    examples, counts = [], collections.Counter()
    bases = {p: r['messages'][s2['base_kind']] for p, r in stage1.items() for s2 in [stage2.get(p)] if s2}
    ordered = sorted(pairs, key=lambda r: h('h1-order', r['pair_id']))
    by_photo = {r['pair_id']: r['before_sha256'] for r in ordered}
    pool = [p for p in (r['pair_id'] for r in ordered) if p in bases]
    where = {p: i for i, p in enumerate(pool)}

    def unrelated(p, photo):
        """Another pair's base request, from a different photo: a hashed step through the pool (linear time)."""
        if len(pool) < 2:
            return None
        start = where.get(p, h('h1-unrelated', p) % len(pool))
        step = 1 + h('h1-unrelated', p) % (len(pool) - 1)
        for k in range(1, 51):
            q = pool[(start + k * step) % len(pool)]
            if q != p and by_photo.get(q) != photo:
                return q
        return None
    for r in ordered:
        p = r['pair_id']
        s1 = stage1.get(p)
        cands = cat.get(p, {})
        if not s1 or 'human' not in cands:
            counts['pairs_skipped_no_labels_or_edit'] += 1
            continue
        good = [k for k in KINDS if k not in s1.get('flagged_kinds', ())]
        if all_kinds:
            chosen = [(k, s1['messages'][k]) for k in good] + ([('old', old[p])] if p in old else [])
        else:
            picks = sorted(good, key=lambda k: h('h1-kind', p, k))[:TRAIN_KINDS_PER_PAIR]
            chosen = [(k, s1['messages'][k]) for k in picks]
            if p in old and len(chosen) == TRAIN_KINDS_PER_PAIR and h('h1-old', p) % 1000 < OLD_PAIR_SHARE * 1000:
                chosen[-1] = ('old', old[p])
        merged = {}

        def add(cid, request, req_kind, level, label, group, panel):
            key = (cid, request)
            c = cands[cid]
            if key in merged:
                e = merged[key]
                e['groups'].append(group)
                e['panels'] = sorted(set(e['panels']) | {panel})
                return
            e = {'id': '%s|%s|%s' % (p, cid, h('h1-req', request) % 10 ** 10), 'pair_id': p, 'photo': c.get('photo') or r['before_sha256'],
                 'cid': cid, 'cand_kind': c['kind'], 'image': c['image'], 'original': c['original'],
                 'request': request, 'req_kind': req_kind, 'grade': level, 'lo': level, 'hi': level, 'level_label': label,
                 'groups': [group], 'ladder_id': group, 'panels': [panel], 'no_items': True, 'clauses': [], 'change': [None] * 9,
                 'wording': 'old' if req_kind == 'O:old' else 'human', 'text_source': 'luna', 'pool': r['pool'],
                 'version': VERSION}
            merged[key] = e
            examples.append(e)

        for kind, request in chosen:
            group = 'HA|%s|%s' % (p, kind)
            for cid, c in sorted(cands.items()):
                lv = candidate_level(p, cid, c['kind'])
                if lv:
                    add(cid, request, ('O:old' if kind == 'old' else 'H:' + kind), lv[0], lv[1], group, 'A')
        s2 = stage2.get(p)
        if s2 and s2['base_kind'] not in s1.get('flagged_kinds', ()):
            group = 'HB|%s' % p
            base = bases[p]
            add('human', base, 'B:exact', LEVEL_B['exact'], 'written for this edit', group, 'B')
            for w in WRONG:
                text = (s2.get('variants') or {}).get(w)
                if text and w not in s2.get('flagged', ()):
                    add('human', text, 'B:' + w, LEVEL_B[w], w.replace('_', ' '), group, 'B')
            other = unrelated(p, r['before_sha256'])
            if other:
                add('human', bases[other], 'B:unrelated', LEVEL_B['unrelated'], 'written for another photo', group, 'B')
        counts['pairs'] += 1
    for e in examples:
        counts['examples'] += 1
        counts['req|' + e['req_kind']] += 1
        counts['level|%d' % e['grade']] += 1
        counts['panel|' + '+'.join(e['panels'])] += 1
        counts['cand|' + e['cand_kind']] += 1
    counts['old_share_of_examples'] = round(sum(e['req_kind'] == 'O:old' for e in examples) / max(len(examples), 1), 4)
    return examples, counts


def load_stage1(path):
    out = {}
    for r in _lines(path):
        if not r.get('ok'):
            continue
        flagged = sorted({p.split(':')[0] for p in r.get('problems') or []})
        out[r['pair_id']] = {'messages': r['messages'], 'flagged_kinds': flagged}
    return out


def load_stage2(path):
    out = {}
    if not path:
        return out
    for r in _lines(path):
        if r.get('ok'):
            out[r['pair_id']] = {'base_kind': r['base_kind'], 'variants': r['variants'],
                                 'flagged': sorted({p.split(':')[0] for p in r.get('problems') or []})}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--split', choices=('train', 'dev', 'test', 'unused'), required=True)
    ap.add_argument('--raw', nargs='+', required=True)
    ap.add_argument('--stage1', required=True)
    ap.add_argument('--stage2', default=None)
    ap.add_argument('--old', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--all-kinds', action='store_true')
    a = ap.parse_args(argv)
    rows = list(_lines(a.pairs))
    ranks = test_ranks(rows)
    pairs = [r for r in rows if split_of(r, ranks) == a.split]
    wanted = {r['pair_id'] for r in pairs}
    cat = catalogue(a.raw, wanted)
    examples, counts = build(pairs, cat, load_stage1(a.stage1), load_stage2(a.stage2), old_requests(a.old, wanted), a.all_kinds)
    with open(a.out + '.tmp', 'w') as handle:
        for e in examples:
            handle.write(json.dumps(e) + '\n')
    import os
    os.replace(a.out + '.tmp', a.out)
    report = {'version': VERSION, 'split': a.split, 'pairs_in_split': len(pairs), 'pairs_with_candidates': len(cat),
              'all_kinds': a.all_kinds, 'dev_pairs_target': DEV_PAIRS, 'counts': dict(counts)}
    with open(a.report, 'w') as handle:
        json.dump(report, handle, indent=1, sort_keys=True)
    print(json.dumps({k: report[k] for k in ('split', 'pairs_in_split')} | {'examples': counts['examples'], 'pairs': counts['pairs'],
                                                                             'old_share': counts['old_share_of_examples']}))


if __name__ == '__main__':
    main()
