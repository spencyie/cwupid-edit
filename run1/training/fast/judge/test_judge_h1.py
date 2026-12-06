"""CPU tests for h1_assemble.py (H1_PLAN_20261115.md)."""
import gzip
import json
import os
import tempfile
import unittest

from . import data
from . import h1_assemble as ha
from .candidates import TIMID
from .label import h


def sft_pair(p, photo):
    cands = {'human': 'human', 'timid': 'timid', 'source': 'source', 'flipped': 'flipped', 'extra': 'extra',
             'single': 'single', 'mixed_a': 'mixed', 'globalised': 'globalised'}
    return {c: {'image': 'img/%s/%s.jpg' % (p, c), 'original': 'img/%s/source.jpg' % p, 'kind': k, 'photo': photo}
            for c, k in cands.items()}


def rl_pair(p, photo):
    cands = {'human': 'human', 'source': 'source', 'opacity_025': 'opacity', 'opacity_050': 'opacity',
             'opacity_075': 'opacity', 'opacity_147': 'opacity', 'sibling_0': 'sibling'}
    return {c: {'image': 'img/%s/%s.jpg' % (p, c), 'original': 'img/%s/source.jpg' % p, 'kind': k, 'photo': photo}
            for c, k in cands.items()}


def s1(p):
    return {'messages': {k: '%s request for %s' % (k, p) for k in ha.KINDS}, 'flagged_kinds': []}


def s2(p, base='vision'):
    return {'base_kind': base, 'variants': {w: '%s %s' % (w, p) for w in ha.WRONG}, 'flagged': []}


class H1Test(unittest.TestCase):
    def setUp(self):
        self.pairs = [{'pair_id': 'p%d' % i, 'split': 'train', 'pool': 'sft' if i % 2 else 'rl', 'before_sha256': 'photo%d' % i}
                      for i in range(40)]
        self.cat = {r['pair_id']: (sft_pair if r['pool'] == 'sft' else rl_pair)(r['pair_id'], r['before_sha256']) for r in self.pairs}
        self.stage1 = {r['pair_id']: s1(r['pair_id']) for r in self.pairs}
        self.stage2 = {r['pair_id']: s2(r['pair_id']) for r in self.pairs}
        self.old = {r['pair_id']: 'Darker overall, nothing else.' for r in self.pairs}

    def build(self, **kw):
        return ha.build(self.pairs, self.cat, self.stage1, self.stage2, self.old, kw.get('all_kinds', False))

    def test_levels(self):
        self.assertEqual(ha.candidate_level('p1', 'human', 'human'), (5, 'edit'))
        factor = TIMID[h('p1', 'timid') % len(TIMID)]
        self.assertEqual(ha.candidate_level('p1', 'timid', 'timid')[0], 3 if factor >= 0.5 else 2)
        self.assertEqual(ha.candidate_level('p', 'opacity_075', 'opacity')[0], 4)
        self.assertEqual(ha.candidate_level('p', 'opacity_147', 'opacity')[0], 3)
        self.assertEqual(ha.candidate_level('p', 'opacity_050', 'opacity')[0], 3)
        self.assertEqual(ha.candidate_level('p', 'opacity_025', 'opacity')[0], 2)
        self.assertEqual(ha.candidate_level('p', 'extra', 'extra')[0], 3)
        self.assertEqual(ha.candidate_level('p', 'single', 'single')[0], 2)
        self.assertEqual(ha.candidate_level('p', 'source', 'source')[0], 1)
        self.assertEqual(ha.candidate_level('p', 'flipped', 'flipped')[0], 1)
        for cid, kind in (('mixed_a', 'mixed'), ('sibling_0', 'sibling'), ('globalised', 'globalised'), ('extra_tint_p100', 'extra')):
            self.assertIsNone(ha.candidate_level('p', cid, kind))

    def test_panels_and_merge(self):
        examples, counts = self.build()
        self.assertEqual(counts['pairs'], 40)
        for p in ('p1', 'p2'):
            mine = [e for e in examples if e['pair_id'] == p]
            a = [e for e in mine if 'A' in e['panels']]
            b = [e for e in mine if 'B' in e['panels']]
            self.assertFalse({e['cand_kind'] for e in mine} & {'mixed', 'sibling', 'globalised'})
            self.assertEqual(len({e['req_kind'] for e in a}), ha.TRAIN_KINDS_PER_PAIR)
            self.assertTrue(all(e['cid'] == 'human' for e in b))
            self.assertEqual(sorted(e['req_kind'] for e in b),
                             sorted(['B:exact', 'B:unrelated'] + ['B:' + w for w in ha.WRONG]))
            self.assertEqual(len({e['id'] for e in mine}), len(mine))
            unrelated = next(e for e in b if e['req_kind'] == 'B:unrelated')
            self.assertNotIn(p, unrelated['request'].split()[-1:])
        merged = [e for e in examples if e['panels'] == ['A', 'B']]
        self.assertTrue(merged)              # the vision base also chosen for panel A on some pairs
        for e in merged:
            self.assertEqual(e['cid'], 'human')
            self.assertEqual(len(e['groups']), 2)

    def test_ranking_pairs_stay_inside_a_panel(self):
        examples, _ = self.build()
        mine = [e for e in examples if e['pair_id'] == 'p2']
        pairs = [(x, y) for x in mine for y in mine if data.ranked(x, y)]
        self.assertTrue(pairs)
        for x, y in pairs:
            shared = set(x['groups']) & set(y['groups'])
            self.assertTrue(shared)
            if all(g.startswith('HA|') for g in shared):
                self.assertEqual(x['request'], y['request'])
            if all(g.startswith('HB|') for g in shared):
                self.assertEqual(x['cid'], y['cid'])
            self.assertGreater(x['grade'], y['grade'])

    def test_old_share_and_all_kinds(self):
        examples, counts = self.build()
        self.assertGreater(counts['old_share_of_examples'], 0.0)
        self.assertLess(counts['old_share_of_examples'], 0.25)
        examples, counts = self.build(all_kinds=True)
        kinds = {e['req_kind'] for e in examples if e['pair_id'] == 'p3'}
        self.assertTrue({'H:' + k for k in ha.KINDS} | {'O:old'} <= kinds)

    def test_flagged_kind_left_out(self):
        self.stage1['p5']['flagged_kinds'] = ['feeling', 'scene', 'vision']
        examples, _ = self.build(all_kinds=True)
        kinds = {e['req_kind'] for e in examples if e['pair_id'] == 'p5' and 'A' in e['panels']}
        self.assertNotIn('H:feeling', kinds)
        self.assertFalse(any(e['pair_id'] == 'p5' and 'B' in e['panels'] for e in examples))   # its base was flagged

    def test_trainer_reads_them_and_a_pair_fits_one_bundle(self):
        examples, _ = self.build()
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, 'E.jsonl')
        with open(path, 'w') as handle:
            for e in examples:
                handle.write(json.dumps(e) + '\n')
        rows = data.read_examples(path, training=True)
        self.assertEqual(len(rows), len(examples))
        bundles = data.bundles(rows, 24)
        by_pair = {}
        for b in bundles:
            by_pair.setdefault(rows[b[0]]['pair_id'], []).append(b)
        self.assertGreater(sum(len(v) == 1 for v in by_pair.values()), 0.8 * len(by_pair))

    def test_source_added_when_missing(self):
        tmp = tempfile.mkdtemp()
        raw = os.path.join(tmp, 'R.jsonl')
        with open(raw, 'w') as handle:
            handle.write(json.dumps({'pair_id': 'p1', 'cid': 'human', 'cand_kind': 'human', 'image': 'a.jpg', 'original': 'o.jpg', 'photo': 'x'}) + '\n')
        cat = ha.catalogue([raw], {'p1'})
        self.assertEqual(cat['p1']['source'], {'image': 'o.jpg', 'original': 'o.jpg', 'kind': 'source', 'photo': 'x'})

    def test_main_end_to_end(self):
        tmp = tempfile.mkdtemp()
        pairs = [dict(r, split='test', edit_facts=[], keys={}) for r in self.pairs]
        with gzip.open(os.path.join(tmp, 'P.jsonl.gz'), 'wt') as handle:
            for r in pairs:
                handle.write(json.dumps(r) + '\n')
        with open(os.path.join(tmp, 'RAW.jsonl'), 'w') as handle:
            for p, cands in self.cat.items():
                for cid, c in cands.items():
                    handle.write(json.dumps({'pair_id': p, 'cid': cid, 'cand_kind': c['kind'], 'image': c['image'],
                                             'original': c['original'], 'photo': c['photo']}) + '\n')
        with gzip.open(os.path.join(tmp, 'S1.jsonl.gz'), 'wt') as handle:
            for p, v in self.stage1.items():
                handle.write(json.dumps({'pair_id': p, 'ok': True, 'messages': v['messages'], 'problems': []}) + '\n')
        with gzip.open(os.path.join(tmp, 'S2.jsonl.gz'), 'wt') as handle:
            for p, v in self.stage2.items():
                handle.write(json.dumps({'pair_id': p, 'ok': True, 'base_kind': v['base_kind'], 'variants': v['variants']}) + '\n')
        counts = {}
        saved, ha.DEV_PAIRS = ha.DEV_PAIRS, 15
        self.addCleanup(setattr, ha, 'DEV_PAIRS', saved)
        saved_t, ha.TEST_PAIRS = ha.TEST_PAIRS, 20
        self.addCleanup(setattr, ha, 'TEST_PAIRS', saved_t)
        for split in ('dev', 'test'):
            out = os.path.join(tmp, 'E_%s.jsonl' % split)
            ha.main(['--pairs', os.path.join(tmp, 'P.jsonl.gz'), '--split', split, '--raw', os.path.join(tmp, 'RAW.jsonl'),
                     '--stage1', os.path.join(tmp, 'S1.jsonl.gz'), '--stage2', os.path.join(tmp, 'S2.jsonl.gz'),
                     '--out', out, '--report', out + '.json', '--all-kinds'])
            with open(out) as handle:
                counts[split] = {json.loads(l)['pair_id'] for l in handle}
        self.assertFalse(counts['dev'] & counts['test'])
        self.assertEqual((len(counts['dev']), len(counts['test'])), (15, 20))


class AverageTest(unittest.TestCase):
    def test_average_of_two_judges(self):
        import torch
        from . import h1_average
        a = {'stats': {'x': 1}, 'backbone': {'w': torch.tensor([1.0, 3.0], dtype=torch.bfloat16)},
             'heads': {'b': torch.tensor([0.0, 2.0]), 'n': torch.tensor(5)}}
        b = {'stats': {'x': 2}, 'backbone': {'w': torch.tensor([3.0, 5.0], dtype=torch.bfloat16)},
             'heads': {'b': torch.tensor([2.0, 4.0]), 'n': torch.tensor(7)}}
        out = h1_average.average([a, b])
        self.assertEqual(out['backbone']['w'].dtype, torch.bfloat16)
        self.assertEqual(out['backbone']['w'].float().tolist(), [2.0, 4.0])
        self.assertEqual(out['heads']['b'].tolist(), [1.0, 3.0])
        self.assertEqual(int(out['heads']['n']), 7)
        self.assertEqual(out['stats'], {'x': 2})
        with self.assertRaises(ValueError):
            h1_average.average([a, {'stats': {}, 'backbone': {}, 'heads': {}}])


class RecountTest(unittest.TestCase):
    def setUp(self):
        t = H1Test('test_levels')
        t.setUp()
        self.examples, _ = t.build(all_kinds=True)
        self.tmp = tempfile.mkdtemp()

    def pred_file(self, name, fn):
        path = os.path.join(self.tmp, name)
        with open(path, 'w') as handle:
            for e in self.examples:
                handle.write(json.dumps({'id': e['id'], 'z': fn(e)}) + '\n')
        return path

    def test_perfect_reversed_and_mirror(self):
        from . import h1_recount as hr
        comps = hr.comparisons(self.examples)
        self.assertTrue(any(c[0].startswith('A | edit > ') for c in comps))
        self.assertTrue(any(c[0] == 'B | exact > opposite' for c in comps))
        good = hr.load_pred(self.pred_file('good.jsonl', lambda e: float(e['grade'])))
        bad = hr.load_pred(self.pred_file('bad.jsonl', lambda e: -float(e['grade'])))
        self.assertEqual(hr.summary(hr.score(comps, good))['mean_all'], 100.0)
        self.assertEqual(hr.summary(hr.score(comps, bad))['mean_all'], 0.0)
        both = hr.load_pred(self.pred_file('g2.jsonl', lambda e: float(e['grade'])) + '+' + self.pred_file('b2.jsonl', lambda e: -0.5 * float(e['grade'])))
        self.assertEqual(hr.summary(hr.score(comps, both))['mean_all'], 100.0)
        c = hr.compare(comps, good, bad)
        self.assertTrue(c['rule_H']['A_replaces_B'])
        self.assertEqual(c['mean']['points'], 100.0)
        self.assertGreater(c['mean']['interval95'][0], 0)
        c = hr.compare(comps, bad, good)
        self.assertFalse(c['rule_H']['A_replaces_B'])
        self.assertTrue(c['rule_H']['categories_failing_Hb'])
        same = hr.compare(comps, good, good)
        self.assertFalse(same['rule_H']['A_replaces_B'])         # equal judges: +0, not +2
        self.assertEqual(same['mean']['points'], 0.0)

    def test_main_runs(self):
        from . import h1_recount as hr
        ex = os.path.join(self.tmp, 'EX.jsonl')
        with open(ex, 'w') as handle:
            for e in self.examples:
                handle.write(json.dumps(e) + '\n')
        g = self.pred_file('g.jsonl', lambda e: float(e['grade']))
        out = os.path.join(self.tmp, 'R.json')
        self.assertEqual(hr.main(['--examples', ex, '--pred', 'H1=' + g, '--pred', 'D2=' + g, '--compare', 'H1=D2', '--out', out]), 0)
        with open(out) as handle:
            r = json.load(handle)
        self.assertIn('H1_vs_D2', r['compare'])
        self.assertIn('by_request_kind', r['runs']['H1'])


if __name__ == '__main__':
    unittest.main()
