"""CPU checks of the pilot subset tool (training.fast.rl_subset) and of rl.no_repeat_updates.

- the list is the trainer's own order: computed with the trainer's classes, and compared with what
  rl_train.run actually visits with --request-visits --visit-kinds --shuffle-seed on the pool
- the folder it writes (manifest and visits in visit order, photos, plan) is what the trainer and
  the compile tool read; a subset run in file order visits the list; --shuffle-seed is refused there
- --no-repeat-photo: no update holds a photo twice, the order is the shuffled one with postponements

Run: python -B -m unittest training.fast.test_rl_subset
"""
from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from training.fast import rl, rl_subset, visits
from training.fast import test_support as ts
from training.fast.test_rl_visits import KINDS, REQUESTS, identity, write_visits

AVAILABLE = ts.available()
PILOT_KINDS = 'specific,general/plain'


def manifest_rows(n, skip=()):
    rows = []
    for i in range(n):
        if i in skip:
            continue
        row = {k: v for k, v in identity(i, 'rl').items() if k not in ('pool',)}
        row.update(schema='prelabel-rl-source/1', original_action_target=None,
                   r2={'bucket': 'example-bucket', 'before_jpg': {'key': 'objects/%s.jpg' % row['before_sha256'],
                                                                   'bytes': 1000 + i // 2, 'sha256': row['before_sha256']}})
        rows.append(row)
    return rows


def write_manifest(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    return path


class NoRepeat(unittest.TestCase):
    def test_postpones_a_repeated_photo_and_nothing_else(self):
        photos = list('aaabcdaeafgh')                       # photo a has five pairs
        order = list(range(12))
        laid = rl.no_repeat_updates(order, photos, 4)
        self.assertEqual(laid, [[0, 3, 4, 5], [1, 7, 9, 10], [2, 11], [6], [8]])
        self.assertEqual(sorted(i for u in laid for i in u), order)                # nothing dropped, nothing twice
        for update in laid:
            self.assertEqual(len({photos[i] for i in update}), len(update))        # no photo twice
        self.assertEqual(rl.no_repeat_updates(order, photos, 4, updates=2), laid[:2])
        # without a repeated photo it is the plain order cut into updates
        self.assertEqual(rl.no_repeat_updates(list(range(6)), list('abcdef'), 4), [[0, 1, 2, 3], [4, 5]])
        self.assertEqual(rl.no_repeat_updates([5, 2, 0, 4], list('abcdef'), 2), [[5, 2], [0, 4]])
        # a photo with more pairs than updates: one pair per update, to the end
        self.assertEqual(rl.no_repeat_updates(list(range(7)), list('aaaabcd'), 2), [[0, 4], [1, 5], [2, 6], [3]])
        self.assertEqual(rl.no_repeat_updates(list(range(3)), list('aaa'), 4), [[0], [1], [2]])
        self.assertEqual(rl.no_repeat_updates([], [], 4), [])
        with self.assertRaises(ValueError):
            rl.no_repeat_updates(order, photos, 0)

    def test_a_postponed_pair_only_moves_later(self):
        import random
        rng = random.Random(4)
        photos = [rng.choice('abcdefghij') if rng.random() < .6 else 'u%d' % i for i in range(400)]
        order = rl.visit_order(list(range(400)), 0, 9)
        plain = [order[k:k + 8] for k in range(0, 400, 8)]
        laid = rl.no_repeat_updates(order, photos, 8)
        self.assertEqual(sorted(i for u in laid for i in u), list(range(400)))
        self.assertTrue(all(len({photos[i] for i in u}) == len(u) for u in laid))
        self.assertTrue(any(len({photos[i] for i in u}) != len(u) for u in plain))      # the plain cut does repeat
        where = {i: k for k, u in enumerate(laid) for i in u}
        self.assertTrue(all(where[i] >= k - 1 for k, u in enumerate(plain) for i in u))   # filling gaps pulls up by < 1 update
        self.assertGreater(sum(where[i] > k for k, u in enumerate(plain) for i in u), 0)   # some were postponed
        self.assertEqual(rl.no_repeat_updates(order, photos, 8), laid)                    # deterministic


class Tool(unittest.TestCase):
    N = 60

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = manifest_rows(self.N)
        self.manifest = write_manifest(self.root / 'rl_train.jsonl.gz', self.rows)
        # four accepted pairs have no manifest row here, and four manifest rows have no accepted visit
        self.visits = write_visits(self.root / 'rl-1', 'rl', [1], n=self.N + 4)
        rows = [json.loads(line) for line in gzip.open(self.visits / 'rl-1.jsonl.gz', 'rt', encoding='utf-8')]
        rows = [r for r in rows if r['pair_id'] not in {'pair-3', 'pair-10', 'pair-11', 'pair-40'}]
        with gzip.open(self.visits / 'rl-1.jsonl.gz', 'wt', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        (self.visits / 'mix.json').write_text(json.dumps({'pool': 'rl', 'accepted_pairs': len(rows), 'passes': [1],
                                                          'seed': 'test-seed'}))
        self.without_visit = {3, 10, 11, 40}

    def trainer_list(self, seed, updates, groups=4, kinds=PILOT_KINDS):
        """The pair ids the trainer's own classes visit on the pool (rows with an accepted visit)."""
        generation = visits.load_visits(self.visits, pool='rl')
        pool = [r for r in self.rows if r['pair_id'] in generation['pairs']]
        binding = visits.bind_rows(pool, generation, kinds=visits.parse_kinds(kinds))
        plan = rl.PassPlan(len(pool), groups, 1, updates, shuffle_seed=seed, members=binding['eligible'])
        return [[pool[i]['pair_id'] for i in plan.ids(u)] for u in range(len(plan))]

    def test_the_list_is_the_trainers_order_and_the_folder_is_self_contained(self):
        out = self.root / 'pilot'
        plan = rl_subset.write_subset(self.manifest, self.visits, out, kinds=PILOT_KINDS, shuffle_seed=20261125,
                                      updates=5, groups=4)
        pairs = [json.loads(line) for line in (out / 'pairs.jsonl').read_text().splitlines()]
        want = self.trainer_list(20261125, 5)
        self.assertEqual([[p['pair_id'] for p in pairs[k:k + 4]] for k in range(0, 20, 4)], want)
        self.assertEqual([(p['update'], p['position'], p['record']) for p in pairs],
                         [(k // 4, k % 4, k) for k in range(20)])
        self.assertTrue(all(p['kind'].startswith('specific/') or p['kind'] == 'general/plain' for p in pairs))
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ['PLAN.json', 'manifest.jsonl.gz', 'pairs.jsonl', 'photos.json', 'visits'])
        # the manifest rows, unchanged, in visit order: record i <- row i
        subset_rows = [json.loads(line) for line in gzip.open(out / 'manifest.jsonl.gz', 'rt')]
        by_pair = {r['pair_id']: r for r in self.rows}
        self.assertEqual(subset_rows, [by_pair[p['pair_id']] for p in pairs])
        self.assertEqual([p['manifest_line'] for p in pairs],
                         [1 + self.rows.index(by_pair[p['pair_id']]) for p in pairs])
        # the visits folder is a complete RL generation of exactly those pairs, and binds to that manifest
        generation = visits.load_visits(out / 'visits', pool='rl')
        self.assertEqual(generation['config']['accepted_pairs'], 20)
        binding = visits.bind_rows(subset_rows, generation, kinds=visits.parse_kinds(PILOT_KINDS))
        self.assertEqual(binding['eligible'], list(range(20)))                     # every record of the subset is visited
        file_order = rl.PassPlan(20, 4, 1, 5, members=binding['eligible'])         # the subset run: no seed
        self.assertEqual([[subset_rows[i]['pair_id'] for i in file_order.ids(u)] for u in range(5)], want)
        full = {json.loads(line)['pair_id']: json.loads(line)
                for line in gzip.open(self.visits / 'rl-1.jsonl.gz', 'rt', encoding='utf-8')}
        kept = [json.loads(line) for line in gzip.open(out / 'visits' / 'rl-1.jsonl.gz', 'rt', encoding='utf-8')]
        self.assertEqual(kept, [full[p['pair_id']] for p in pairs])                # whole rows (measured_facts and all)
        # the photos to fetch: distinct, with their object key and size
        photos = json.loads((out / 'photos.json').read_text())
        self.assertEqual(set(photos), {p['before_sha256'] for p in pairs})
        some = pairs[0]
        self.assertEqual(photos[some['before_sha256']],
                         {'key': by_pair[some['pair_id']]['r2']['before_jpg']['key'],
                          'bytes': by_pair[some['pair_id']]['r2']['before_jpg']['bytes']})
        # the plan says what was done and how to run it
        self.assertEqual(json.loads((out / 'PLAN.json').read_text()), plan)
        self.assertEqual((plan['pairs'], plan['updates'], plan['groups'], plan['shuffle_seed'], plan['no_repeat_photo']),
                         (20, 5, 4, 20261125, False))
        self.assertEqual(plan['pool']['manifest_rows'], self.N)
        self.assertEqual(plan['pool']['rows_without_an_accepted_visit'], 4)
        self.assertEqual(plan['pool']['rows_with_a_visit'], self.N - 4)
        self.assertEqual(plan['pool']['eligible'] + sum(plan['pool']['left_out_by_kind'].values()), self.N - 4)
        self.assertEqual(plan['photos']['distinct'], len(photos))
        self.assertIn('WITHOUT --shuffle-seed', plan['run'])
        self.assertEqual(plan['photo_repeats'], rl.repeat_share(file_order, [r['before_sha256'] for r in subset_rows]))
        self.assertEqual(sum(plan['kinds_in_the_subset'].values()), 20)
        # another seed, another list; no seed, manifest order
        other = rl_subset.write_subset(self.manifest, self.visits, self.root / 'other', kinds=PILOT_KINDS,
                                       shuffle_seed=7, updates=5, groups=4)
        self.assertNotEqual(other['first_pair'], plan['first_pair'])
        plain = rl_subset.write_subset(self.manifest, self.visits, self.root / 'plain', kinds=PILOT_KINDS, updates=2, groups=4)
        listed = [json.loads(line)['pair_id'] for line in (self.root / 'plain' / 'pairs.jsonl').read_text().splitlines()]
        self.assertEqual(listed, [p for u in self.trainer_list(None, 2) for p in u])
        self.assertEqual(plain['shuffle_seed'], None)

    def test_bare_visit_file_and_refusals(self):
        folder = rl_subset.write_subset(self.manifest, self.visits, self.root / 'a', kinds=PILOT_KINDS, shuffle_seed=3,
                                        updates=3, groups=4)
        bare = rl_subset.write_subset(self.manifest, self.visits / 'rl-1.jsonl.gz', self.root / 'b', kinds=PILOT_KINDS,
                                      shuffle_seed=3, updates=3, groups=4)
        self.assertEqual((self.root / 'a' / 'pairs.jsonl').read_text(), (self.root / 'b' / 'pairs.jsonl').read_text())
        self.assertTrue(folder['inputs']['visit_folder_had_mix_json'])
        self.assertFalse(bare['inputs']['visit_folder_had_mix_json'])
        with self.assertRaisesRegex(ValueError, 'exists'):
            rl_subset.write_subset(self.manifest, self.visits, self.root / 'a', updates=1, groups=4)
        with self.assertRaisesRegex(ValueError, 'full updates'):
            rl_subset.write_subset(self.manifest, self.visits, self.root / 'big', kinds=PILOT_KINDS, shuffle_seed=3,
                                   updates=500, groups=4)
        self.assertFalse((self.root / 'big').exists())
        with self.assertRaisesRegex(ValueError, 'rl-<n>.jsonl.gz'):
            rl_subset.write_subset(self.manifest, self.manifest, self.root / 'c', updates=1, groups=4)
        with self.assertRaisesRegex(ValueError, 'match no visit'):
            rl_subset.write_subset(self.manifest, self.visits, self.root / 'd', kinds='feeling', updates=1, groups=4)
        # a manifest whose photo differs from the visit's is refused by the same check the trainer makes
        wrong = [dict(r) for r in self.rows]
        wrong[5] = dict(wrong[5], before_sha256='another')
        wrong[5]['r2'] = {'bucket': 'example-bucket', 'before_jpg': {'key': 'k', 'bytes': 1, 'sha256': 'another'}}
        with self.assertRaisesRegex(ValueError, 'before_sha256 differ'):
            rl_subset.write_subset(write_manifest(self.root / 'wrong.jsonl.gz', wrong), self.visits, self.root / 'e',
                                   updates=1, groups=4)

    def test_no_repeat_photo(self):
        """Two pairs per photo here (pairs 2k and 2k+1 share a photo), so plain updates do repeat."""
        plain = rl_subset.write_subset(self.manifest, self.visits, self.root / 'plain', shuffle_seed=11, updates=8, groups=4)
        spread = rl_subset.write_subset(self.manifest, self.visits, self.root / 'spread', shuffle_seed=11, updates=8,
                                        groups=4, no_repeat_photo=True)
        read = lambda name: [json.loads(line) for line in (self.root / name / 'pairs.jsonl').read_text().splitlines()]
        a, b = read('plain'), read('spread')
        self.assertGreater(plain['photo_repeats']['updates_with_a_repeated_photo'], 0)
        self.assertEqual(spread['photo_repeats']['updates_with_a_repeated_photo'], 0)
        self.assertEqual(spread['photo_repeats']['distinct_photo_share'], 1.)
        self.assertEqual((spread['pairs'], len(b)), (32, 32))
        for k in range(0, 32, 4):
            self.assertEqual(len({p['before_sha256'] for p in b[k:k + 4]}), 4)
        self.assertTrue(spread['no_repeat_photo'])
        self.assertIn('postponed', spread['order'])
        self.assertIn('not an order the trainer can make', spread['order'])
        # it is the same shuffled order with postponements: up to the first repeat the lists agree
        first = next(k for k in range(32) if a[k]['before_sha256'] in {p['before_sha256'] for p in a[k - k % 4:k]})
        self.assertEqual([p['pair_id'] for p in a[:first]], [p['pair_id'] for p in b[:first]])
        self.assertNotEqual([p['pair_id'] for p in a], [p['pair_id'] for p in b])
        # and it equals rl.no_repeat_updates on the trainer's shuffled order of the pool
        generation = visits.load_visits(self.visits, pool='rl')
        pool = [r for r in self.rows if r['pair_id'] in generation['pairs']]
        order = rl.visit_order(visits.bind_rows(pool, generation)['eligible'], 0, 11)
        laid = rl.no_repeat_updates(order, [r['before_sha256'] for r in pool], 4, updates=8)
        self.assertEqual([p['pair_id'] for p in b], [pool[i]['pair_id'] for u in laid for i in u])
        # the subset still loads and binds like any other
        rows = [json.loads(line) for line in gzip.open(self.root / 'spread' / 'manifest.jsonl.gz', 'rt')]
        binding = visits.bind_rows(rows, visits.load_visits(self.root / 'spread' / 'visits', pool='rl'))
        self.assertEqual(binding['eligible'], list(range(32)))


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class AgainstTheTrainer(unittest.TestCase):
    """rl_train.run on the tiny model: what it visits is what the tool listed."""

    N = 14

    def hooks(self, work, rows):
        from training.fast import test_rl_train

        class Hooks(test_rl_train.Hooks):
            def load(self):
                meta, files, _, _ = super().load()
                return meta, files, [{'pair_id': r['pair_id']} for r in rows], rows

            def photos(self, records, meta, image_token):
                photos = test_rl_train.Photos(self.n)
                photos.use_visits = lambda binding: None
                self.photo_inputs = photos
                return photos
        return Hooks(work, len(rows), full=True, inline=True)

    def test_trainer_visits_the_listed_pairs_in_the_listed_order(self):
        from training.fast import rl_train
        from training.fast.test_rl_train import _full_args
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            rows = manifest_rows(self.N)
            manifest = write_manifest(work / 'rl_train.jsonl.gz', rows)
            directory = write_visits(work / 'rl-1', 'rl', [1], n=self.N)
            plan = rl_subset.write_subset(manifest, directory, work / 'pilot', kinds=PILOT_KINDS, shuffle_seed=5,
                                          updates=2, groups=3)
            listed = [json.loads(line)['pair_id'] for line in (work / 'pilot' / 'pairs.jsonl').read_text().splitlines()]
            self.assertEqual(len(listed), 6)
            common = dict(passes=1, updates=None, groups=3, block_updates=2, repairs=False, max_updates=2,
                          visit_kinds=PILOT_KINDS)
            # the trainer on the whole pool, with the same kinds and seed
            reduced = [{k: r[k] for k in ('pair_id', 'before_sha256', 'family_id', 'final_sha256',
                                          'source_record_sha256')} for r in rows]
            whole = rl_train.run(_full_args(work, out=work / 'whole', request_visits=directory, shuffle_seed=5, **common),
                                 self.hooks(work, reduced))
            visited = [reduced[i]['pair_id'] for u in whole['updates'] for i in u['record_ids']]
            self.assertEqual(visited, listed)
            # the trainer on the subset folder, in file order: the same pairs in the same order
            subset_rows = [json.loads(line) for line in gzip.open(work / 'pilot' / 'manifest.jsonl.gz', 'rt')]
            subset_rows = [{k: r[k] for k in reduced[0]} for r in subset_rows]
            records = work / 'records'
            records.mkdir()
            (records / 'VISIT_PLAN.json').write_text((work / 'pilot' / 'PLAN.json').read_text())
            subset = rl_train.run(_full_args(work, out=work / 'subset', records=records,
                                             request_visits=work / 'pilot' / 'visits', **common),
                                  self.hooks(work, subset_rows))
            self.assertEqual([u['record_ids'] for u in subset['updates']], [[0, 1, 2], [3, 4, 5]])
            self.assertEqual([subset_rows[i]['pair_id'] for u in subset['updates'] for i in u['record_ids']], listed)
            self.assertEqual([u['visit_kinds'] for u in subset['updates']], [u['visit_kinds'] for u in whole['updates']])
            self.assertEqual(subset['visit_plan']['shuffle_seed'], 5)
            self.assertEqual(subset['visit_plan']['pairs'], plan['pairs'])
            self.assertEqual(subset['visit_order']['order'], 'file order')
            # a seed on a folder that is already in visit order is refused, and so is a folder of another size
            with self.assertRaisesRegex(ValueError, 'already in visit order'):
                rl_train.run(_full_args(work, out=work / 'x', records=records, shuffle_seed=5,
                                        request_visits=work / 'pilot' / 'visits', **common),
                             self.hooks(work, subset_rows))
            with self.assertRaisesRegex(ValueError, 'plans 6 pairs'):
                rl_train.run(_full_args(work, out=work / 'y', records=records,
                                        request_visits=work / 'pilot' / 'visits', **common),
                             self.hooks(work, subset_rows[:5]))

    def test_the_trainers_own_no_repeat_order_is_the_tools(self):
        """--no-repeat-photo on the whole pool: the trainer lays out the order rl_subset --no-repeat-photo
        lists (the pilot's rule), no update holds a photo twice, and a stage of it resumes the same order."""
        from training.fast import rl_checkpoint, rl_train
        from training.fast.test_rl_train import _full_args
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            rows = manifest_rows(self.N)                         # 14 pairs of 7 photos, two pairs each
            manifest = write_manifest(work / 'rl_train.jsonl.gz', rows)
            directory = write_visits(work / 'rl-1', 'rl', [1], n=self.N)
            reduced = [{k: r[k] for k in ('pair_id', 'before_sha256', 'family_id', 'final_sha256',
                                          'source_record_sha256')} for r in rows]
            photos = [r['before_sha256'] for r in reduced]

            def repeats(seed):                                   # a seed whose plain shuffle repeats a photo early
                plain = rl.PassPlan(len(reduced), 3, 1, shuffle_seed=seed)
                return any(len({photos[i] for i in plain.ids(u)}) < 3 for u in range(3))
            seed = next(s for s in range(100) if repeats(s))
            # the tool's list of the first three updates, and the plan the trainer builds
            rl_subset.write_subset(manifest, directory, work / 'pilot', shuffle_seed=seed, updates=3, groups=3,
                                   no_repeat_photo=True)
            listed = [json.loads(line)['pair_id'] for line in (work / 'pilot' / 'pairs.jsonl').read_text().splitlines()]
            plan = rl.NoRepeatPlan(len(reduced), 3, shuffle_seed=seed, photo_of=photos)
            self.assertEqual(sorted(i for u in range(len(plan)) for i in plan.ids(u)), list(range(self.N)))   # every pair once
            self.assertTrue(all(len({photos[i] for i in plan.ids(u)}) == len(plan.ids(u)) for u in range(len(plan))))
            self.assertEqual([reduced[i]['pair_id'] for u in range(3) for i in plan.ids(u)], listed)
            plain = rl.PassPlan(len(reduced), 3, 1, shuffle_seed=seed)
            self.assertNotEqual([plan.ids(u) for u in range(3)], [plain.ids(u) for u in range(3)])
            self.assertEqual(len(rl.NoRepeatPlan(len(reduced), 3, 2, shuffle_seed=seed, photo_of=photos)), 2)
            with self.assertRaises(ValueError):
                rl.NoRepeatPlan(len(reduced), 3, shuffle_seed=seed, photo_of=photos[:-1])
            # the trainer: two updates, a checkpoint, then the third in a resumed run
            common = dict(passes=1, updates=None, groups=3, block_updates=2, repairs=False, request_visits=directory,
                          shuffle_seed=seed, no_repeat_photo=1, checkpoint_dir=work / 'ck')
            first = rl_train.run(_full_args(work, out=work / 'run', max_updates=2, **common), self.hooks(work, reduced))
            self.assertTrue(first['visit_order']['no_repeat_photo'])
            self.assertEqual(first['visit_order']['photo_repeats']['updates_with_a_repeated_photo'], 0)
            self.assertEqual(first['visit_order']['updates_in_the_pass'], len(plan))
            second = rl_train.run(_full_args(work, out=work / 'run', max_updates=3, resume=True, **common),
                                  self.hooks(work, reduced))
            self.assertEqual(second['resumed_from']['update'], 2)
            visited = [reduced[i]['pair_id'] for u in first['updates'] + second['updates'] for i in u['record_ids']]
            self.assertEqual(visited, listed)
            # a checkpoint of this order is not one of the plain shuffle, and the option needs its seed
            info = dict(records=14, groups=3, adaptation='full', backbone_lr=1., decoder_lr=1., rank=None, beta=.01,
                        seed=5, repairs=False, reference='x', passes=1, shuffle_seed=seed)
            self.assertEqual(rl_checkpoint.run_info(**info, no_repeat_photo=True)['no_repeat_photo'], True)
            self.assertNotIn('no_repeat_photo', rl_checkpoint.run_info(**info))
            with self.assertRaisesRegex(ValueError, 'different RL run'):
                rl_train.run(_full_args(work, out=work / 'z', max_updates=3, resume=True,
                                        **dict(common, no_repeat_photo=0)), self.hooks(work, reduced))
            with self.assertRaisesRegex(ValueError, 'needs --passes 1 and --shuffle-seed'):
                rl_train.run(_full_args(work, out=work / 'w', max_updates=2, **dict(common, shuffle_seed=None)),
                             self.hooks(work, reduced))


if __name__ == '__main__':
    unittest.main()
