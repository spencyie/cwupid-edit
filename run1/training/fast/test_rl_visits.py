"""CPU checks: RL learning runs take each visit's own request, in a seeded visit order.

- RL visit files (``production_visits.py --pool rl``: mix.json + rl-<n>.jsonl.gz) are read by the
  same reader as the SFT visit files, bound to the pool's records by pair and photo, and can be
  limited to request kinds (the pilot leaves feeling, scene and open requests out)
- the RL path (rl_train.Photos) and the SFT loader (train.RecordLoader._load_records, the code
  the six-pass run used) build identical token ids and photo tensors for the same pair and request:
  a toy tokenizer always, the pinned Qwen3.5 processor on the SFT loader smoke's real record and
  its six real Luna requests when they are on this machine
- the seeded visit order shows every visit once, is SFT's own shuffle law, and a run stopped and
  resumed continues it exactly; file order stays the default
- a learning run (rl_train.run) visits exactly the bound records with their own requests

Run: python -B -m unittest training.fast.test_rl_visits
"""
from __future__ import annotations

import gzip
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.fast import retokenize as rt
from training.fast import rl, rl_train, visits
from training.fast import test_support as ts
from training.fast.test_rl_request_only import IMAGE, PIN, SMOKE, ToyPrompt, ToyTokenizer, captured, png

AVAILABLE = ts.available()

REQUESTS = ['make it warmer', 'brighten the face only, please', 'more contrast, café-style', 'a calm evening mood',
            'cooler shadows', 'fix it']
KINDS = [('specific', 'vision'), ('general', 'plain'), ('specific', 'plain'), ('general', 'feeling'),
         ('specific', 'old_rigid'), ('open', 'bank phrase')]


def identity(i, pool):
    row = {'pair_id': 'pair-%d' % i, 'pool': pool, 'family_id': 'family-%d' % (i // 2), 'split': 'train',
           'before_sha256': 'before-%d' % (i // 2), 'final_sha256': 'final-%d' % i,
           'source_record_sha256': 'source-%d' % i}
    if pool == 'sft':
        row['original_program_sha256'] = 'program-%d' % i
    return row


def write_visits(directory, pool, numbers, n=6, *, requests=None, extra=None):
    """A visit generation in the format production_visits.py writes."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    for number in numbers:
        with gzip.open(directory / ('%s-%d.jsonl.gz' % (pool, number)), 'wt', encoding='utf-8') as handle:
            for i in range(n):
                role, style = KINDS[i % len(KINDS)]
                text = (requests or REQUESTS)[i % len(REQUESTS)]
                row = {**identity(i, pool), 'visit': number, 'language': 'en', 'role': role, 'wording_style': style,
                       'source': 'luna', 'slot': 'ABCDEF'[i % 6], 'length_class': 'short',
                       'request': text if number == numbers[0] else '%s (visit %d)' % (text, number),
                       'word_count': len(text.split()), 'measured_facts': ['F1']}
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    mix = {'pool': pool, 'accepted_pairs': n, 'passes': list(numbers), 'seed': 'test-seed',
           'base_writer_policy': 'scoped-amount-v4', 'source_manifest': None, **(extra or {})}
    (directory / 'mix.json').write_text(json.dumps(mix, indent=1) + '\n')
    return directory


def manifest_row(i):
    return {k: v for k, v in identity(i, 'rl').items() if k not in ('pool', 'split')}


class Reader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_rl_generation_loads_with_the_sft_reader(self):
        generation = visits.load_visits(write_visits(self.root / 'rl-1', 'rl', [1]), pool='rl')
        self.assertEqual(generation['config']['pool'], 'rl')
        self.assertEqual(generation['config']['passes'], [1])
        self.assertEqual(generation['config']['accepted_pairs'], 6)
        self.assertEqual(sorted(generation['config']['files']), ['rl-1.jsonl.gz'])
        self.assertEqual(generation['visits']['pair-1'], [{'request': REQUESTS[1], 'role': 'general',
                                                           'wording_style': 'plain', 'source': 'luna', 'slot': 'B',
                                                           'length_class': 'short'}])
        self.assertNotIn('original_program_sha256', generation['pairs']['pair-1'])
        self.assertEqual(generation['pairs']['pair-1']['before_sha256'], 'before-0')
        # a later visit index, as --rl-visit 2 writes it (one file, numbered 2)
        later = visits.load_visits(write_visits(self.root / 'rl-2', 'rl', [2]), pool='rl')
        self.assertEqual(later['config']['passes'], [2])
        self.assertEqual(later['visits']['pair-0'][0]['request'], REQUESTS[0])
        # the SFT reader's own checks still hold for SFT, and a generation of the other pool is refused
        sft = visits.load_visits(write_visits(self.root / 'sft', 'sft', [1, 2]))
        self.assertEqual(len(sft['visits']['pair-0']), 2)
        with self.assertRaisesRegex(ValueError, 'pool "sft"'):
            visits.load_visits(self.root / 'rl-1')
        with self.assertRaisesRegex(ValueError, 'pool "rl"'):
            visits.load_visits(self.root / 'sft', pool='rl')
        with self.assertRaisesRegex(ValueError, 'passes must be 1..n'):
            visits.load_visits(write_visits(self.root / 'sft-bad', 'sft', [2]))
        with self.assertRaises(ValueError):
            visits.load_visits(self.root / 'rl-1', pool='judge')

    def test_bad_rl_rows_are_refused(self):
        good = write_visits(self.root / 'good', 'rl', [1])
        rows = [json.loads(line) for line in gzip.open(good / 'rl-1.jsonl.gz', 'rt', encoding='utf-8')]

        def generation(name, edit):
            folder = self.root / name
            folder.mkdir()
            (folder / 'mix.json').write_text((good / 'mix.json').read_text())
            changed = [dict(r) for r in rows]
            edit(changed)
            with gzip.open(folder / 'rl-1.jsonl.gz', 'wt', encoding='utf-8') as handle:
                for row in changed:
                    handle.write(json.dumps(row) + '\n')
            return folder
        cases = [('no_photo', lambda r: r[2].pop('before_sha256'), 'lacks before_sha256'),
                 ('no_source', lambda r: r[2].pop('source_record_sha256'), 'lacks source_record_sha256'),
                 ('empty', lambda r: r[1].update(request='  '), 'nonempty'),
                 ('sft_row', lambda r: r[0].update(pool='sft'), 'pool rl'),
                 ('other_visit', lambda r: r[0].update(visit=2), 'expected visit 1'),
                 ('twice', lambda r: r.append(dict(r[0])), 'repeats'),
                 ('validation', lambda r: r[3].update(split='validation'), 'train split')]
        for name, edit, message in cases:
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                visits.load_visits(generation(name, edit), pool='rl')
        with self.assertRaisesRegex(ValueError, 'accepted_pairs'):
            visits.load_visits(generation('short', lambda r: r.pop()), pool='rl')

    def test_binding_records_to_visits(self):
        generation = visits.load_visits(write_visits(self.root / 'rl-1', 'rl', [1]), pool='rl')
        rows = [manifest_row(i) for i in (3, 0, 5, 1)]                     # the pool's records, in record order
        binding = visits.bind_rows(rows, generation)
        self.assertEqual(binding['eligible'], [0, 1, 2, 3])
        self.assertEqual([e['request'] for e in binding['entries']], [REQUESTS[i] for i in (3, 0, 5, 1)])
        self.assertEqual(binding['by_pair']['pair-5']['role'], 'open')
        self.assertEqual(binding['coverage'], {
            'records': 4, 'accepted_pairs': 6, 'accepted_pairs_without_record': 2, 'eligible': 4, 'left_out': 0,
            'left_out_by_kind': {}, 'eligible_by_kind': {'general/feeling': 1, 'specific/vision': 1,
                                                         'open/bank phrase': 1, 'general/plain': 1},
            'kinds': None,
            'identity_fields_checked': ['before_sha256', 'family_id', 'final_sha256', 'pair_id',
                                        'source_record_sha256']})
        self.assertEqual(binding['config']['mix_sha256'], generation['config']['mix_sha256'])
        # the pilot's kinds: specific requests and plain general ones; the rest are left out, never dropped silently
        kinds = visits.parse_kinds('specific,general/plain')
        self.assertEqual(kinds, ('general/plain', 'specific'))
        pilot = visits.bind_rows(rows, generation, kinds=kinds)
        self.assertEqual(pilot['eligible'], [1, 3])                        # pair-0 (specific) and pair-1 (general/plain)
        self.assertEqual(pilot['entries'][0], None)
        self.assertEqual(pilot['coverage']['left_out_by_kind'], {'general/feeling': 1, 'open/bank phrase': 1})
        self.assertEqual(pilot['coverage']['kinds'], ['general/plain', 'specific'])
        self.assertIsNone(visits.parse_kinds(None))
        self.assertIsNone(visits.parse_kinds(''))
        for bad in ('specific,,general', 'specific/vision/extra', 'feeling'):
            with self.assertRaises(ValueError):
                visits.bind_rows(rows, generation, kinds=visits.parse_kinds(bad))
        # refusals: a record without a visit, a photo that differs, a pair compiled twice, missing identity
        with self.assertRaisesRegex(ValueError, 'no accepted visit'):
            visits.bind_rows(rows + [manifest_row(9)], generation)
        wrong = [dict(r) for r in rows]
        wrong[1]['before_sha256'] = 'another-photo'
        with self.assertRaisesRegex(ValueError, 'before_sha256 differ'):
            visits.bind_rows(wrong, generation)
        with self.assertRaisesRegex(ValueError, 'twice'):
            visits.bind_rows(rows + rows[:1], generation)
        with self.assertRaisesRegex(ValueError, 'before_sha256'):
            visits.bind_rows([{'pair_id': 'pair-0'}], generation)
        # a manifest with only the pair and the photo binds on those two and says so
        thin = visits.bind_rows([{k: r[k] for k in ('pair_id', 'before_sha256')} for r in rows], generation)
        self.assertEqual(thin['coverage']['identity_fields_checked'], ['before_sha256', 'pair_id'])
        # an SFT generation cannot bind an RL pool
        with self.assertRaisesRegex(ValueError, 'RL visit generation'):
            visits.bind_rows(rows, visits.load_visits(write_visits(self.root / 'sft', 'sft', [1])))

    def test_request_map_for_fixed_record_sets(self):
        """Replay and probe edits are SFT pairs: their requests come from an SFT visit generation as a
        {pair_id: text} file (rl_train --request-map)."""
        generation = visits.load_visits(write_visits(self.root / 'sft', 'sft', [1, 2, 3]))
        self.assertEqual(visits.request_map(generation, ['pair-4', 'pair-0'], visit=2),
                         {'pair-4': REQUESTS[4] + ' (visit 2)', 'pair-0': REQUESTS[0] + ' (visit 2)'})
        with self.assertRaisesRegex(ValueError, 'no accepted visit'):
            visits.request_map(generation, ['pair-77'], visit=1)
        with self.assertRaisesRegex(ValueError, 'visit 4'):
            visits.request_map(generation, ['pair-0'], visit=4)


class Order(unittest.TestCase):
    def test_file_order_is_the_default_and_unchanged(self):
        plan = rl.PassPlan(10, 4, passes=2)
        self.assertEqual([plan.ids(u) for u in range(len(plan))],
                         [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9], [0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        self.assertIsNone(plan.shuffle_seed)

    def test_seeded_order_is_a_permutation_per_pass_and_sft_law(self):
        from training.fast.train import pass_order
        plan = rl.PassPlan(103, 8, passes=3, shuffle_seed=20261125)
        self.assertEqual(len(plan), 39)
        per_pass = [[i for u in range(p * 13, (p + 1) * 13) for i in plan.ids(u)] for p in range(3)]
        for p, order in enumerate(per_pass):
            self.assertEqual(sorted(order), list(range(103)))             # every visit once per pass
            self.assertEqual(order, pass_order(103, p, 20261125))         # SFT's own shuffle (sft.shuffle_each_pass)
            self.assertNotEqual(order, list(range(103)))
        self.assertNotEqual(per_pass[0], per_pass[1])
        self.assertEqual(len(plan.ids(12)), 103 - 12 * 8)                  # the real, partial last update
        # the ids of an update are a function of the update index alone: any object, any time
        again = rl.PassPlan(103, 8, passes=3, shuffle_seed=20261125)
        self.assertEqual([again.ids(u) for u in (38, 0, 17)], [plan.ids(u) for u in (38, 0, 17)])
        self.assertNotEqual(rl.PassPlan(103, 8, shuffle_seed=1).ids(0), plan.ids(0))
        self.assertEqual(len(rl.PassPlan(103, 8, passes=3, max_updates=5, shuffle_seed=20261125)), 5)

    def test_members_limit_the_plan(self):
        members = [2, 3, 5, 7, 11, 13, 17]
        plan = rl.PassPlan(20, 3, members=members)
        self.assertEqual([plan.ids(u) for u in range(len(plan))], [[2, 3, 5], [7, 11, 13], [17]])
        shuffled = rl.PassPlan(20, 3, passes=2, members=members, shuffle_seed=4)
        first = [i for u in range(3) for i in shuffled.ids(u)]
        second = [i for u in range(3, 6) for i in shuffled.ids(u)]
        self.assertEqual(sorted(first), members)
        self.assertEqual(sorted(second), members)
        self.assertNotEqual(first, second)
        self.assertEqual(rl.CyclePlan(20, 3, 4, members=members).ids(2), [17, 2, 3])
        self.assertEqual(rl.CyclePlan(5, 3, 4).ids(2), [1, 2, 3])          # unchanged without members
        for bad in ([], [1, 1], [20], [-1]):
            with self.assertRaises(ValueError):
                rl.PassPlan(20, 3, members=bad)

    def test_repeated_photos_per_batch(self):
        """Sibling pairs (same photo) sit next to each other in file order; the count the proposal quotes
        (94.4% of 32-pair batches repeat a photo) is this measure on the real pool."""
        photos = ['photo-%d' % (i // 4) for i in range(96)]               # four pairs per photo, adjacent
        in_order = rl.repeat_share(rl.PassPlan(96, 8), photos)
        self.assertEqual(in_order, {'updates': 12, 'updates_with_a_repeated_photo': 12, 'share': 1.0,
                                    'distinct_photo_share': .25, 'most_copies_in_an_update': 4,
                                    'repeat_pair_share': .75})                # every update: two photos, four pairs each
        shuffled = rl.repeat_share(rl.PassPlan(96, 8, shuffle_seed=3), photos)
        self.assertLess(shuffled['share'], 1.0)
        self.assertGreater(shuffled['distinct_photo_share'], .8)             # a shuffle does not forbid a repeat ...
        self.assertLess(shuffled['repeat_pair_share'], .2)                   # ... it makes it rare
        self.assertLess(shuffled['most_copies_in_an_update'], 4)
        none = rl.repeat_share(rl.PassPlan(96, 8), list(range(96)))
        self.assertEqual((none['share'], none['distinct_photo_share'], none['most_copies_in_an_update'],
                          none['repeat_pair_share']), (0., 1., 1, 0.))
        # the partial last update counts with its real size
        tail = rl.repeat_share(rl.PassPlan(10, 4), ['a', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'h'])
        self.assertEqual((tail['updates_with_a_repeated_photo'], tail['most_copies_in_an_update']), (2, 2))
        self.assertAlmostEqual(tail['distinct_photo_share'], (3 / 4 + 1 + 1 / 2) / 3, places=12)
        self.assertAlmostEqual(tail['repeat_pair_share'], 2 / 10, places=12)


class ToyRecords(unittest.TestCase):
    """Three compiled records on disk (captured ids in the capture's old format) with source identity."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        prompt = ToyPrompt()
        self.files, self.records = [], []
        records = self.root / 'records'
        records.mkdir()
        for i, count in enumerate((4, 7, 4)):
            ids = np.asarray(captured(prompt, count), np.int32)
            record = {'pair_id': 'pair-%d' % i, 'input_ids': ids, 'view_png': png(i),
                      'source_identity': {k: v for k, v in identity(i, 'sft').items() if k not in ('pool', 'split')}}
            if i != 1:
                record['mm_token_type_ids'] = (ids == IMAGE).astype(np.int8)
            self.files.append(records / ('%06d.pkl' % i))
            self.files[-1].write_bytes(pickle.dumps(record))
            self.records.append(record)
        self.meta = {'min_pixels': 1, 'max_pixels': 10 ** 6}
        self.rows = [manifest_row(i) for i in range(3)]

    def rl_photos(self, directory, **bind):
        store = rl_train.RecordStore(self.files, self.rows)
        photos = rl_train.Photos(store, self.meta, None, IMAGE)
        photos.use_visits(visits.bind_rows(self.rows, visits.load_visits(directory, pool='rl'), **bind))
        return photos

    def sft_loaded(self, directory, pass_number):
        """The SFT trainer's own loader on the same record files (as heldout_and_shuffle_proof.py and the
        by-hand check input_sft.py call it)."""
        from training.fast.train import RecordLoader
        generation = visits.load_visits(directory)
        mix = {'pairs': generation['pairs'], 'visits': generation['visits'],
               'config': {**generation['config'], 'prompt_format': rt.REQUEST_ONLY}}
        loader = RecordLoader(self.files, self.meta, None, None, [len(self.files)] * len(generation['config']['passes']),
                              IMAGE, request_mix=mix, updates_per_pass=1)
        return loader, loader._load_records(pass_number - 1, list(range(len(self.files))))


class RlEqualsSftLoader(ToyRecords):
    def test_identical_token_ids_and_photo_tensors(self):
        sft_dir = write_visits(self.root / 'sft', 'sft', [1, 2], n=3)
        with patch.object(rt, 'Prompt', ToyPrompt):
            for number in (1, 2):
                texts = [REQUESTS[i] if number == 1 else '%s (visit %d)' % (REQUESTS[i], number) for i in range(3)]
                rl_dir = write_visits(self.root / ('rl-%d' % number), 'rl', [number], n=3, requests=None)
                if number == 2:                       # the RL file of visit 2 holds the same texts as SFT pass 2
                    self.assertEqual(visits.load_visits(rl_dir, pool='rl')['visits']['pair-1'][0]['request'], REQUESTS[1])
                    rl_dir = write_visits(self.root / 'rl-2-same', 'rl', [1], n=3, requests=texts)
                photos = self.rl_photos(rl_dir)
                loader, loaded = self.sft_loaded(sft_dir, number)
                for i, record in enumerate(loaded):
                    item = photos.item(i)
                    self.assertEqual(record['request_text'], texts[i])
                    self.assertEqual(item['input_ids'].tolist(), record['input_ids'].tolist())
                    self.assertEqual(item['input_ids'].tolist(),
                                     ToyPrompt().request_only_ids(texts[i], rt.image_count(record['input_ids'].tolist(), IMAGE)))
                    self.assertEqual('mm_token_type_ids' in item, 'mm_token_type_ids' in record)
                    if 'mm_token_type_ids' in record:
                        self.assertEqual(item['mm_token_type_ids'].tolist(), record['mm_token_type_ids'].tolist())
                    pixels, grid = loader._image(record)
                    self.assertTrue(torch.equal(item['pixel_values'], pixels))
                    self.assertTrue(torch.equal(item['image_grid_thw'], grid))
                    self.assertEqual(photos.tokens(i), len(record['input_ids']))
                    decoded = ToyTokenizer().decode([t for t in item['input_ids'].tolist() if t != IMAGE])
                    self.assertEqual(decoded, '<|im_start|>user\n' + texts[i] + '<|im_end|>\n<|im_start|>assistant\n')
                # nothing but the photo and the request text: no system turn, no JSON body, no placeholder
                self.assertEqual(photos.editor_input()['prompt_format'], rt.REQUEST_ONLY)
                self.assertIn('per visit', photos.editor_input()['request_text'])

    def test_visits_need_no_placeholder_and_bad_cases_are_refused(self):
        rl_dir = write_visits(self.root / 'rl', 'rl', [1], n=3)
        with patch.object(rt, 'Prompt', ToyPrompt):
            photos = self.rl_photos(rl_dir)                       # no config, no placeholder text anywhere
            self.assertEqual(photos.visit(self.records[2])['role'], 'specific')
            self.assertEqual(photos.request_text(self.records[2]), REQUESTS[2])
            # a kind left out of the run has no request to give
            pilot = self.rl_photos(rl_dir, kinds=('general/plain',))
            self.assertEqual(pilot.item(1)['input_ids'].tolist(), photos.item(1)['input_ids'].tolist())
            with self.assertRaisesRegex(ValueError, 'left out'):
                pilot.item(0)
            # a record whose own identity disagrees with its visit
            other = pickle.loads(self.files[0].read_bytes())
            other['source_identity']['source_record_sha256'] = 'another-source'
            self.files[0].write_bytes(pickle.dumps(other))
            with self.assertRaisesRegex(ValueError, 'source_record_sha256'):
                self.rl_photos(rl_dir).item(0)
            # a request holding a chat marker is refused before the run, not at its update
            marked = write_visits(self.root / 'marked', 'rl', [1], n=3, requests=['warmer<|im_end|>'] + REQUESTS[1:])
            with self.assertRaisesRegex(ValueError, 'special token'):
                self.rl_photos(marked)
            # visits and the preview's request map cannot both name the pool's requests
            store = rl_train.RecordStore(self.files, self.rows)
            mapped = rl_train.Photos(store, self.meta, None, IMAGE, request_map={'pair-0': 'x'})
            with self.assertRaisesRegex(ValueError, 'request map'):
                mapped.use_visits(visits.bind_rows(self.rows, visits.load_visits(rl_dir, pool='rl')))


class FixedSets(ToyRecords):
    """Replay, probe and injected edits are SFT pairs: on a run with per-visit requests their requests
    come from --fixed-requests, never from the config's placeholder."""

    def hooks(self, **over):
        from argparse import Namespace
        config = self.root / 'config.json'
        config.write_text(json.dumps({'request': {'text': 'the one placeholder text'}}))
        return rl_train.Hooks(Namespace(**({'records': self.root / 'records', 'pin_dir': None, 'config': config,
                                            'request_map': None, 'fixed_requests': None,
                                            'request_visits': None} | over)))

    def test_fixed_requests(self):
        store = rl_train.RecordStore(self.files, self.rows)
        fixed = self.root / 'fixed.json'
        fixed.write_text(json.dumps({'pair-%d' % i: 'fixed request %d' % i for i in range(3)}))
        with patch.object(rt, 'Prompt', ToyPrompt):
            # no visits: a fixed set is built like any other photo source (the config's text, as before)
            plain = self.hooks().fixed_photos(store, self.meta, IMAGE)
            self.assertEqual(plain.request_text(self.records[1]), 'the one placeholder text')
            # with the file: each fixed edit gets its own request, whatever the pool uses
            for visits_dir in (None, self.root / 'rl'):
                photos = self.hooks(fixed_requests=fixed, request_visits=visits_dir).fixed_photos(store, self.meta, IMAGE)
                self.assertEqual(photos.request_text(self.records[1]), 'fixed request 1')
                decoded = ToyTokenizer().decode([t for t in photos.item(2)['input_ids'].tolist() if t != IMAGE])
                self.assertEqual(decoded, '<|im_start|>user\nfixed request 2<|im_end|>\n<|im_start|>assistant\n')
            # per-visit requests for the pool and nothing named for the fixed sets: refused, not defaulted
            with self.assertRaisesRegex(ValueError, 'need --fixed-requests'):
                self.hooks(request_visits=self.root / 'rl').fixed_photos(store, self.meta, IMAGE)
            # a fixed edit missing from the file is refused
            fixed.write_text(json.dumps({'pair-0': 'only this one'}))
            with self.assertRaisesRegex(ValueError, 'no request for pair'):
                self.hooks(fixed_requests=fixed).fixed_photos(store, self.meta, IMAGE).item(1)


@unittest.skipUnless((PIN / 'tokenizer.json').exists() and (SMOKE / 'records/000000.pkl').exists()
                     and (SMOKE / 'visits/mix.json').exists(), 'pinned Qwen3.5 processor or SFT smoke run absent')
class RealRlEqualsSftLoader(unittest.TestCase):
    """The pinned Qwen3.5 processor on the SFT loader smoke's real record and its six real Luna visits."""

    def test_identical_token_ids_and_photo_tensor_for_six_real_requests(self):
        from training.fast.train import RecordLoader
        record_file = SMOKE / 'records/000000.pkl'
        record = pickle.loads(record_file.read_bytes())
        meta = pickle.loads((SMOKE / 'records/META.pkl').read_bytes())
        image_id = json.loads((PIN / 'config.json').read_text())['image_token_id']
        generation = visits.load_visits(SMOKE / 'visits')
        self.assertEqual(generation['config']['passes'], [1, 2, 3, 4, 5, 6])
        mix = {'pairs': generation['pairs'], 'visits': generation['visits'],
               'config': {**generation['config'], 'prompt_format': rt.REQUEST_ONLY}}
        loader = RecordLoader([record_file], meta, None, PIN, [1] * 6, image_id, request_mix=mix, updates_per_pass=1)
        row = {k: record['source_identity'][k] for k in ('pair_id', 'before_sha256', 'family_id', 'final_sha256',
                                                         'source_record_sha256') if k in record['source_identity']}
        shared = {}

        def rl_prompt(pin):                             # one RL-side processor for the six requests
            if pin not in shared:
                shared[pin] = RealPrompt(pin)
            return shared[pin]
        RealPrompt = rt.Prompt
        with tempfile.TemporaryDirectory() as folder:
            for number in range(1, 7):
                sft = loader._load_records(number - 1, [0])[0]
                text = generation['visits'][record['pair_id']][number - 1]['request']
                self.assertEqual(sft['request_text'], text)
                directory = Path(folder) / ('rl-%d' % number)
                directory.mkdir()
                visit = {**row, 'pool': 'rl', 'split': 'train', 'visit': 1, 'request': text, 'role': 'specific',
                         'wording_style': 'plain'}
                with gzip.open(directory / 'rl-1.jsonl.gz', 'wt', encoding='utf-8') as handle:
                    handle.write(json.dumps(visit, ensure_ascii=False) + '\n')
                (directory / 'mix.json').write_text(json.dumps({'pool': 'rl', 'accepted_pairs': 1, 'passes': [1]}))
                with patch.object(rt, 'Prompt', rl_prompt):
                    photos = rl_train.Photos(rl_train.RecordStore([record_file], [row]), meta, PIN, image_id)
                    photos.use_visits(visits.bind_rows([row], visits.load_visits(directory, pool='rl')))
                    item = photos.item(0)
                with self.subTest(request=text):
                    self.assertEqual(item['input_ids'].tolist(), sft['input_ids'].tolist())
                    self.assertEqual(item['mm_token_type_ids'].tolist(), sft['mm_token_type_ids'].tolist())
                    pixels, grid = loader._image(sft)
                    self.assertEqual(item['pixel_values'].dtype, pixels.dtype)
                    self.assertTrue(torch.equal(item['pixel_values'], pixels))
                    self.assertTrue(torch.equal(item['image_grid_thw'], grid))
                    decoded = loader.request_prompt.tokenizer.decode([t for t in item['input_ids'].tolist()
                                                                      if t != image_id])
                    self.assertEqual(decoded, '<|im_start|>user\n<|vision_start|><|vision_end|>' + text
                                     + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class LearningRun(unittest.TestCase):
    """rl_train.run with --request-visits and --shuffle-seed on the tiny model."""

    N = 7

    def hooks(self, work):
        from training.fast import test_rl_train

        class Photos(test_rl_train.Photos):
            """The tiny photo items, plus what the trainer asked of the request source."""

            def __init__(self, n, log):
                super().__init__(n)
                self.log, self.binding = log, None

            def use_visits(self, binding):
                self.binding = binding

            def visit(self, record):
                return self.binding['by_pair'][record['pair_id']]

            def item(self, index, kind='root'):
                if self.binding is not None and kind == 'root':
                    entry = self.binding['entries'][index]
                    if entry is None:
                        raise ValueError('record %d was left out of the run' % index)
                    self.log.append((index, entry['request']))
                return super().item(index, kind)

        class Hooks(test_rl_train.Hooks):
            def load(self):
                meta, files, _, _ = super().load()
                rows = [manifest_row(i) for i in range(self.n)]
                return meta, files, [{'pair_id': r['pair_id']} for r in rows], rows

            def photos(self, records, meta, image_token):
                photos = Photos(self.n, self.asked) if len(records) == self.n else test_rl_train.Photos(len(records))
                if len(records) == self.n:
                    self.photo_inputs = photos
                return photos

            def decode(self, row):
                return self.sources[int(row['pair_id'].split('-')[1])]
        hooks = Hooks(work, self.N, full=True, inline=True)
        hooks.asked = []
        return hooks

    def args(self, work, **over):
        from training.fast.test_rl_train import _full_args
        return _full_args(work, **({'passes': 1, 'updates': None, 'groups': 3, 'block_updates': 2,
                                    'repairs': False} | over))

    def test_each_visit_gets_its_own_request_in_seeded_order_and_resume_is_exact(self):
        from training.fast.test_rl_train import _flat
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            directory = write_visits(work / 'rl-1', 'rl', [1], n=self.N + 2)        # two accepted pairs have no record
            common = dict(request_visits=directory, shuffle_seed=11)
            hooks = self.hooks(work)
            straight = rl_train.run(self.args(work, checkpoint_dir=work / 'ck0', **common), hooks)
            plan = rl.PassPlan(self.N, 3, shuffle_seed=11)
            order = [i for u in range(3) for i in plan.ids(u)]
            self.assertNotEqual(order, list(range(self.N)))
            self.assertEqual(sorted(order), list(range(self.N)))
            self.assertEqual([u['record_ids'] for u in straight['updates']], [plan.ids(u) for u in range(3)])
            self.assertEqual([sum(u['terminals'].values()) for u in straight['updates']], [12, 12, 4])
            # every record the run built an input for got its own visit's request
            self.assertEqual({i for i, _ in hooks.asked}, set(range(self.N)))
            self.assertTrue(all(text == REQUESTS[i % len(REQUESTS)] for i, text in hooks.asked))
            visits_report = straight['request_visits']
            self.assertEqual(visits_report['coverage']['eligible'], self.N)
            self.assertEqual(visits_report['coverage']['accepted_pairs_without_record'], 2)
            self.assertEqual(straight['visit_order'], {'shuffle_seed': 11, 'order': 'seeded shuffle of each pass',
                                                       'no_repeat_photo': False, 'updates_in_the_pass': len(plan),
                                                       'visits_per_pass': self.N,
                                                       'photo_repeats': rl.repeat_share(plan, ['before-%d' % (i // 2)
                                                                                               for i in range(self.N)])})
            self.assertEqual(straight['updates'][0]['visit_kinds'],
                             dict(sorted({'%s/%s' % KINDS[i % 6]: 1 for i in plan.ids(0)}.items())))
            # stop after the first block (2 updates), resume: the same order, weights and losses
            ck = work / 'ck'
            first = rl_train.run(self.args(work, out=work / 'a', checkpoint_dir=ck, max_updates=2, **common),
                                 self.hooks(work))
            resumed = rl_train.run(self.args(work, out=work / 'b', checkpoint_dir=ck, resume=True, **common),
                                   self.hooks(work))
            self.assertEqual(resumed['resumed_from']['update'], 2)
            self.assertEqual([u['record_ids'] for u in first['updates'] + resumed['updates']],
                             [u['record_ids'] for u in straight['updates']])
            self.assertTrue(torch.equal(_flat(straight['final_state']), _flat(resumed['final_state'])))
            self.assertEqual([u['loss'] for u in straight['updates']],
                             [u['loss'] for u in first['updates'] + resumed['updates']])
            # a checkpoint of the shuffled run is refused by another order, by file order and by other visits
            for name, change in (('seed', dict(shuffle_seed=12)), ('file', dict(shuffle_seed=None)),
                                 ('kinds', dict(visit_kinds='specific'))):
                with self.subTest(name), self.assertRaisesRegex(ValueError, 'different RL run'):
                    rl_train.run(self.args(work, out=work / name, checkpoint_dir=ck, resume=True,
                                           **(common | change)), self.hooks(work))
            # file order is still what a run without the seed does
            plain = rl_train.run(self.args(work, out=work / 'plain', request_visits=directory, max_updates=1),
                                 self.hooks(work))
            self.assertEqual(plain['updates'][0]['record_ids'], [0, 1, 2])
            self.assertEqual(plain['visit_order']['order'], 'file order')

    def test_kinds_limit_the_run_and_options_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            directory = write_visits(work / 'rl-1', 'rl', [1], n=self.N)
            hooks = self.hooks(work)
            report = rl_train.run(self.args(work, request_visits=directory, visit_kinds='specific,general/plain',
                                            groups=2), hooks)
            eligible = [i for i in range(self.N) if KINDS[i % 6] in (('specific', 'vision'), ('general', 'plain'),
                                                                     ('specific', 'plain'), ('specific', 'old_rigid'))]
            self.assertEqual(eligible, [0, 1, 2, 4, 6])
            self.assertEqual([i for u in report['updates'] for i in u['record_ids']], eligible)
            self.assertEqual({i for i, _ in hooks.asked}, set(eligible))          # left-out records are never built
            self.assertEqual(report['planned_updates'], 3)
            self.assertEqual(report['request_visits']['coverage']['left_out_by_kind'],
                             {'general/feeling': 1, 'open/bank phrase': 1})
            self.assertEqual(report['corpus']['records'], 5)
            for name, over, message in (
                    ('two_passes', dict(request_visits=directory, passes=2), 'one visit'),
                    ('map_too', dict(request_visits=directory, request_map=work / 'm.json', scan_seeds='3',
                                     updates=1, passes=None), 'request map'),
                    ('kinds_alone', dict(visit_kinds='specific'), '--request-visits'),
                    ('repairs', dict(request_visits=directory, repairs=True), '--no-repairs'),
                    ('cycle_shuffle', dict(shuffle_seed=3, passes=None, updates=2), 'passes')):
                (work / 'm.json').write_text('{}')
                with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                    rl_train.run(self.args(work, out=work / name, **over), self.hooks(work))


if __name__ == '__main__':
    unittest.main()
