"""CPU checks for --request-visits: one preselected request per (pair, 1-based pass).

The editor input is the photo and the request text only (owner, 22 Nov 2026).
Toy processors render both the capture's system+JSON format (for the stored-id
guard) and the request-only format; expected ids are spelled out independently.
Reuses the tiny Qwen/decoder fixtures of test_train for an exact resume through run().
"""
import gzip
import hashlib
import json
import pickle
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.fast import checkpoint, retokenize as rt, test_train, visits as vs
from training.fast.test_backbone import END, IMAGE, START
from training.fast.train import PassPlan, RecordLoader, _records, load_request_mix, parser, run

PASSES = 6


class ToyTokenizer:
    def __call__(self, text, **kwargs):
        before, after = text.split('<image>')
        return {'input_ids': [ord(c) + 100 for c in before] + [9] + [ord(c) + 100 for c in after]}


class ToyProcessor:
    """System turn -> 'S:<text>|'; user turn -> 'U:<image><text>'; then '\\nassistant'."""
    tokenizer = ToyTokenizer()

    def apply_chat_template(self, messages, **kwargs):
        parts = ['S:%s|' % m['content'] if m['role'] == 'system' else 'U:<image>' + m['content'][1]['text']
                 for m in messages]
        return ''.join(parts) + '\nassistant'


class ToyPrompt(rt.Prompt):
    def __init__(self, pin_dir=None):
        self.processor = ToyProcessor()
        self.tokenizer = self.processor.tokenizer
        self.image_id = 9


def toy_ids(text, count):
    """Independent spelling of the toy request-only input: no system part, no JSON."""
    return [ord(c) + 100 for c in 'U:'] + [9] * count + [ord(c) + 100 for c in text + '\nassistant']


def identity(pid):
    return {'pair_id': pid, 'family_id': 'family-' + pid, 'before_sha256': 'before-' + pid,
            'source_record_sha256': 'source-' + pid, 'original_program_sha256': 'program-' + pid}


def write_index(records, files, identities):
    with open(records / vs.INDEX_NAME, 'w') as handle:
        for path, ident in zip(files, identities):
            handle.write(json.dumps({'file': path.name, 'identity': ident}) + '\n')


def write_visits(folder, identities, texts, *, accepted=None, edit=None):
    folder.mkdir(parents=True, exist_ok=True)
    mix = {'pool': 'sft', 'accepted_pairs': len(identities) if accepted is None else accepted,
           'passes': list(range(1, PASSES + 1)), 'seed': 'test', 'base_writer_policy': 'scoped-amount-v4'}
    (folder / 'mix.json').write_text(json.dumps(mix))
    for number in range(1, PASSES + 1):
        rows = [dict(ident, pool='sft', split='train', visit=number, request=texts[ident['pair_id']][number - 1],
                     role='general' if number % 2 else 'specific', slot='ABCDEF'[number - 1],
                     wording_style='plain', source='luna') for ident in identities]
        if edit is not None:
            rows = edit(number, rows)
        with gzip.open(folder / ('sft-%d.jsonl.gz' % number), 'wt', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')


class RequestVisits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.records = self.root / 'records'
        self.records.mkdir()
        self.meta = {'role_prompt': 'capture system', 'request': {'text': 'mechanical'}}
        (self.records / 'META.pkl').write_bytes(pickle.dumps(self.meta))
        self.identities = [identity(str(i)) for i in range(3)]
        self.files = []
        for i, ident in enumerate(self.identities):
            ids = np.asarray(ToyPrompt().ids(self.meta['role_prompt'], self.meta['request'], i + 2), np.int32)
            record = {'pair_id': ident['pair_id'], 'input_ids': ids, 'decoder_trace': {'keep': [1, 2, i]},
                      'view_png': b'unchanged image fixture', 'image_grid_thw': np.array([[1, 4, 4]]),
                      'source_identity': ident}
            if i != 1:
                record['mm_token_type_ids'] = (ids == 9).astype(np.int8)
            path = self.records / ('%06d.pkl' % i)
            path.write_bytes(pickle.dumps(record))
            self.files.append(path)
        write_index(self.records, self.files, self.identities)
        # Pair 0 repeats a text (passes 2 and 5): visits are used as drawn, not deduplicated.
        self.texts = {ident['pair_id']: ['café %s pass %d' % (ident['pair_id'], n) for n in range(1, PASSES + 1)]
                      for ident in self.identities}
        self.texts['0'][4] = self.texts['0'][1]
        self.visits = self.root / 'visits'
        write_visits(self.visits, self.identities, self.texts)

    def args(self, *extra, visits=True):
        argv = ['--records', str(self.records), '--model-dir', '-', '--pin-dir', '-', '--open-items', '-',
                '--out', str(self.root / 'train'), '--passes', str(PASSES), '--batch', '2', '--microbatch', '1']
        if visits:
            argv += ['--request-visits', str(self.visits)]
        return parser().parse_args(argv + list(extra))

    def mix(self, *extra, **kwargs):
        with patch.object(rt, 'Prompt', ToyPrompt):
            return load_request_mix(self.args(*extra, **kwargs), self.meta)

    def loader(self, mix):
        return RecordLoader(self.files, self.meta, None, None, [], 9, request_mix=mix, updates_per_pass=2)

    def test_each_pass_uses_its_visit_and_resume_repeats_it(self):
        before = {p: p.read_bytes() for p in self.records.iterdir()}
        mix = self.mix()
        self.assertEqual(mix['coverage'], {'records': 3, 'accepted_pairs': 3, 'accepted_pairs_without_record': 0})
        self.assertEqual(mix['config']['prompt_format'], rt.REQUEST_ONLY)
        self.assertNotIn('system_prompt', mix['config'])
        plan = PassPlan(3, PASSES, 2, 1)
        # Two updates per pass; the second holds the one-record tail.
        self.assertEqual([k for k in plan.keys if k[0] < 2], [(0, [0]), (0, [1]), (1, [2])])
        loader = self.loader(mix)
        seen = {}
        with patch.object(rt, 'Prompt', ToyPrompt):
            for update, indices in plan.keys:
                for index, record in zip(indices, loader._load_records(update, indices)):
                    pid, number = record['pair_id'], update // 2 + 1
                    text = self.texts[pid][number - 1]
                    raw = pickle.loads(self.files[index].read_bytes())
                    self.assertEqual(record['request_text'], text)
                    self.assertEqual(record['input_ids'].tolist(), toy_ids(text, index + 2))
                    self.assertEqual(record['input_ids'].tolist(), ToyPrompt().request_only_ids(text, index + 2))
                    self.assertEqual(record['input_ids'].dtype, raw['input_ids'].dtype)
                    self.assertEqual(record['request_visit'], {'pass': number, 'role': 'general' if number % 2
                                                               else 'specific', 'slot': 'ABCDEF'[number - 1],
                                                               'wording_style': 'plain', 'source': 'luna'})
                    self.assertEqual(record['request_role'], record['request_visit']['role'])
                    if 'mm_token_type_ids' in raw:
                        np.testing.assert_array_equal(record['mm_token_type_ids'], record['input_ids'] == 9)
                    for key in raw.keys() - {'input_ids', 'mm_token_type_ids'}:
                        self.assertEqual(record[key] if not isinstance(raw[key], np.ndarray) else record[key].tolist(),
                                         raw[key] if not isinstance(raw[key], np.ndarray) else raw[key].tolist())
                    seen.setdefault(pid, []).append(record['request_text'])
            self.assertEqual(seen, self.texts)
            # A fresh worker started at a later update (resume) gets the same visit.
            resumed = self.loader(mix)._load_records(9, [2])[0]
            np.testing.assert_array_equal(resumed['input_ids'], loader._load_records(9, [2])[0]['input_ids'])
            self.assertEqual(resumed['request_visit']['pass'], 5)
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_shuffled_passes_keep_each_pass_bound_to_its_visit(self):
        # sft.shuffle_each_pass: the order inside a pass changes, the request of (pair, pass) does not.
        mix = self.mix()
        plan = PassPlan(3, PASSES, 2, 1, shuffle_seed=5)
        self.assertNotEqual(plan.keys, PassPlan(3, PASSES, 2, 1).keys)
        loader = self.loader(mix)
        seen, orders = {}, []
        with patch.object(rt, 'Prompt', ToyPrompt):
            for update, indices in plan.keys:
                for index, record in zip(indices, loader._load_records(update, indices)):
                    pid, number = record['pair_id'], update // 2 + 1
                    self.assertEqual(record['request_text'], self.texts[pid][number - 1])
                    self.assertEqual(record['request_visit']['pass'], number)
                    seen.setdefault(pid, []).append(record['request_text'])
                    orders.append((number, index))
        # Every pair met every pass once, in pass order, whatever its place inside the pass.
        self.assertEqual(seen, self.texts)
        self.assertEqual(sorted(orders), [(number, index) for number in range(1, PASSES + 1) for index in range(3)])

    def test_option_errors(self):
        cases = [(('--updates', '4'), 'timing mode'),
                 (('--passes', '7'), 'exceeds the 6 visit files'),
                 (('--eval-records', str(self.records)), 'needs --eval-visits')]
        for extra, message in cases:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                self.mix(*extra)
        with patch.object(rt, 'Prompt', side_effect=AssertionError('unexpected tokenizer')):
            self.assertIsNone(load_request_mix(self.args(visits=False), self.meta))

    def test_request_candidates_and_its_options_are_gone(self):
        """Plan of record code.request_candidates_removed (25 Nov 2026): the trainer no longer knows the
        candidate options; the visit files are the only request source."""
        import contextlib
        import io
        candidates = self.root / 'candidates.jsonl'
        candidates.write_text(json.dumps({'pair_id': '0', 'requests': [{'kind': 'a', 'text': 'b'}]}) + '\n')
        for extra in (('--request-candidates', str(candidates)), ('--request-seed', '3'),
                      ('--request-weights', '{"plain": 2}'), ('--request-system-prompt-file', str(candidates))):
            with self.subTest(extra=extra), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.args(*extra)
        self.assertFalse(any(hasattr(self.args(), name) for name in
                             ('request_candidates', 'request_seed', 'request_weights', 'request_system_prompt_file')))

    def test_default_loader_does_not_tokenize(self):
        """Without --request-visits the loader keeps every record's stored ids and builds no tokenizer."""
        with patch.object(rt, 'Prompt', side_effect=AssertionError('unexpected tokenizer')):
            records = self.loader(None)._load_records(5, [0, 1])
        for index, record in enumerate(records):
            stored = pickle.loads(self.files[index].read_bytes())
            self.assertEqual(record['input_ids'].tolist(), stored['input_ids'].tolist())
            self.assertNotIn('request_text', record)
            self.assertNotIn('request_visit', record)

    def test_stored_ids_that_cannot_be_rebuilt_refuse_before_model_allocation(self):
        """The guard that this tokenizer reproduces the capture's own ids (it used to be tested through the
        candidate option): a changed stored id stops the run before the model is built."""
        from training.fast import train
        record = pickle.loads(self.files[1].read_bytes())
        record['input_ids'][0] += 1
        self.files[1].write_bytes(pickle.dumps(record))
        with self.assertRaisesRegex(ValueError, r'cannot reproduce.*000001.pkl.*refusing to train with --request-visits'):
            self.mix()
        with patch.object(rt, 'Prompt', ToyPrompt), patch.object(train, 'parser') as parse, \
                patch.object(train, 'build_model') as build:
            parse.return_value.parse_args.return_value = self.args()
            with self.assertRaisesRegex(ValueError, 'refusing to train'):
                train.main()
        build.assert_not_called()

    def test_identity_binds_records_to_visits(self):
        bad = [dict(self.identities[0]), *self.identities[1:]]
        bad[0]['original_program_sha256'] = 'another human edit'
        write_index(self.records, self.files, bad)
        with self.assertRaisesRegex(ValueError, 'original_program_sha256 differ'):
            self.mix()
        write_index(self.records, self.files, [{**ident, 'family_id': 'x'} for ident in self.identities])
        with self.assertRaisesRegex(ValueError, 'family_id differ'):
            self.mix()
        write_index(self.records, self.files, [self.identities[0], self.identities[0], self.identities[2]])
        with self.assertRaisesRegex(ValueError, 'compiled twice'):
            self.mix()
        unknown = [*self.identities[:2], identity('not accepted')]
        write_index(self.records, self.files, unknown)
        with self.assertRaisesRegex(ValueError, 'no accepted visit'):
            self.mix()
        # The embedded identity must match the index, so a stale pickle cannot pass by pair id.
        stale = dict(self.identities[1], source_record_sha256='older source')
        write_index(self.records, self.files, [self.identities[0], stale, self.identities[2]])
        write_visits(self.visits, [self.identities[0], stale, self.identities[2]], self.texts)
        with self.assertRaisesRegex(ValueError, 'embedded source_identity'):
            self.mix()
        (self.records / vs.INDEX_NAME).unlink()
        with self.assertRaisesRegex(ValueError, 'RECORD_INDEX.jsonl is missing'):
            self.mix()

    def test_special_token_text_is_refused(self):
        class Special(ToyPrompt):
            def __init__(self, pin_dir=None):
                super().__init__(pin_dir)
                self.tokenizer = ToyTokenizer()  # own instance: the processor's is shared across tests
                self.tokenizer.all_special_tokens = ['<|im_end|>']

        self.texts['1'][2] = 'darker<|im_end|> please'
        write_visits(self.visits, self.identities, self.texts)
        with patch.object(rt, 'Prompt', Special), self.assertRaisesRegex(ValueError, r"special token.*im_end"):
            load_request_mix(self.args(), self.meta)

    def test_load_time_lookup_checks_the_loaded_record(self):
        mix = self.mix()
        record = pickle.loads(self.files[0].read_bytes())
        self.assertEqual(vs.lookup(mix, record, 2)['request'], self.texts['0'][1])
        for change, message in ((dict(record, source_identity=None), 'source_identity'),
                                (dict(record, source_identity={**self.identities[0], 'before_sha256': 'x'}),
                                 'before_sha256'),
                                (dict(record, pair_id='missing'), 'no accepted visit')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                vs.lookup(mix, change, 1)
        with self.assertRaisesRegex(ValueError, 'outside the 6 visit files'):
            vs.lookup(mix, record, 7)

    def test_visit_files_are_checked(self):
        def drop(number, rows):
            return rows[:-1] if number == 3 else rows

        def repeat(number, rows):
            return rows + rows[:1] if number == 2 else rows

        def renumber(number, rows):
            return [dict(r, visit=1) for r in rows] if number == 4 else rows

        def blank(number, rows):
            return [dict(rows[0], request=' '), *rows[1:]] if number == 5 else rows

        def held_out(number, rows):
            return [dict(rows[0], split='val'), *rows[1:]]

        def program(number, rows):
            return [dict(rows[0], original_program_sha256='x'), *rows[1:]] if number == 6 else rows

        cases = [(drop, 'covers 2 pairs'), (repeat, 'repeats within pass 2'), (renumber, 'expected visit 4'),
                 (blank, 'nonempty'), (held_out, 'train split'), (program, 'differ from pass 1')]
        for edit, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                write_visits(self.visits, self.identities, self.texts, edit=edit)
                vs.load_visits(self.visits)
        write_visits(self.visits, self.identities, self.texts, accepted=4)
        with self.assertRaisesRegex(ValueError, 'accepted_pairs 4'):
            vs.load_visits(self.visits)

    def test_resume_rejects_a_different_visit_generation(self):
        mix = self.mix()
        (self.root / 'STATE.json').write_text(json.dumps({'request_mix': mix['config']}))
        self.texts['2'][3] = 'a different fourth request'
        write_visits(self.visits, self.identities, self.texts)
        changed = self.mix()
        self.assertNotEqual(changed['config']['files']['sft-4.jsonl.gz'], mix['config']['files']['sft-4.jsonl.gz'])
        with self.assertRaisesRegex(ValueError, 'request_mix'):
            checkpoint.load(self.root, backbone=[], decoder=None, optimizer=None, device='cpu',
                            info={'request_mix': changed['config']})

    def test_manifest_joins_native_rows_by_identity(self):
        calls = [{'op': 'exposure', 'params': {'Exposure2012': -0.62}}]
        digest = vs.program_sha256(calls)
        ident = dict(identity('0'), original_program_sha256=digest, final_sha256='final-0')
        write_visits(self.visits, [ident], {'0': self.texts['0']})

        def native(**changes):
            row = {'pair_id': '0', 'family_id': ident['family_id'], 'before_sha256': ident['before_sha256'],
                   'final_sha256': 'final-0', 'source_record_sha256': ident['source_record_sha256'],
                   'split': 'train', 'training_admitted': False, 'prompt_admission': 'pending_joint_labeling_design',
                   'original_program': {'calls': calls, 'program_sha256': digest},
                   'r2': {'before_jpg': {'sha256': ident['before_sha256']}}}
            row.update(changes)
            return row

        pairs, native_path, out = self.root / 'pairs.jsonl.gz', self.root / 'native.jsonl.gz', self.root / 'm.jsonl.gz'
        with gzip.open(pairs, 'wt') as handle:
            for row in (dict(ident, pool='sft', split='train'), dict(identity('9'), pool='rl', split='train')):
                handle.write(json.dumps(row) + '\n')

        def write_native(*rows):
            with gzip.open(native_path, 'wt') as handle:
                for row in rows:
                    handle.write(json.dumps(row) + '\n')

        other = native(pair_id='5')
        write_native(other, native())
        report = vs.build_manifest(self.visits, pairs, native_path, out)
        self.assertEqual(report['rows'], 1)
        with gzip.open(out, 'rt') as handle:
            (row,) = [json.loads(line) for line in handle]
        release = row.pop('release')
        self.assertEqual(row, native())
        self.assertEqual((release['label_outcome'], release['pool']), ('accepted', 'sft'))
        self.assertEqual(vs.record_identity(row), ident)
        cases = [(native(original_program={'calls': calls + calls, 'program_sha256': digest}), 'do not hash'),
                 (native(source_record_sha256='other'), 'source_record_sha256 differ'),
                 (native(split='val'), 'split=train'),
                 (native(r2={'before_jpg': {'sha256': 'other'}}), 'r2.before_jpg')]
        for bad, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                write_native(bad)
                vs.build_manifest(self.visits, pairs, native_path, out)
        write_native(other)
        with self.assertRaisesRegex(ValueError, 'missing from'):
            vs.build_manifest(self.visits, pairs, native_path, out)


class RunTokenizer:
    """Toy ids inside the tiny Qwen vocabulary, with real vision start/end tokens."""

    def __call__(self, text, **kwargs):
        ids = []
        for part in re.split(r'(<vs>|<image>|<ve>)', text):
            special = {'<vs>': START, '<image>': IMAGE, '<ve>': END}.get(part)
            ids.extend([special] if special is not None else [20 + ord(c) % 250 for c in part])
        return {'input_ids': ids}


class RunProcessor:
    tokenizer = RunTokenizer()

    def apply_chat_template(self, messages, **kwargs):
        system = ''.join(m['content'] for m in messages if m['role'] == 'system')
        return system + '<vs><image><ve>' + messages[-1]['content'][1]['text'] + '\nassistant'


class RunPrompt(rt.Prompt):
    def __init__(self, pin_dir=None):
        self.processor = RunProcessor()
        self.tokenizer = self.processor.tokenizer
        self.image_id = IMAGE


class VisitsThroughRun(unittest.TestCase):
    """run() with visits: a 4-record batch leaves a 2-record pass tail; resume equals a straight run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.records = self.root / 'records'
        self.records.mkdir()
        meta = test_train.write_records(self.records)
        meta.update(role_prompt='capture system', request={'text': 'mechanical'})
        (self.records / 'META.pkl').write_bytes(pickle.dumps(meta))
        files = _records(self.records)
        identities = []
        for path in files:
            record = pickle.loads(path.read_bytes())
            count = rt.image_count(record['input_ids'].tolist(), IMAGE)
            record['input_ids'] = np.asarray(RunPrompt().ids('capture system', {'text': 'mechanical'}, count), np.int32)
            ident = identity(record['pair_id'])
            record['source_identity'] = ident
            path.write_bytes(pickle.dumps(record))
            identities.append(ident)
        write_index(self.records, files, identities)
        texts = {i['pair_id']: ['%s wants pass %d a bit brighter' % (i['pair_id'], n) for n in range(1, PASSES + 1)]
                 for i in identities}
        self.visits = self.root / 'visits'
        write_visits(self.visits, identities, texts)
        self.digest = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()

    def train(self, out, *extra, eval_files=()):
        args = parser().parse_args(['--records', str(self.records), '--model-dir', '-', '--pin-dir', '-',
                                    '--open-items', '-', '--out', str(out), '--device', 'cpu', '--workers', '0',
                                    '--batch', '4', '--microbatch', '2', '--passes', '2', '--backbone-lr', '1e-3',
                                    '--request-visits', str(self.visits), *extra])
        model, decoder = test_train.models()
        meta = pickle.loads((self.records / 'META.pkl').read_bytes())
        with patch.object(rt, 'Prompt', RunPrompt):
            report = run(args, model=model, decoder=decoder, qwen=model.model, files=_records(self.records),
                         meta=meta, device='cpu', eval_files=eval_files, log=lambda *_: None)
        return model, decoder, report

    def test_resume_with_visits_equals_straight_run(self):
        straight, straight_decoder, report = self.train(self.root / 'straight')
        self.assertEqual(report['planned_updates'], 4)
        self.assertEqual(report['request_mix']['version'], vs.VISIT_VERSION)
        self.assertEqual(report['request_visits_coverage']['accepted_pairs_without_record'], 0)
        ck = self.root / 'ck'
        self.train(self.root / 'first', '--max-updates', '1', '--checkpoint-dir', str(ck), '--checkpoint-every', '1')
        resumed, resumed_decoder, second = self.train(self.root / 'second', '--checkpoint-dir', str(ck), '--resume')
        self.assertEqual(second['start_update'], 1)
        for (n, a), (_, b) in zip(straight.named_parameters(), resumed.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)
        for (n, a), (_, b) in zip(straight_decoder.named_parameters(), resumed_decoder.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)
        self.assertEqual(hashlib.sha256(b''.join(p.read_bytes() for p in _records(self.records))).hexdigest(),
                         self.digest)

    def test_run_refuses_heldout_evaluation_with_visits(self):
        with self.assertRaisesRegex(ValueError, 'held-out evaluation is not wired'):
            self.train(self.root / 'eval', eval_files=_records(self.records)[:2])

    def validation(self):
        """A held-out folder of two records with their own identities, labels and visit generation."""
        held = self.root / 'heldout'
        held.mkdir()
        (held / 'META.pkl').write_bytes((self.records / 'META.pkl').read_bytes())
        identities, texts = [], {}
        for i, path in enumerate(_records(self.records)[:2]):
            record = pickle.loads(path.read_bytes())
            ident = identity('val-%d' % i)
            record['pair_id'], record['source_identity'] = ident['pair_id'], ident
            (held / path.name).write_bytes(pickle.dumps(record))
            identities.append(ident)
            texts[ident['pair_id']] = ['held %d slot %s' % (i, slot) for slot in 'ABCDEF']
        write_index(held, _records(held), identities)
        labels = self.root / 'shard-0' / 'editor-labels.jsonl.gz'
        labels.parent.mkdir()
        with gzip.open(labels, 'wt', encoding='utf-8') as handle:
            for ident in identities:
                for k, slot in enumerate('ABCDEF'):
                    handle.write(json.dumps(dict(ident, pool='sft', slot=slot, request=texts[ident['pair_id']][k],
                                                 role='specific' if slot in 'DE' else 'general',
                                                 wording_style='plain', source='luna',
                                                 writer_policy='scoped-amount-v4')) + '\n')
        return held, labels, texts

    def test_heldout_evaluation_shows_every_record_with_all_six_requests(self):
        held, labels, texts = self.validation()
        out = self.root / 'val-visits'
        built = vs.build_validation_visits([labels], out)
        self.assertEqual((built['accepted_pairs'], built['label_rows']), (2, 12))
        mix = json.loads((out / 'mix.json').read_text())
        self.assertEqual((mix['split'], mix['slots'], mix['passes']), ('validation', 'ABCDEF', [1, 2, 3, 4, 5, 6]))
        # A validation generation cannot train, and a training generation cannot evaluate.
        with self.assertRaisesRegex(ValueError, 'validation visit generation; a train one is needed'):
            vs.load_visits(out)
        with self.assertRaisesRegex(ValueError, 'train visit generation; a validation one is needed'):
            vs.load_visits(self.visits, split='validation')
        with self.assertRaisesRegex(ValueError, 'exists'):
            vs.build_validation_visits([labels], out)
        loaded = vs.load_visits(out, split='validation')
        self.assertEqual({p: [e['request'] for e in v] for p, v in loaded['visits'].items()}, texts)
        self.assertEqual([e['slot'] for e in loaded['visits']['val-0']], list('ABCDEF'))

        args = parser().parse_args(['--records', str(self.records), '--model-dir', '-', '--pin-dir', '-',
                                    '--open-items', '-', '--out', str(self.root / 'e'), '--device', 'cpu',
                                    '--workers', '0', '--batch', '4', '--microbatch', '2', '--passes', '2',
                                    '--backbone-lr', '1e-3', '--request-visits', str(self.visits),
                                    '--eval-records', str(held), '--eval-visits', str(out), '--eval-every', '2',
                                    '--eval-microbatch', '2'])
        from training.fast.train import load_eval_mix
        eval_mix = load_eval_mix(args, _records(held))
        self.assertEqual(eval_mix['coverage'], {'records': 2, 'accepted_pairs': 2, 'accepted_pairs_without_record': 0})
        # The loader gives record i its slot-k request, in the request-only input.
        loader = RecordLoader(_records(held), {}, None, None, [1] * 6, IMAGE, request_mix=eval_mix,
                              updates_per_pass=1)
        with patch.object(rt, 'Prompt', RunPrompt):
            for k in range(6):
                for i, record in enumerate(loader._load_records(k, [0, 1])):
                    self.assertEqual(record['request_text'], 'held %d slot %s' % (i, 'ABCDEF'[k]))
                    self.assertEqual(record['request_visit']['slot'], 'ABCDEF'[k])
        model, decoder = test_train.models()
        meta = pickle.loads((self.records / 'META.pkl').read_bytes())
        with patch.object(rt, 'Prompt', RunPrompt):
            report = run(args, model=model, decoder=decoder, qwen=model.model, files=_records(self.records),
                         meta=meta, device='cpu', eval_files=_records(held), log=lambda *_: None, eval_mix=eval_mix)
        # Before pass 1, at the end of pass 1 and at the end of pass 2.
        self.assertEqual([e['update'] for e in report['evals']], [0, 2, 4])
        for entry in report['evals']:
            result = entry['heldout']
            self.assertEqual((result['records'], result['inputs']), (2, 12))
            self.assertEqual([(v['visit'], v['slot']) for v in result['by_visit']], list(enumerate('ABCDEF', 1)))
            self.assertAlmostEqual(sum(v['sft_mean'] for v in result['by_visit']) / 6, result['sft_mean'], places=5)
        self.assertEqual(report['eval_visits']['split'], 'validation')
        # Evaluation does not change training: the same run without it ends on the same weights.
        plain, plain_decoder, _ = self.train(self.root / 'plain')
        for (n, a), (_, b) in zip(plain.named_parameters(), model.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)
        for (n, a), (_, b) in zip(plain_decoder.named_parameters(), decoder.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)

    def test_validation_visits_need_all_six_slots_and_a_matching_folder(self):
        held, labels, _ = self.validation()
        rows = [json.loads(line) for line in gzip.open(labels, 'rt')]
        short = self.root / 'shard-1' / 'editor-labels.jsonl.gz'
        short.parent.mkdir()
        with gzip.open(short, 'wt') as handle:
            for row in rows[:-1]:
                handle.write(json.dumps(row) + '\n')
        with self.assertRaisesRegex(ValueError, 'lack one of the six slots'):
            vs.build_validation_visits([short], self.root / 'bad')
        out = self.root / 'val-visits'
        vs.build_validation_visits([labels], out)
        args = parser().parse_args(['--records', str(self.records), '--model-dir', '-', '--pin-dir', '-',
                                    '--open-items', '-', '--out', '-', '--request-visits', str(self.visits),
                                    '--eval-records', str(held), '--eval-visits', str(out)])
        from training.fast.train import load_eval_mix
        with self.assertRaisesRegex(ValueError, 'have no held-out record'):
            load_eval_mix(args, _records(held)[:1])
        args.request_visits = None
        with self.assertRaisesRegex(ValueError, 'goes with --request-visits'):
            load_eval_mix(args, _records(held))


if __name__ == '__main__':
    unittest.main()
