"""CPU checks of program-less RL records (training.fast.rl_capture).

- on the SFT loader smoke's real pair (its original JPEG, its compiled record, the pinned Qwen3.5
  processor; skipped when absent): the program-less record carries the same input_ids,
  image_grid_thw, mm_token_type_ids and view as the compiled record, and the trainer builds the
  same initial turn and the same photo tensor from either
- with a toy processor (always): the record's fields, the sha256 check of the photo, the compile
  tool's folder (record i <- manifest row i, META copied, index, report, rerun, failures), the
  trainer's photo inputs accepting such records, and the refusal of everything that needs the
  human edit (batch.collate, hence SFT, replay, probes, warmup)
- the download-link file for fetch_many.py

Run: python -B -m unittest training.fast.test_rl_capture
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
import stat
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.fast import retokenize as rt
from training.fast import rl, rl_capture, rl_train
from training.fast import test_support as ts          # puts the open_items folder on sys.path
from training.fast.test_rl_request_only import IMAGE, PIN, SMOKE, ToyProcessor, ToyTokenizer

META = {'role_prompt': 'Mechanical original-action timing diagnostic.', 'request': {'mechanical': 'timing timing'},
        'min_pixels': 1, 'max_pixels': 10 ** 6, 'taps': (0, 16, 32)}
_OPENCV = {}


def setUpModule():
    """rl_capture's compile setup switches OpenCV's optimized paths off, as a compile worker must, and these
    tests run it in this process. The metered test renderer every trainer test shares (test_support.frame)
    binds those flags into its identity and refuses to render once they differ: in one run of the whole
    suite every renderer test after this module then failed with "configuration changed" (found
    26 Nov 2026). The flags are put back when this module is done."""
    import cv2
    _OPENCV.update(optimized=cv2.useOptimized(), opencl=cv2.ocl.useOpenCL())


def tearDownModule():
    import cv2
    cv2.setUseOptimized(_OPENCV['optimized'])
    cv2.ocl.setUseOpenCL(_OPENCV['opencl'])


class GridImageProcessor:
    """A toy image processor whose grid follows the view's size, like the real one."""
    merge_size = 2

    def __call__(self, images, min_pixels, max_pixels, return_tensors):
        image = np.asarray(images[0], np.float32)
        h, w = max(2, image.shape[0] // 64 * 2), max(2, image.shape[1] // 64 * 2)
        return {'pixel_values': torch.from_numpy(image.reshape(-1, 3).copy()), 'image_grid_thw': torch.tensor([[1, h, w]])}


class GridProcessor(ToyProcessor):
    image_processor = GridImageProcessor()


class GridPrompt(rt.Prompt):
    def __init__(self, pin_dir=None):
        self.processor = GridProcessor()
        self.tokenizer = self.processor.tokenizer
        self.image_id = IMAGE


def jpeg(folder, seed, height=300, width=420):
    """A JPEG named by its sha256, as the photo folders hold them; returns (sha256, path)."""
    import cv2
    rng = np.random.default_rng(seed)
    ok, data = cv2.imencode('.jpg', rng.integers(0, 255, (height, width, 3), dtype=np.uint8))
    assert ok
    sha = hashlib.sha256(data.tobytes()).hexdigest()
    path = Path(folder) / (sha + '.jpg')
    path.write_bytes(data.tobytes())
    return sha, path


class Toy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sources = self.root / 'sources'
        self.sources.mkdir()
        self.rows = []
        for i, (h, w) in enumerate(((300, 420), (512, 256), (640, 640))):
            sha, _ = jpeg(self.sources, i, h, w)
            self.rows.append({'pair_id': 'pair-%d' % i, 'family_id': 'family-%d' % i, 'before_sha256': sha,
                              'final_sha256': 'final-%d' % i, 'source_record_sha256': 'source-%d' % i,
                              'original_action_target': None, 'r2': {'before_jpg': {'key': 'k/%s.jpg' % sha}}})
        self.manifest = self.root / 'manifest.jsonl.gz'
        with gzip.open(self.manifest, 'wt') as handle:
            for row in self.rows:
                handle.write(json.dumps(row) + '\n')
        self.meta = self.root / 'META.pkl'
        self.meta.write_bytes(pickle.dumps(META))

    def record(self, i=0):
        row = self.rows[i]
        return rl_capture.programless_record(row, self.sources / (row['before_sha256'] + '.jpg'), GridPrompt(), META)

    def test_record_fields(self):
        import cv2
        record = self.record(0)
        self.assertEqual(sorted(record), ['capture', 'image_grid_thw', 'input_ids', 'kind', 'mm_token_type_ids',
                                          'pair_id', 'programless', 'source_identity', 'view_png'])
        self.assertTrue(record['programless'])
        self.assertEqual(record['source_identity'], {k: self.rows[0][k] for k in rl_capture.IDENTITY})
        self.assertEqual((record['input_ids'].dtype, record['image_grid_thw'].dtype, record['mm_token_type_ids'].dtype),
                         (np.int32, np.int32, np.int8))
        view = cv2.imdecode(np.frombuffer(record['view_png'], np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(max(view.shape[:2]), 512)                     # the canonical 512 view
        self.assertEqual(view.shape[:2], (366, 512))                   # 300 x 420 scaled to a long edge of 512
        grid = record['image_grid_thw'][0]
        count = int(grid.prod()) // 4
        self.assertEqual(rt.image_count(record['input_ids'].tolist(), IMAGE), count)
        # the stored ids are the capture's format: what every SFT run's stored-id check rebuilds
        self.assertEqual(record['input_ids'].tolist(), GridPrompt().ids(META['role_prompt'], META['request'], count))
        self.assertEqual(record['mm_token_type_ids'].tolist(), (record['input_ids'] == IMAGE).astype(int).tolist())
        # another photo, another view and count
        self.assertNotEqual(self.record(1)['image_grid_thw'].tolist(), record['image_grid_thw'].tolist())

    def test_photo_sha256_is_checked(self):
        row = dict(self.rows[0], before_sha256=self.rows[1]['before_sha256'])
        with self.assertRaisesRegex(ValueError, 'sha256'):
            rl_capture.programless_record(row, self.sources / (self.rows[0]['before_sha256'] + '.jpg'), GridPrompt(), META)
        with self.assertRaisesRegex(ValueError, 'lacks before_sha256'):
            rl_capture.identity_of({'pair_id': 'x'})

    def test_compile_tool_writes_the_records_folder(self):
        out = self.root / 'records'
        plan = self.root / 'PLAN.json'
        plan.write_text(json.dumps({'pairs': 3, 'shuffle_seed': 7}))
        with patch.object(rt, 'Prompt', GridPrompt):
            report = rl_capture.compile_records(self.manifest, self.sources, self.meta, None, ts.OPEN_ITEMS, out,
                                                workers=1, plan=plan)
            self.assertEqual((report['records'], report['done'], report['present'], report['failures']), (3, 3, 3, []))
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ['000000.pkl', '000001.pkl', '000002.pkl', 'CAPTURE_REPORT.json', 'META.pkl',
                              'RECORD_INDEX.jsonl', 'VISIT_PLAN.json'])
            self.assertEqual((out / 'META.pkl').read_bytes(), self.meta.read_bytes())
            self.assertEqual(json.loads((out / 'VISIT_PLAN.json').read_text())['shuffle_seed'], 7)
            for i, row in enumerate(self.rows):                              # record i <- manifest row i
                record = pickle.loads((out / ('%06d.pkl' % i)).read_bytes())
                self.assertEqual(record['pair_id'], row['pair_id'])
                want = self.record(i)
                for key in ('input_ids', 'image_grid_thw', 'mm_token_type_ids'):
                    np.testing.assert_array_equal(record[key], want[key])
                self.assertEqual(record['view_png'], want['view_png'])
            index = [json.loads(line) for line in (out / 'RECORD_INDEX.jsonl').read_text().splitlines()]
            self.assertEqual([(r['file'], r['manifest_line'], r['identity']['pair_id']) for r in index],
                             [('%06d.pkl' % i, i + 1, 'pair-%d' % i) for i in range(3)])
            self.assertEqual(index[0]['record_sha256'], hashlib.sha256((out / '000000.pkl').read_bytes()).hexdigest())
            # the records pass the stored-id check every SFT run makes, and the trainer's own row check
            rt.verify_stored_ids(sorted(out.glob('[0-9]*.pkl')), GridPrompt(), META)
            store = rl_train.RecordStore(sorted(out.glob('[0-9]*.pkl')), rl_train.manifest_rows([self.manifest]))
            self.assertEqual(store[2]['pair_id'], 'pair-2')
            # a rerun keeps what is there
            before = (out / '000001.pkl').stat().st_mtime_ns
            again = rl_capture.compile_records(self.manifest, self.sources, self.meta, None, ts.OPEN_ITEMS, out, workers=1)
            self.assertEqual((again['todo'], again['present']), (0, 3))
            self.assertEqual((out / '000001.pkl').stat().st_mtime_ns, before)
            # a missing photo fails that row, is reported, and the tool does not claim success
            (self.sources / (self.rows[1]['before_sha256'] + '.jpg')).unlink()
            with self.assertRaisesRegex(RuntimeError, '1 of 3 records failed'):
                rl_capture.compile_records(self.manifest, self.sources, self.meta, None, ts.OPEN_ITEMS,
                                           self.root / 'partial', workers=1)
            partial = json.loads((self.root / 'partial' / 'CAPTURE_REPORT.json').read_text())
            self.assertEqual((partial['present'], partial['failures'][0]['pair_id']), (2, 'pair-1'))
            # other refusals: another editor's META in the folder, a plan for another number of pairs, a pair twice
            other = self.root / 'OTHER.pkl'
            other.write_bytes(pickle.dumps(dict(META, max_pixels=5)))
            with self.assertRaisesRegex(ValueError, 'another META'):
                rl_capture.compile_records(self.manifest, self.sources, other, None, ts.OPEN_ITEMS, out, workers=1)
            plan.write_text(json.dumps({'pairs': 4}))
            with self.assertRaisesRegex(ValueError, 'plans 4 pairs'):
                rl_capture.compile_records(self.manifest, self.sources, self.meta, None, ts.OPEN_ITEMS,
                                           self.root / 'x', workers=1, plan=plan)
            twice = self.root / 'twice.jsonl.gz'
            with gzip.open(twice, 'wt') as handle:
                for row in self.rows + self.rows[:1]:
                    handle.write(json.dumps(row) + '\n')
            with self.assertRaisesRegex(ValueError, 'twice'):
                rl_capture.compile_records(twice, self.sources, self.meta, None, ts.OPEN_ITEMS, self.root / 'y', workers=1)

    def test_trainer_reads_them_like_compiled_records(self):
        """rl_train.Photos builds the same initial turn and photo tensor from a program-less record as
        from a compiled record of the same pair (the same stored fields plus a teacher trace)."""
        with patch.object(rt, 'Prompt', GridPrompt):
            bare = [self.record(i) for i in range(3)]
            compiled = [dict(r, programless=False, row_stage=np.zeros(1, np.int8), e_row=np.zeros(0, np.int32))
                        for r in bare]
            requests = {'pair-%d' % i: 'request number %d, please' % i for i in range(3)}
            a = rl_train.Photos(bare, META, None, IMAGE, request_map=requests)
            b = rl_train.Photos(compiled, META, None, IMAGE, request_map=requests)
            for i in range(3):
                x, y = a.item(i), b.item(i)
                self.assertEqual(sorted(x), sorted(y))
                for key in x:
                    self.assertTrue(torch.equal(x[key], y[key]), key)
                self.assertEqual(a.tokens(i), b.tokens(i))
                decoded = ToyTokenizer().decode([t for t in x['input_ids'].tolist() if t != IMAGE])
                self.assertEqual(decoded, '<|im_start|>user\nrequest number %d, please<|im_end|>\n<|im_start|>assistant\n' % i)
                self.assertEqual(int((x['input_ids'] == IMAGE).sum()), int(bare[i]['image_grid_thw'][0].prod()) // 4)

    def test_everything_that_needs_the_human_edit_refuses_them(self):
        from training.fast.batch import collate
        schema = types.SimpleNamespace(heads=(), operations=(), memory_taps=3)
        record = self.record(0)
        with self.assertRaisesRegex(ValueError, "pair 'pair-0' has no recorded edit"):
            collate([record], schema, loss_denominator=1)
        # the scoring batches of replay, probes, injected edits and the warmup all come through rl.prepare / collate
        with self.assertRaisesRegex(ValueError, 'can start RL rollouts only'):
            rl.prepare([record], [0], [len(record['input_ids'])], schema, 'cpu', kl_atoms=True, labels=True)


IMAGES = SMOKE / 'images'


@unittest.skipUnless((PIN / 'tokenizer.json').exists() and (SMOKE / 'records/000000.pkl').exists()
                     and IMAGES.is_dir(), 'pinned Qwen3.5 processor or SFT smoke run absent')
class RealPair(unittest.TestCase):
    """The SFT loader smoke's real pair: its original JPEG against its compiled record."""

    def test_same_starting_state_as_the_compiled_record(self):
        import cv2
        compiled_file = SMOKE / 'records/000000.pkl'
        compiled = pickle.loads(compiled_file.read_bytes())
        meta = pickle.loads((SMOKE / 'records/META.pkl').read_bytes())
        row = dict(compiled['source_identity'])
        photo = IMAGES / (row['before_sha256'] + '.jpg')
        self.assertTrue(photo.exists())
        prompt = rt.Prompt(PIN)
        image_id = json.loads((PIN / 'config.json').read_text())['image_token_id']
        record = rl_capture.programless_record(row, photo, prompt, meta)
        self.assertTrue(record['programless'])
        self.assertNotIn('row_stage', record)                               # no teacher trace
        for key in ('input_ids', 'image_grid_thw', 'mm_token_type_ids'):
            self.assertEqual(record[key].dtype, compiled[key].dtype, key)
            np.testing.assert_array_equal(record[key], compiled[key], key)
        decode = lambda png: cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decode(record['view_png']), decode(compiled['view_png']))
        self.assertEqual({k: record['source_identity'][k] for k in rl_capture.IDENTITY},
                         {k: compiled['source_identity'][k] for k in rl_capture.IDENTITY})
        # what the trainer builds from each: the initial turn's token ids and the photo tensor
        requests = {row['pair_id']: 'Make the whole photo a bit darker for me'}
        with patch.object(rt, 'Prompt', lambda pin: prompt):
            a = rl_train.Photos([record], meta, PIN, image_id, request_map=requests).item(0)
            b = rl_train.Photos([compiled], meta, PIN, image_id, request_map=requests).item(0)
        self.assertEqual(sorted(a), ['image_grid_thw', 'input_ids', 'mm_token_type_ids', 'pixel_values'])
        for key in a:
            self.assertEqual(a[key].dtype, b[key].dtype, key)
            self.assertTrue(torch.equal(a[key], b[key]), key)
        decoded = prompt.tokenizer.decode([t for t in a['input_ids'].tolist() if t != image_id])
        self.assertEqual(decoded, '<|im_start|>user\n<|vision_start|><|vision_end|>Make the whole photo a bit darker '
                                  'for me<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        # the written file passes the stored-id check, and nothing that needs the edit takes it
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '000000.pkl'
            path.write_bytes(pickle.dumps(record))
            rt.verify_stored_ids([path], prompt, meta)
        from training.fast.batch import collate
        with self.assertRaisesRegex(ValueError, 'no recorded edit'):
            collate([record], types.SimpleNamespace(heads=(), operations=(), memory_taps=3), loss_denominator=1)


if __name__ == '__main__':
    unittest.main()
