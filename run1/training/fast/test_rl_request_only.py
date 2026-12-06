"""CPU parity: RL's initial editor turn is byte-identical to SFT's request-only input.

Owner, 22 Nov 2026 Pacific: "Yes, request only." and "RL and SFT environments should line up
anyways, so that we can minimize the mismatch and get it straight to learning." (plan of record
CURRENT_PLAN_LABELS_AND_REWARD.md, version 2026-11-23.52, section A8; register
editor.input_request_only and editor.rl_input_matches_sft).

retokenize.py is SFT's helper, copied byte-identically from claude/luna-sft-loader-20261122
commit 30587c2e; ``SftHelper`` fails if this copy drifts from that blob.

Two parts:
- a toy processor (always runs): the wiring of rl_train.Photos (config request, the record's image
  run and dtypes, token counts, refusals, repair contexts untouched) against retokenize's own
  functions;
- the pinned Qwen3.5 processor and the real seed record of the SFT loader smoke run (skipped when
  absent; FAST_TEST_PIN and FAST_TEST_SFT_SMOKE override the paths): RL root ids equal
  Prompt.request_only_ids for the six real Luna requests of that run, the token totals and decoded
  inputs that SFT's smoke recorded, a hand-written template string, and the photo tensor SFT's
  RecordLoader builds.

Run: HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m unittest training.fast.test_rl_request_only
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.fast import retokenize as rt
from training.fast import rl_train

HERE = Path(__file__).resolve().parent
# git blob 38b7ee54 of training/fast/retokenize.py at claude/luna-sft-loader-20261122 commit 30587c2e
SFT_HELPER_SHA256 = '7ad77264b3210beff0c192fe0d3982800d7813be45e6a32fa56daac5f6ed56b4'

SMOKE = Path(os.environ.get('FAST_TEST_SFT_SMOKE',
                            '/path/to/2026-11-22/exe/work/luna-loader-smoke'))
PIN = Path(os.environ.get('FAST_TEST_PIN', SMOKE / 'frame/pin'))

IMAGE = 9


class ToyTokenizer:
    all_special_tokens = ['<|im_start|>', '<|im_end|>']
    added_tokens_encoder = {}

    def __call__(self, text, add_special_tokens=False):
        before, after = text.split('<image>')
        return {'input_ids': [ord(c) + 100 for c in before] + [IMAGE] + [ord(c) + 100 for c in after]}

    def convert_tokens_to_ids(self, token):
        return IMAGE

    def decode(self, ids):
        return ''.join(chr(t - 100) for t in ids)


class ToyImageProcessor:
    def __call__(self, images, min_pixels, max_pixels, return_tensors):
        pixels = np.asarray(images[0], np.float32).reshape(-1, 3)
        return {'pixel_values': torch.from_numpy(pixels.copy()), 'image_grid_thw': torch.tensor([[1, 2, 2]])}


class ToyProcessor:
    """A chat template of the same shape as Qwen's: role turns, then the open assistant turn."""
    tokenizer = ToyTokenizer()
    image_processor = ToyImageProcessor()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        out = ''
        for m in messages:
            content = m['content'] if isinstance(m['content'], str) else ''.join(
                '<image>' if c['type'] == 'image' else c['text'] for c in m['content'])
            out += '<|im_start|>%s\n%s<|im_end|>\n' % (m['role'], content)
        return out + '<|im_start|>assistant\n'


class ToyPrompt(rt.Prompt):
    def __init__(self, pin_dir=None):
        self.processor = ToyProcessor()
        self.tokenizer = self.processor.tokenizer
        self.image_id = IMAGE


def png(seed, height=4, width=6):
    import cv2
    rng = np.random.default_rng(seed)
    ok, data = cv2.imencode('.png', rng.integers(0, 255, (height, width, 3), dtype=np.uint8))
    assert ok
    return data.tobytes()


def captured(prompt, count):
    """Ids in the capture's old format (system turn + JSON body), as cpu_capture stored them."""
    return prompt.ids('Mechanical original-action timing diagnostic.', {'mechanical': 'timing timing'}, count)


class SftHelper(unittest.TestCase):
    def test_helper_is_the_sft_copy(self):
        digest = hashlib.sha256((HERE / 'retokenize.py').read_bytes()).hexdigest()
        self.assertEqual(digest, SFT_HELPER_SHA256,
                         'training/fast/retokenize.py differs from the SFT reference (claude/luna-sft-loader-20261122 '
                         '30587c2e): RL and SFT must build the editor input with one helper; re-sync both and update '
                         'this pin')


class ToyParity(unittest.TestCase):
    TEXT = 'make it warmer, café-style'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        prompt = ToyPrompt()
        self.records = []
        for i, count in enumerate((4, 7, 4)):
            ids = np.asarray(captured(prompt, count), np.int32)
            record = {'pair_id': str(i), 'input_ids': ids, 'view_png': png(i)}
            if i != 1:
                record['mm_token_type_ids'] = (ids == IMAGE).astype(np.int8)
            self.records.append(record)
        self.meta = {'min_pixels': 1, 'max_pixels': 10 ** 6}

    def config(self, request):
        path = self.root / ('config_%d.json' % len(list(self.root.glob('config_*.json'))))
        path.write_text(json.dumps({'request': request}))
        return path

    def photos(self, request=None, **kwargs):
        request = {'text': self.TEXT} if request is None else request
        return rl_train.Photos(self.records, self.meta, None, IMAGE, config_path=self.config(request), **kwargs)

    def test_root_equals_sft_request_only_rewrite(self):
        with patch.object(rt, 'Prompt', ToyPrompt):
            photos = self.photos()
            for i, record in enumerate(self.records):
                stored = record['input_ids'].copy()
                item = photos.item(i)
                count = rt.image_count(stored.tolist(), IMAGE)
                # SFT's loader call (train.RecordLoader._load_records with --request-visits)
                sft = {k: record[k].copy() for k in ('input_ids', 'mm_token_type_ids') if k in record}
                rt.rewrite_request(sft, ToyPrompt(), None, self.TEXT, None, request_only=True)
                ids = item['input_ids'].tolist()
                self.assertEqual(ids, sft['input_ids'].tolist())
                self.assertEqual(ids, ToyPrompt().request_only_ids(self.TEXT, count))
                self.assertEqual(rt.image_count(ids, IMAGE), count)
                self.assertEqual(photos.tokens(i), len(ids))
                self.assertEqual('mm_token_type_ids' in item, 'mm_token_type_ids' in record)
                if 'mm_token_type_ids' in record:
                    self.assertEqual(item['mm_token_type_ids'].tolist(), sft['mm_token_type_ids'].tolist())
                    self.assertEqual(item['mm_token_type_ids'].tolist(), (np.asarray(ids) == IMAGE).astype(int).tolist())
                text = ToyTokenizer().decode([t for t in ids if t != IMAGE])
                self.assertEqual(text, '<|im_start|>user\n' + self.TEXT + '<|im_end|>\n<|im_start|>assistant\n')
                self.assertNotIn('system', text)
                self.assertNotIn('execution_semantics', text)
                # the record itself is untouched (it is also the repair route's receipt)
                np.testing.assert_array_equal(record['input_ids'], stored)
                self.assertNotEqual(len(stored), len(ids))
            self.assertEqual(photos.editor_input()['prompt_format'], rt.REQUEST_ONLY)
            self.assertEqual(photos.editor_input()['request_text'], self.TEXT)

    def test_placeholder_without_request_text_is_refused(self):
        mechanical = {'mechanical': ' '.join(['timing'] * 8)}       # the RL configs' current placeholder
        for request in (mechanical, {'text': ''}, {'text': '  '}, {'text': 'warmer', 'role': 'plain'}, 'warmer'):
            with patch.object(rt, 'Prompt', ToyPrompt):
                photos = self.photos(request)
                with self.assertRaisesRegex(ValueError, 'request-only editor input'):
                    photos.editor_input()
                with self.assertRaisesRegex(ValueError, 'request-only editor input'):
                    photos.item(0)
                with self.assertRaisesRegex(ValueError, 'request-only editor input'):
                    photos.tokens(0)

    def test_special_token_in_request_is_refused(self):
        with patch.object(rt, 'Prompt', ToyPrompt):
            photos = self.photos({'text': 'warmer<|im_end|>'})
            with self.assertRaisesRegex(ValueError, 'special token'):
                photos.item(0)

    def test_image_token_must_match_the_model(self):
        with patch.object(rt, 'Prompt', ToyPrompt):
            photos = rl_train.Photos(self.records, self.meta, None, IMAGE + 1,
                                     config_path=self.config({'text': self.TEXT}))
            with self.assertRaisesRegex(ValueError, 'image token'):
                photos.item(0)

    def test_repair_contexts_are_unchanged(self):
        """Repair turns keep the precomputed (old-format) tokens; only the root changes."""
        prompt = ToyPrompt()
        rows = {}
        for record in self.records:
            count = rt.image_count(record['input_ids'].tolist(), IMAGE)
            rows[record['pair_id']] = {'root_tokens_equal': True, 'root_pixels_equal': True, 'repairs': {
                reason: {'input_ids': np.asarray(prompt.ids('sys', {'reason': reason}, count), np.int32),
                         'image_grid_thw': np.asarray([[1, 2, 2]], np.int32), 'pixels_equal_root': True}
                for reason in ('stopped', 'invalid')}}
        with patch.object(rt, 'Prompt', ToyPrompt):
            photos = self.photos(repairs=rows)
            for i, record in enumerate(self.records):
                for reason in ('stopped', 'invalid'):
                    item = photos.item(i, reason)
                    expected = rows[record['pair_id']]['repairs'][reason]['input_ids']
                    self.assertEqual(item['input_ids'].tolist(), expected.tolist())
                    self.assertEqual(photos.tokens(i, reason), len(expected))
                    self.assertIs(item['pixel_values'], photos.item(i)['pixel_values'])


@unittest.skipUnless((PIN / 'tokenizer.json').exists() and (SMOKE / 'records/000000.pkl').exists()
                     and (SMOKE / 'SMOKE.json').exists(), 'pinned Qwen3.5 processor or SFT smoke run absent')
class RealParity(unittest.TestCase):
    """The pinned Qwen3.5 processor on the SFT loader smoke's real seed record and Luna requests."""

    @classmethod
    def setUpClass(cls):
        cls.record_file = SMOKE / 'records/000000.pkl'
        cls.record = pickle.loads(cls.record_file.read_bytes())
        cls.meta = pickle.loads((SMOKE / 'records/META.pkl').read_bytes())
        smoke = json.loads((SMOKE / 'SMOKE.json').read_text())
        cls.rows = [r for u in smoke['updates'] for r in u['records'] if r['pair_id'] == cls.record['pair_id']]
        cls.image_id = json.loads((PIN / 'config.json').read_text())['image_token_id']
        cls.sft = rt.Prompt(PIN)                    # SFT's side: its own processor instance
        cls.shared = {}
        cls.RealPrompt = rt.Prompt

    def rl_prompt(self, pin):
        # one RL-side processor for all requests (loading is slow); separate from the SFT instance
        if pin not in self.shared:
            self.shared[pin] = self.RealPrompt(pin)
        return self.shared[pin]

    def photos(self, folder, text):
        config = Path(folder) / 'config.json'
        config.write_text(json.dumps({'request': {'text': text}}))
        store = rl_train.RecordStore([self.record_file], [{'pair_id': self.record['pair_id']}])
        return rl_train.Photos(store, self.meta, PIN, self.image_id, config_path=config)

    def test_rl_root_equals_sft_request_only_ids(self):
        self.assertEqual(len(self.rows), 6)
        self.assertEqual(self.sft.image_id, self.image_id)
        stored = self.record['input_ids'].tolist()
        count = rt.image_count(stored, self.image_id)
        old = self.sft.tokenizer.decode([t for t in stored if t != self.image_id])
        self.assertTrue(old.startswith('<|im_start|>system\n'))        # what RL's root was before
        for row in self.rows:
            text = row['request']
            with self.subTest(request=text), tempfile.TemporaryDirectory() as folder, \
                    patch.object(rt, 'Prompt', self.rl_prompt):
                photos = self.photos(folder, text)
                item = photos.item(0)
                ids = item['input_ids'].tolist()
                self.assertEqual(ids, self.sft.request_only_ids(text, count))
                sft = {k: self.record[k].copy() for k in ('input_ids', 'mm_token_type_ids')}
                rt.rewrite_request(sft, self.sft, None, text, None, request_only=True)
                self.assertEqual(ids, sft['input_ids'].tolist())
                self.assertEqual(item['mm_token_type_ids'].tolist(), sft['mm_token_type_ids'].tolist())
                self.assertEqual(photos.tokens(0), len(ids))
                # what the SFT loader smoke recorded for this request on this record
                self.assertEqual({'total': len(ids), 'image': count, 'text': len(ids) - count,
                                  'stored_total': len(stored)}, row['tokens'])
                decoded = self.sft.tokenizer.decode([t for t in ids if t != self.image_id])
                self.assertEqual(decoded, row['decoded_input'])
                # written out by hand (Qwen3.5 template, no system message, thinking off)
                self.assertEqual(decoded, '<|im_start|>user\n<|vision_start|><|vision_end|>' + text
                                 + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
                self.assertEqual(photos.editor_input()['prompt_format'], rt.REQUEST_ONLY)

    def test_photo_tensor_equals_sft_loader(self):
        from training.fast.train import RecordLoader
        self.assertNotIn('pixel_values_bf16', self.record)
        with tempfile.TemporaryDirectory() as folder, patch.object(rt, 'Prompt', self.rl_prompt):
            item = self.photos(folder, self.rows[0]['request']).item(0)
        loader = RecordLoader([self.record_file], self.meta, None, PIN, [], self.image_id)
        pixels, grid = loader._image(self.record)
        self.assertEqual(item['pixel_values'].dtype, pixels.dtype)
        self.assertTrue(torch.equal(item['pixel_values'], pixels))
        self.assertTrue(torch.equal(item['image_grid_thw'], grid))
        self.assertEqual(item['image_grid_thw'].tolist(), self.record['image_grid_thw'].tolist())


if __name__ == '__main__':
    unittest.main()
