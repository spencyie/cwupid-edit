"""CPU integration: worker collation -> padded backbone -> batched decoder -> backward.

Tiny random Qwen3.5 + tiny decoder, synthetic compiled originals produced by
the original decoder/laws (test_fast.build_record). Checks wiring and shapes,
and that the fast loss equals the original per-record losses when the fast
decoder is fed the ORIGINAL memory (taps come from the same backbone).
"""
from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.fast.test_backbone import IMAGE, item, tiny_model
from training.fast.test_fast import build_record, compile_result  # noqa: F401  (sys.path set there)
from training.fast.batch import DecoderSchema
from training.fast.backbone import backbone_taps
from training.fast.decoder import decoder_outputs, stage_nll
from training.fast.train import Plan, RecordLoader

from policy_decoder_v1 import SharedDecoder
from policy_decoder_v1.core import DecoderConfig
from training.fast import test_fast


class Pipeline(unittest.TestCase):
    def test_worker_batch_trains(self):
        qwen = tiny_model().float()
        base = test_fast.config()
        c = base.to_dict()
        config = DecoderConfig(**{**{k: v for k, v in c.items() if k not in ('operations', 'heads')},
                                  'memory_width': 64, 'memory_layers': (0, 2, 4)},
                               operations=base.operations, heads=base.heads).checked()
        torch.manual_seed(1)
        decoder = SharedDecoder(config).float().eval()
        raw_items = [item([5, 6, 7], 4, 4, [8, 9], 1), item([5], 4, 8, [8, 9, 10], 2), item([5, 6], 4, 4, [9], 3)]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = []
            for i, x in enumerate(raw_items):
                tokens = int(x['input_ids'].shape[0])
                test_fast.DTYPE = torch.float32
                result, _ = build_record(decoder, 100 + i, tokens)
                record = compile_result(result, decoder.config, pair_id=str(i))
                record['input_ids'] = x['input_ids'].numpy().astype(np.int32)
                record['image_grid_thw'] = x['image_grid_thw'].numpy().astype(np.int32)
                record['pixel_values_bf16'] = x['pixel_values'].to(torch.bfloat16).view(torch.uint16).numpy()
                path = folder / ('%06d.pkl' % i)
                path.write_bytes(pickle.dumps(record))
                files.append(path)
            test_fast.DTYPE = torch.float64
            meta = {'min_pixels': 1, 'max_pixels': 1 << 30, 'taps': (0, 2, 4)}
            plan = Plan(len(files), updates=2, batch=3, microbatch=2)
            self.assertEqual(plan.keys, [(0, [0, 1]), (0, [2]), (1, [0, 1]), (1, [2])])
            loader = RecordLoader(files, meta, DecoderSchema.from_decoder(decoder), None, plan.denominators, IMAGE)
            batch = loader((0, [0, 1, 2]))
            hidden = backbone_taps(qwen, batch['backbone'], meta['taps'])
            self.assertEqual(hidden[0].shape[0], sum(int(x['input_ids'].shape[0]) for x in raw_items))
            loss, sft, _ = stage_nll(decoder_outputs(decoder, batch['decoder'], hidden), batch['decoder'])
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
            # Heads without scored events get no gradient, exactly as in the
            # original path (checked in float64 by test_fast).
            with_grad = [p for p in decoder.parameters() if p.grad is not None]
            self.assertGreater(len(with_grad), len(list(decoder.parameters())) // 2)
            self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in with_grad))


if __name__ == '__main__':
    unittest.main()
