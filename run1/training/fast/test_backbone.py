"""CPU check: right-padded batched Qwen3.5 forward equals per-original forwards.

Tiny random hybrid model (3 gated-delta + 1 full-attention layer, small vision
tower) using Transformers' own torch fallback kernels. No weights, photos or
processor are loaded.
"""
from __future__ import annotations

import unittest

import torch
from transformers import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

from training.fast.backbone import backbone_taps, pad_inputs

IMAGE, START, END = 290, 288, 289


def tiny_model():
    config = Qwen3_5Config(
        text_config=dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                         linear_num_value_heads=4, linear_conv_kernel_dim=4,
                         layer_types=['linear_attention'] * 3 + ['full_attention']),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=2, patch_size=4,
                           spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64,
                           num_position_embeddings=16),
        image_token_id=IMAGE, video_token_id=291, vision_start_token_id=START, vision_end_token_id=END)
    torch.manual_seed(0)
    return Qwen3_5Model(config).double().eval()


def item(prefix, h, w, suffix, seed):
    g = torch.Generator().manual_seed(seed)
    tokens = (h // 2) * (w // 2)
    ids = torch.tensor([*prefix, START, *([IMAGE] * tokens), END, *suffix])
    return {'input_ids': ids, 'pixel_values': torch.randn(h * w, 3 * 2 * 4 * 4, generator=g, dtype=torch.float64),
            'image_grid_thw': torch.tensor([[1, h, w]])}


class PaddedBatch(unittest.TestCase):
    def test_padded_batch_matches_single_forwards(self):
        model = tiny_model()
        items = [item([5, 6, 7], 4, 4, [8, 9, 10, 11, 12, 13, 14], 1),
                 item([5, 6], 4, 8, [8], 2),
                 item([5, 6, 7, 20, 21], 4, 4, [9, 30, 31], 3)]
        taps = (0, 2, 4)
        with torch.no_grad():
            batch, lengths = pad_inputs(items, image_token_id=IMAGE)
            batched = backbone_taps(model, batch, taps)
            singles = [backbone_taps(model, pad_inputs([x], image_token_id=IMAGE)[0], taps) for x in items]
        for i, tap in enumerate(taps):
            expected = torch.cat([single[i] for single in singles])
            self.assertEqual(expected.shape, batched[i].shape)
            self.assertLess(float((expected - batched[i]).abs().max()), 1e-10, tap)


    def test_host_positions_match_device_computation(self):
        from training.fast import backbone
        from training.fast.decoder import to_device
        model = tiny_model()
        items = [item([5, 6, 7], 4, 4, [8, 9, 10, 11, 12, 13, 14], 1),
                 item([5, 6], 4, 8, [8], 2),
                 item([5, 6, 7, 20, 21], 8, 4, [9, 30, 31], 3)]
        vision = {'spatial_merge_size': model.config.vision_config.spatial_merge_size,
                  'num_grid_per_side': int(model.config.vision_config.num_position_embeddings ** .5)}
        taps = (0, 2, 4)
        with torch.no_grad():
            plain, _ = pad_inputs(items, image_token_id=IMAGE)
            hosted, _ = pad_inputs(items, image_token_id=IMAGE, vision=vision)
            self.assertIn('position_ids', hosted)
            self.assertIn('image_index', hosted)
            self.assertFalse(hosted['image_cu_seqlens_host'].is_cuda)
            moved = to_device(hosted, 'cpu')
            self.assertIs(moved['image_grid_thw_host'], hosted['image_grid_thw_host'])
            expected = backbone_taps(model, plain, taps)
            got = backbone_taps(model, moved, taps)
            backbone.HOST_POSITIONS = False
            try:
                ignored = backbone_taps(model, moved, taps)
            finally:
                backbone.HOST_POSITIONS = True
        for e, g, i in zip(expected, got, ignored):
            self.assertTrue(torch.equal(e, g))
            self.assertTrue(torch.equal(e, i))

if __name__ == '__main__':
    unittest.main()
