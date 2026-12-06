"""Score any list of (original, edited, request) packets with a saved judge. Box only.

  python -B -m training.fast.judge.predict --judge /data/cjudge/runs/a0/JUDGE.pt --packets PACKETS.jsonl \
      --root /data/outside/ma5k --out PRED.jsonl --model-dir $B/model --pin-dir $B/pin --open-items $OI --fla-path /opt/fla

A packet line: {'id', 'original', 'image' (paths under --root), 'request', 'clauses'? (shown only with --items)}.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def load_judge(path, model_dir, open_items, *, device, fla_path=None, rank=64):
    import torch
    from .model import Heads
    from .train import load_backbone
    state = torch.load(path, map_location='cpu')
    adaptation = 'lora' if any('.lora_' in name for name in state['backbone']) else ('full' if state['backbone'] else 'frozen')
    model, qwen, _ = load_backbone(model_dir, open_items, device=device, adaptation=adaptation, rank=rank, fla_path=fla_path)
    named = dict(model.named_parameters())
    missing = [name for name in state['backbone'] if name not in named]
    if missing:
        raise RuntimeError('saved judge has weights this model lacks: %s' % missing[:3])
    with torch.no_grad():
        for name, value in state['backbone'].items():
            named[name].copy_(value.to(named[name].device, named[name].dtype))
    config = (model.get_base_model() if hasattr(model, 'get_base_model') else model).config
    heads = Heads(hidden=config.text_config.hidden_size).to(device)
    heads.load_state_dict(state['heads'])
    return qwen, heads.eval(), config, state['stats'], len(state['backbone'])


def main():
    from torch.utils.data import DataLoader
    from . import data
    from .train import predict
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', type=Path, required=True)
    ap.add_argument('--packets', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--pin-dir', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--fla-path', type=Path, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--image-edge', type=int, default=512)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--items', action='store_true')
    ap.add_argument('--mirror', action='store_true', help='H1: score with both photos flipped left to right')
    ap.add_argument('--blind', choices=('request', 'images', 'original'), default=None,
                    help='score a control judge as it was trained: without the request, the photos, or the original')
    a = ap.parse_args()
    qwen, heads, config, stats, loaded = load_judge(a.judge, a.model_dir, a.open_items, device=a.device, fla_path=a.fla_path)
    vision = {'spatial_merge_size': config.vision_config.spatial_merge_size,
              'num_grid_per_side': int(config.vision_config.num_position_embeddings ** .5)}
    packets = [json.loads(line) for line in open(a.packets) if line.strip()]
    for packet in packets:
        packet.setdefault('change', [None] * 9)
        packet.setdefault('groups', [])
        packet.setdefault('req_kind', 'outside')
    order = sorted(range(len(packets)), key=lambda i: len(packets[i]['request']))
    chunks = [(0, order[i:i + a.batch]) for i in range(0, len(order), a.batch)]
    loader = DataLoader(chunks, batch_size=None, num_workers=a.workers, pin_memory=True, prefetch_factor=4,
                        collate_fn=data.Collate(packets, a.root, a.pin_dir, config.image_token_id, vision, stats=stats,
                                                weights={}, blind=a.blind, training=False, with_items=a.items, rank_pairs=False,
                                                max_pixels=a.image_edge ** 2, mirror=a.mirror))
    started = time.monotonic()
    records, timing = predict(qwen, heads, loader, a.device, stats)
    with open(a.out, 'w') as handle:
        for record in records:
            handle.write(json.dumps(record) + '\n')
    print(json.dumps({'packets': len(records), 'loaded_backbone_tensors': loaded, 'seconds': round(time.monotonic() - started, 1),
                      'packets_per_second': round(timing['packets_per_second'], 2)}))


if __name__ == '__main__':
    main()
