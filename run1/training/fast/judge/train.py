"""Train the compliance judge (DESIGN.md section 6) and write its predictions on the held-out examples.

A separate copy of Qwen3.5-4B, never the editor's weights. Vision tower and projector frozen in every arm.

  --adaptation lora    LoRA rank 64 on the language blocks' linear layers + the heads (main arm)
               frozen  heads only
               full    every parameter of the language blocks and final norm (backbone LR 1e-5) + the heads
  --no-rank            drop the pairwise ranking loss
  --no-aux             drop the "what changed" and similarity outputs
  --blind request|images|original   the control models of DESIGN section 5

  python -B -m training.fast.judge.train --examples /data/cjudge --model-dir $B/model --pin-dir $B/pin \
      --open-items $OI --fla-path /opt/fla --out /data/cjudge/runs/a0 --pairs 20000 --passes 1
"""
from __future__ import annotations

import argparse
import json
import shutil
import math
import sys
import time
from pathlib import Path


def load_backbone(model_dir, open_items, *, device, adaptation, rank, fla_path=None, seed=1947):
    """(model, qwen, trainable backbone parameters). qwen is the inner Qwen3_5Model that backbone_taps runs."""
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map=device, local_files_only=True,
        attn_implementation='sdpa').eval().requires_grad_(False)
    trainable = []
    if adaptation == 'lora':
        from peft import LoraConfig, TaskType, get_peft_model
        sys.path.insert(0, str(open_items))
        from policy_backend_v1.router import _LANGUAGE          # the editor's own list of language linear layers
        targets = sorted(name for name, module in model.named_modules()
                         if isinstance(module, torch.nn.Linear) and _LANGUAGE.fullmatch(name))
        if len(targets) != 248:
            raise RuntimeError('expected the 248 language linear layers, found %d' % len(targets))
        torch.manual_seed(seed)
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=targets,
                                                 task_type=TaskType.CAUSAL_LM), adapter_name='judge')
        model.to(dtype=torch.bfloat16).eval()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_('.lora_' in name)
        trainable = [p for p in model.parameters() if p.requires_grad]
        qwen = model.get_base_model().model
    else:
        if adaptation == 'full':
            from ..train import full_trainable
            full_trainable(model)
            trainable = [p for p in model.parameters() if p.requires_grad]
        qwen = model.model
    if fla_path:
        sys.path.append(str(fla_path))                           # only now: nothing above may see FLA
        from ..backbone import bind_fla
        bind_fla(qwen)
    return model, qwen, trainable


def checkpoint_layers(qwen):
    """Recompute each language decoder block in the backward pass instead of keeping its activations
    (torch.utils.checkpoint, non-reentrant), so a fully trained judge fits one 96 GB card at the stage 1 microbatch.
    Works in eval mode, which the judge always runs in (the model's own checkpointing only acts in train mode).
    Without gradients (scoring) the blocks run as before. Returns the number of blocks wrapped."""
    import functools
    import torch
    from torch.utils.checkpoint import checkpoint
    layers = qwen.language_model.layers
    for layer in layers:
        @functools.wraps(layer.forward)
        def wrapped(*args, _forward=layer.forward, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_forward, *args, use_reentrant=False, **kwargs)
            return _forward(*args, **kwargs)
        layer.forward = wrapped
    return len(layers)


def to_device(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):                                  # '_host' entries stay on the host (backbone.py)
        return {k: v if k.endswith('_host') else to_device(v, device) for k, v in value.items()}
    return value


def forward(qwen, heads, item, device, *, grad, use_aux=True):
    """One microbatch through the backbone and the heads."""
    import torch
    from ..backbone import backbone_taps
    backbone = to_device(item['backbone'], device)
    backbone['pixel_values'] = backbone['pixel_values'].to(torch.bfloat16)
    targets = to_device(item['targets'], device)
    with torch.set_grad_enabled(grad):
        hidden = backbone_taps(qwen, backbone, [-1])[0]
        out = heads(hidden.index_select(0, targets['last']),
                    hidden.index_select(0, targets['change_at']) if use_aux else None,
                    hidden.index_select(0, targets['item_at']) if targets['item_at'].numel() else None)
    return out, targets


def predict(qwen, heads, loader, device, stats, log=print):
    """Predictions for every example of a loader: [{'id', 'z', 'grade', 'p_above', 'items', 'change', 'similar'}]."""
    import torch
    records, started, packets = [], time.perf_counter(), 0
    heads.eval()
    for item in loader:
        out, targets = forward(qwen, heads, item, device, grad=False)
        p_above = torch.sigmoid(out['logits']).float().cpu().tolist()
        z, grade, similar = out['z'].float().cpu().tolist(), out['grade'].float().cpu().tolist(), out['similar'].float().cpu().tolist()
        change = out['change'].float().cpu().tolist() if 'change' in out else None
        items = [[] for _ in item['ids']]
        if 'item' in out:
            probabilities = torch.softmax(out['item'].float(), dim=1).cpu().tolist()
            for owner, probability in zip(targets['item_owner'].cpu().tolist(), probabilities):
                items[owner].append([round(p, 4) for p in probability])
        for row, example_id in enumerate(item['ids']):
            records.append({'id': example_id, 'z': round(z[row], 4), 'grade': round(grade[row], 4),
                            'p_above': [round(p, 4) for p in p_above[row]], 'items': items[row],
                            'similar': round(math.expm1(similar[row]), 3),
                            'change': None if change is None else
                            [round(v * s + m, 3) for v, s, m in zip(change[row], stats['std'], stats['mean'])]})
        packets += len(item['ids'])
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    log(json.dumps({'predicted': packets, 'seconds': round(seconds, 1), 'packets_per_second': round(packets / max(seconds, 1e-9), 2)}))
    return records, {'packets': packets, 'seconds': seconds, 'packets_per_second': packets / max(seconds, 1e-9)}


def main():
    import torch
    from torch.utils.data import DataLoader
    from ..optim import MasterAdamW
    from . import data
    from .model import DEFAULT_WEIGHTS, Heads, losses
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', type=Path, required=True, help='folder with EXAMPLES_train.jsonl, EXAMPLES_heldout.jsonl and images/')
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--pin-dir', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--fla-path', type=Path, default=None)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--adaptation', choices=('lora', 'frozen', 'full'), default='lora')
    ap.add_argument('--rank', type=int, default=64)
    ap.add_argument('--backbone-lr', type=float, default=None, help='default 1e-4 (lora), 1e-5 (full)')
    ap.add_argument('--head-lr', type=float, default=5e-4)
    ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--pairs', type=int, default=None, help='train on the first N pairs in hashed order')
    ap.add_argument('--pairs-file', type=Path, default=None, help='train only on the pair ids listed in this file')
    ap.add_argument('--passes', type=int, default=1)
    ap.add_argument('--max-updates', type=int, default=None)
    ap.add_argument('--micro-examples', type=int, default=32)
    ap.add_argument('--accumulate', type=int, default=2)
    ap.add_argument('--item-rate', type=float, default=0.5)
    ap.add_argument('--blind', choices=('request', 'images', 'original'), default=None)
    ap.add_argument('--no-rank', action='store_true')
    ap.add_argument('--no-aux', action='store_true')
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--image-edge', type=int, default=512, help='images are reduced to at most this many pixels squared')
    ap.add_argument('--heldout-pairs', type=int, default=None, help='predict only the first N held-out pairs in hashed order')
    ap.add_argument('--modes', default='items,noitems')
    ap.add_argument('--e4-all', action='store_true', help='with --heldout-pairs: still predict every packet of the frozen-judge test')
    ap.add_argument('--seed', default='cjudge-m2')
    ap.add_argument('--debug-grads', action='store_true')
    ap.add_argument('--no-fused', action='store_true')
    ap.add_argument('--clip', type=float, default=0.0, help='global gradient-norm clip (0 = off)')
    ap.add_argument('--decay-to', type=float, default=1.0, help='H1b: the learning rate falls linearly from --start-update to '
                    'this fraction of itself at the last update (1.0 = constant, as every earlier judge)')
    ap.add_argument('--save', action='store_true', help='keep the trained LoRA and heads (on the box only)')
    ap.add_argument('--init', type=Path, default=None, help='start from a saved judge (JUDGE.pt: its LoRA and heads) instead of fresh')
    ap.add_argument('--train-file', default='EXAMPLES_train.jsonl', help='training examples file inside --examples')
    ap.add_argument('--crossfit', type=Path, default=None, help='fold assignments (crossfit.py --assignments): refuse to train on a pair the judge scores')
    ap.add_argument('--judge', type=int, default=None, help='with --crossfit: which cross-fitted judge this is (DESIGN_V3 3.2)')
    ap.add_argument('--keep-every', type=int, default=0, help='with --save-every: also keep a copy JUDGE_u<N>.pt at every N '
                    'updates (H1: checkpoint averaging and the mid-run checks; a multiple of --save-every)')
    ap.add_argument('--save-every', type=int, default=0, help='with --save: also write JUDGE.pt every N updates, so a lost box loses at most N')
    ap.add_argument('--start-update', type=int, default=0, help='with --init of an interrupted run: skip the updates it already made '
                    '(the optimizer state is not kept: warm-up starts again)')
    ap.add_argument('--gradient-checkpointing', action='store_true',
                    help='recompute the language blocks in the backward pass (for --adaptation full at the stage 1 microbatch)')
    ap.add_argument('--predict-heldout', type=int, default=1)
    ap.add_argument('--predict-batch', type=int, default=64)
    ap.add_argument('--heldout-limit', type=int, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = a.device
    cuda = device.startswith('cuda')
    started = time.monotonic()

    train = data.read_examples(a.examples / a.train_file, training=True)
    pairs = sorted({e['pair_id'] for e in train}, key=lambda p: data.h(a.seed, 'pair', p))
    if a.pairs_file:                                           # e.g. only pairs whose component holds no RL-pool row
        allowed = {line.strip() for line in open(a.pairs_file) if line.strip()}
        pairs = [p for p in pairs if p in allowed]
        train = [e for e in train if e['pair_id'] in allowed]
    if a.pairs:
        keep = set(pairs[:a.pairs])
        train = [e for e in train if e['pair_id'] in keep]
    folds_trained_on = None
    if a.crossfit is not None:
        if a.judge is None:
            raise SystemExit('--crossfit needs --judge')
        from . import crossfit
        folds_trained_on = crossfit.check_training_pairs(sorted({e['pair_id'] for e in train}),
                                                         crossfit.load_assignments(a.crossfit), a.judge)
    stats, weights = data.change_statistics(train), data.grade_weights(train)
    bundle_list = data.bundles(train, a.micro_examples)
    keys = data.plan(len(bundle_list), [len(b) for b in bundle_list], passes=a.passes, micro_examples=a.micro_examples,
                     accumulate=a.accumulate, seed=a.seed, max_updates=a.max_updates)
    keys = [(update, [index for b in members for index in bundle_list[b]]) for update, members in keys]
    total_updates = (keys[-1][0] + 1) if keys else 0
    keys = [key for key in keys if key[0] >= a.start_update]

    model, qwen, backbone = load_backbone(a.model_dir, a.open_items, device=device, adaptation=a.adaptation,
                                          rank=a.rank, fla_path=a.fla_path)
    checkpointed = checkpoint_layers(qwen) if a.gradient_checkpointing else 0
    config =(model.get_base_model() if hasattr(model, 'get_base_model') else model).config
    vision = {'spatial_merge_size': config.vision_config.spatial_merge_size,
              'num_grid_per_side': int(config.vision_config.num_position_embeddings ** .5)}
    torch.manual_seed(1911)
    heads = Heads(hidden=config.text_config.hidden_size).to(device)
    initialised = None
    if a.init:
        # Continue from a saved judge: every trainable backbone tensor and the heads. The optimizer state is
        # not carried (none is saved), so warm-up and learning rates are those of a fresh run.
        state = torch.load(a.init, map_location='cpu')
        named = dict(model.named_parameters())
        wanted = {n for n, p in named.items() if p.requires_grad}
        if set(state['backbone']) != wanted:
            raise RuntimeError('--init does not match this adaptation: %d saved tensors, %d trainable'
                               % (len(state['backbone']), len(wanted)))
        with torch.no_grad():
            for name, value in state['backbone'].items():
                named[name].copy_(value.to(named[name].device, named[name].dtype))
        heads.load_state_dict(state['heads'])
        initialised = {'from': str(a.init), 'backbone_tensors': len(state['backbone'])}
    loss_weights = dict(DEFAULT_WEIGHTS)
    if a.no_rank:
        loss_weights['rank'] = 0.0
    if a.no_aux:
        loss_weights['change'] = loss_weights['similar'] = 0.0
    backbone_lr = a.backbone_lr or (1e-5 if a.adaptation == 'full' else 1e-4)
    # Two optimizers. MasterAdamW copies its FP32 masters back with one batched call; with FP32 heads and bf16
    # LoRA weights in the same call the bf16 weights came back non-finite (measured on the box, 11 Nov), so the
    # FP32 heads get a plain AdamW and MasterAdamW holds the bf16 backbone weights only.
    head_optimizer = torch.optim.AdamW(heads.parameters(), lr=a.head_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    optimizer = MasterAdamW(parameters=backbone, lr=backbone_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                            fused=cuda and not a.no_fused) if backbone else None
    schedules = [(head_optimizer, a.head_lr)] + ([(optimizer.optimizer, backbone_lr)] if optimizer else [])

    def make_loader(examples, key_list, **options):
        return DataLoader(key_list, batch_size=None, num_workers=a.workers, pin_memory=cuda,
                          prefetch_factor=4 if a.workers else None,
                          collate_fn=data.Collate(examples, a.examples, a.pin_dir, config.image_token_id, vision,
                                                  stats=stats, weights=weights, blind=a.blind,
                                                  max_pixels=a.image_edge ** 2, **options))

    report = {'schema': 'cjudge-train/1', 'arm': a.out.name, 'adaptation': a.adaptation, 'rank': a.rank, 'blind': a.blind,
              'loss_weights': loss_weights, 'backbone_lr': backbone_lr, 'head_lr': a.head_lr, 'pairs': len({e['pair_id'] for e in train}),
              'examples': len(train), 'bundles': len(bundle_list), 'microbatches': len(keys), 'planned_updates': total_updates,
              'micro_examples': a.micro_examples, 'accumulate': a.accumulate, 'item_rate': a.item_rate, 'passes': a.passes,
              'image_edge': a.image_edge, 'init': initialised, 'train_file': a.train_file, 'checkpointed_blocks': checkpointed,
              'judge': a.judge, 'folds_trained_on': folds_trained_on, 'start_update': a.start_update,
              'ladder_examples': sum(bool(e.get('ladder_id')) for e in train),
              'natural_wording_examples': sum(bool(e.get('no_items')) for e in train),
              'trainable_backbone_parameters': sum(p.numel() for p in backbone),
              'head_parameters': sum(p.numel() for p in heads.parameters()), 'grade_weights': weights,
              'gpu': torch.cuda.get_device_name(device) if cuda else 'cpu', 'updates': []}
    (a.out / 'CHANGE_STATS.json').write_text(json.dumps(stats))
    print(json.dumps({k: v for k, v in report.items() if k != 'updates'}), flush=True)

    loader = make_loader(train, keys, item_rate=a.item_rate, rank_pairs=not a.no_rank)
    heads.train()
    current, parts, counts, seen, tokens, update_started = None, {}, {}, 0, 0, time.perf_counter()

    def save_judge():
        state = {'heads': heads.state_dict(), 'stats': stats,
                 'backbone': {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}}
        torch.save(state, a.out / 'JUDGE.pt.tmp')
        (a.out / 'JUDGE.pt.tmp').replace(a.out / 'JUDGE.pt')

    def finish(update):
        nonlocal parts, counts, seen, tokens, update_started
        scale = min(1.0, (update - a.start_update + 1) / max(a.warmup, 1))
        if a.decay_to < 1.0:
            done = (update - a.start_update) / max(total_updates - a.start_update - 1, 1)
            scale *= 1.0 - (1.0 - a.decay_to) * min(max(done, 0.0), 1.0)
        for inner, lr in schedules:
            for group in inner.param_groups:
                group['lr'] = lr * scale
        grad_norm = None
        if a.clip:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(list(heads.parameters()) + backbone, a.clip))
        head_optimizer.step()
        head_optimizer.zero_grad(set_to_none=True)
        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad()
        if a.debug_grads:
            bad_heads = [n for n, p in heads.named_parameters() if not bool(torch.isfinite(p).all())]
            print(json.dumps({'debug_after_step': update, 'nonfinite_heads': bad_heads,
                              'nonfinite_backbone_tensors': sum(not bool(torch.isfinite(p).all()) for p in backbone)}), flush=True)
        entry = {'update': update, 'examples': seen, 'tokens': tokens, 'seconds': round(time.perf_counter() - update_started, 3)}
        entry.update({name: round(value / a.accumulate, 4) for name, value in parts.items()})
        entry['pairs_ranked'] = counts.get('rank', 0)
        if grad_norm is not None:
            entry['grad_norm'] = round(grad_norm, 4)
        entry['lr_scale'] = round(scale, 5)
        if cuda:
            entry['peak_gib'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 1)
        if not all(math.isfinite(v) for v in parts.values()):
            raise RuntimeError('nonfinite loss at update %d: %s' % (update, parts))
        report['updates'].append(entry)
        if update % 20 == 0 or update + 1 == total_updates:
            done = sum(u['examples'] for u in report['updates'])
            entry_log = dict(entry, elapsed=round(time.monotonic() - started, 1), examples_done=done)
            print(json.dumps(entry_log), flush=True)
            (a.out / 'TRAIN.json').write_text(json.dumps(report))
        if a.save and a.save_every and (update + 1) % a.save_every == 0 and update + 1 < total_updates:
            save_judge()
            (a.out / 'CHECKPOINT.json').write_text(json.dumps({'updates_done': update + 1, 'planned_updates': total_updates}))
            if a.keep_every and (update + 1) % a.keep_every == 0:
                kept = a.out / ('JUDGE_u%06d.pt' % (update + 1))
                shutil.copyfile(a.out / 'JUDGE.pt', str(kept) + '.tmp')
                Path(str(kept) + '.tmp').replace(kept)
        parts, counts, seen, tokens, update_started = {}, {}, 0, 0, time.perf_counter()

    for item in loader:
        if current is not None and item['update'] != current:
            finish(current)
        current = item['update']
        out, targets = forward(qwen, heads, item, device, grad=True, use_aux=not a.no_aux)
        total, terms, term_counts = losses(out, targets, loss_weights)
        (total / a.accumulate).backward()
        if a.debug_grads:
            def stat(parameters):
                grads = [p.grad for p in parameters if p.grad is not None]
                bad = sum(int((~torch.isfinite(g)).sum()) for g in grads)
                top = max((float(g.float().abs().max()) for g in grads), default=0.0)
                return {'tensors': len(grads), 'nonfinite': bad, 'max_abs': top}
            print(json.dumps({'debug': item['update'], 'loss': float(total), 'terms': terms, 'heads': stat(heads.parameters()),
                              'backbone': stat(backbone), 'z_abs_max': float(out['z'].abs().max()),
                              'tokens': item['tokens'], 'examples': len(item['ids'])}), flush=True)
        for name, value in terms.items():
            parts[name] = parts.get(name, 0.0) + value
        for name, value in term_counts.items():
            counts[name] = counts.get(name, 0) + value
        seen += len(item['ids'])
        tokens += item['tokens']
    if current is not None:
        finish(current)
    report['train_seconds'] = time.monotonic() - started
    (a.out / 'TRAIN.json').write_text(json.dumps(report))
    if a.save:
        save_judge()
        (a.out / 'CHECKPOINT.json').write_text(json.dumps({'updates_done': total_updates, 'planned_updates': total_updates}))

    if a.predict_heldout:
        heldout = data.read_examples(a.examples / 'EXAMPLES_heldout.jsonl', training=False)
        if a.heldout_pairs:
            chosen = set(sorted({e['pair_id'] for e in heldout}, key=lambda p: data.h('heldout', p))[:a.heldout_pairs])
            heldout = [e for e in heldout if e['pair_id'] in chosen or (a.e4_all and e.get('e4_kind'))]
        if a.heldout_limit:
            heldout = heldout[:a.heldout_limit]
        order = sorted(range(len(heldout)), key=lambda i: (len(heldout[i].get('clauses') or []), heldout[i]['id']))
        chunks = [(0, order[i:i + a.predict_batch]) for i in range(0, len(order), a.predict_batch)]
        timing = {}
        for mode, with_items in (('items', True), ('noitems', False)):
            if (a.blind == 'request' and with_items) or mode not in a.modes.split(','):
                continue
            loader = make_loader(heldout, chunks, training=False, with_items=with_items, rank_pairs=False)
            records, timing[mode] = predict(qwen, heads, loader, device, stats)
            with open(a.out / ('PRED_%s.jsonl' % mode), 'w') as handle:
                for record in records:
                    handle.write(json.dumps(record) + '\n')
        report['predict'] = timing
        (a.out / 'TRAIN.json').write_text(json.dumps(report))
    print(json.dumps({'done': a.out.name, 'seconds': round(time.monotonic() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
