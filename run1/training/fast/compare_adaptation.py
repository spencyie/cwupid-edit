"""Frozen vs LoRA vs full language-decoder SFT on the same originals, judged on held-out data.

One arm per invocation (one GPU each). Every arm starts from the same pretrained
Qwen3.5-4B and the same warmed-up action decoder (``--init-decoder``, produced
by ``--stage warmup``), sees the same training originals in the same order, and
is evaluated on the same held-out originals:

  heldout     per-original stage-averaged event NLL (the SFT objective) and its
              S/T/G/V parts, on validation-split originals never trained on
  retention   next-token NLL of captions the untouched base model wrote for
              held-out photos: a cheap measure of drift from pretrained Qwen
              (the assessor later trains on this same merged base)
  census      (--census / --census-start) loss split by stage, law kind, head and
              position, and the slider-width census (training.fast.census)

Adaptation:
  frozen  no backbone parameter trains; the backbone runs without gradients,
          as in the decoder warmup (the control for "does the backbone need
          training at all")
  lora    the adopted recipe: editor LoRA rank 128 / alpha 128 on the 248
          language linears (ADOPTED_DESIGN_20261028.md)
  full    every parameter of the language decoder blocks and final norm
          (ARCHITECTURE_BRAINSTORM_20261025.md §14); vision tower, projector,
          token embeddings and the unused LM head stay frozen

The action decoder always trains in full at --decoder-lr. FP32-master AdamW,
constant learning rates, weight decay 0.01, as in the adopted optimizer law.
Collation uses the trainer's defaults (bucket ratio 4, host positions, banked
heads, shared keys, chunked count DP).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import pickle
import sys
import time
from pathlib import Path

from .evaluate import heldout, retention_nll, retention_set
from .train import PassPlan, RecordLoader, _records, build_model, full_trainable  # noqa: F401

ADAPTATIONS = ('frozen', 'lora', 'full')


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-records', type=Path, required=True)
    ap.add_argument('--eval-records', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--pin-dir', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--fla-path', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--stage', choices=('warmup', 'action'), default='action')
    ap.add_argument('--adaptation', choices=ADAPTATIONS, default='lora')
    ap.add_argument('--backbone-lr', type=float, default=1e-4)
    ap.add_argument('--decoder-lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=128)
    ap.add_argument('--passes', type=int, default=1)
    ap.add_argument('--max-updates', type=int, default=None)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--microbatch', type=int, default=16)
    ap.add_argument('--eval-microbatch', type=int, default=16)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--eval-limit', type=int, default=None)
    ap.add_argument('--retention', type=int, default=48)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--init-decoder', type=Path, default=None)
    ap.add_argument('--save-decoder', type=Path, default=None)
    ap.add_argument('--save-policy', type=Path, default=None,
                    help='directory for the final policy (backbone.pt = the trained backbone tensors by name, '
                         'decoder.pt, POLICY.json): the layout rl_train --init-policy reads')
    ap.add_argument('--save-moments', action='store_true',
                    help='with --save-policy: also write moments.pt, the optimizer\'s second moments of every '
                         'trained tensor and its step count (rl_train --init-moments reads it; FP32, large)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed-actor', type=int, default=1947, help='LoRA initialization seed')
    ap.add_argument('--retention-cache', type=Path, default=None,
                    help='shared base-model captions: written by the warmup run, read by every arm')
    ap.add_argument('--bucket-ratio', type=float, default=4.0, help='as training.fast.train (default 4)')
    ap.add_argument('--host-positions', type=int, default=1, help='as training.fast.train (default 1)')
    ap.add_argument('--census', action='store_true', help='loss split + slider census of the final model')
    ap.add_argument('--census-start', action='store_true', help='also census the initial model (update 0)')
    return ap


def backbone_parameters(model, stage, adaptation):
    """The backbone tensors this arm updates; sets requires_grad on every parameter."""
    if stage == 'warmup' or adaptation == 'frozen':
        for p in model.parameters():
            p.requires_grad_(False)
        return []
    if adaptation == 'full':
        full_trainable(model)
    return [p for p in model.parameters() if p.requires_grad]


def save_policy(path, model, decoder, *, info=None):
    """The trained policy as rl_train --init-policy reads it: backbone.pt maps
    every trained backbone tensor (requires_grad) to its value, decoder.pt is
    the decoder state. Written to a temporary name and renamed."""
    import torch
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    backbone = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
    for name, state in (('backbone.pt', backbone), ('decoder.pt', decoder.state_dict())):
        tmp = path / (name + '.tmp')
        torch.save(state, tmp)
        tmp.replace(path / name)
    (path / 'POLICY.json').write_text(json.dumps(dict(info or {}, backbone_tensors=len(backbone),
                                                     backbone_parameters=sum(p.numel() for p in backbone.values())),
                                                 indent=1))
    return len(backbone)


def save_moments(path, model, decoder, optimizer):
    """moments.pt next to a saved policy: the optimizer's second moments by tensor name
    ({'steps', 'decoder': {name: v}, 'backbone': {name: v}}), for rl_train --init-moments."""
    import torch
    by_id = {id(p): v for p, v in zip(optimizer.parameters, optimizer.second_moments())}
    moments = {'steps': int(optimizer.steps),
               'decoder': {n: by_id[id(p)] for n, p in decoder.named_parameters() if by_id.get(id(p)) is not None},
               'backbone': {n: by_id[id(p)] for n, p in model.named_parameters()
                            if p.requires_grad and by_id.get(id(p)) is not None}}
    tmp = Path(path) / 'moments.pt.tmp'
    torch.save(moments, tmp)
    tmp.replace(Path(path) / 'moments.pt')
    return {'steps': moments['steps'], 'decoder_tensors': len(moments['decoder']),
            'backbone_tensors': len(moments['backbone'])}


def backbone_needs_grad(stage, adaptation):
    return stage == 'action' and adaptation != 'frozen'


def run_arm(args, *, model, decoder, qwen, train_files, eval_files, meta, device, processor=None, log=print):
    """One arm. model: PEFT actor (lora/warmup) or the plain Qwen3_5ForConditionalGeneration
    (full/frozen); qwen: its inner Qwen3_5Model. Writes RESULT.json (and CENSUS_*.json)."""
    import torch
    from torch.utils.data import DataLoader
    from .backbone import backbone_taps
    from .batch import DecoderSchema
    from .decoder import decoder_outputs, stage_nll, to_device
    from .optim import MasterAdamW

    cuda = str(device).startswith('cuda')
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.init_decoder is not None:
        decoder.load_state_dict(torch.load(args.init_decoder, map_location=device))
    taps = tuple(meta['taps'])
    backbone = backbone_parameters(model, args.stage, args.adaptation)
    grad_backbone = backbone_needs_grad(args.stage, args.adaptation)
    groups = [(list(decoder.parameters()), args.decoder_lr)]
    if backbone:
        groups.append((backbone, args.backbone_lr))
    optimizer = MasterAdamW(groups=groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=cuda)
    schema = DecoderSchema.from_decoder(decoder)
    base_config = (model.get_base_model() if hasattr(model, 'get_base_model') else model).config
    image_token_id = base_config.image_token_id
    vision = None
    if args.host_positions:
        v = base_config.vision_config
        vision = {'spatial_merge_size': v.spatial_merge_size, 'num_grid_per_side': int(v.num_position_embeddings ** .5)}
    plan = PassPlan(len(train_files), args.passes, args.batch, args.microbatch, args.max_updates)
    loader_options = dict(num_workers=args.workers, pin_memory=cuda,
                          prefetch_factor=4 if args.workers else None)
    collation = dict(bucket_ratio=args.bucket_ratio, vision=vision)
    train_loader = DataLoader(plan.keys, batch_size=None, persistent_workers=args.workers > 0, **loader_options,
                              collate_fn=RecordLoader(train_files, meta, schema, args.pin_dir,
                                                      plan.denominators, image_token_id, **collation))
    eval_keys = [(0, list(range(i, min(i + args.eval_microbatch, len(eval_files)))))
                 for i in range(0, len(eval_files), args.eval_microbatch)]
    eval_loader_fn = RecordLoader(eval_files, meta, schema, args.pin_dir, [1], image_token_id, **collation)
    census_loader_fn = RecordLoader(eval_files, meta, schema, args.pin_dir, [1], image_token_id, census=True,
                                    **collation)

    def save():
        (args.out / 'RESULT.json').write_text(json.dumps(report, indent=1))

    def evaluate(update):
        loader = DataLoader(eval_keys, batch_size=None, collate_fn=eval_loader_fn, **loader_options)
        t = time.monotonic()
        entry = {'update': update, 'heldout': heldout(qwen, decoder, loader, taps, device)}
        if retention and args.stage == 'action':
            entry['retention_nll'] = retention_nll(model, retention, device)
        entry['eval_seconds'] = time.monotonic() - t
        report['evals'].append(entry)
        log(json.dumps({'eval': {k: v for k, v in entry.items() if k != 'heldout'}
                        | {'sft_mean': entry['heldout']['sft_mean']}}))
        save()

    def run_census(update):
        try:
            census_pass(update)
        except Exception:   # the held-out results stand without it; the error is reported
            import traceback
            report.setdefault('census_errors', []).append({'update': update, 'error': traceback.format_exc()[-4000:]})
            log(json.dumps({'census_error': update}))
            save()

    def census_pass(update):
        from .census import census
        loader = DataLoader(eval_keys, batch_size=None, collate_fn=census_loader_fn, **loader_options)
        t = time.monotonic()
        result = census(qwen, decoder, loader, taps, device, schema)
        result.update(update=update, arm=args.out.name, adaptation=args.adaptation, backbone_lr=args.backbone_lr,
                      seconds=time.monotonic() - t)
        (args.out / ('CENSUS_%d.json' % update)).write_text(json.dumps(result, indent=1))
        report.setdefault('census', []).append({'update': update, 'file': 'CENSUS_%d.json' % update,
                                                'sft_mean': result['sft_mean'], 'seconds': result['seconds']})
        log(json.dumps({'census': update, 'sft_mean': result['sft_mean'], 'seconds': round(result['seconds'], 1),
                        'mismatch': result['max_relative_sft_mismatch_vs_stage_nll']}))
        save()

    report = {'schema': 'fast-adaptation-compare/2', 'stage': args.stage, 'adaptation': args.adaptation,
              'backbone_lr': args.backbone_lr if backbone else 0.0, 'decoder_lr': args.decoder_lr, 'rank': args.rank,
              'passes': args.passes, 'batch': args.batch, 'microbatch': args.microbatch,
              'bucket_ratio': args.bucket_ratio, 'host_positions': bool(args.host_positions),
              'train_records': len(train_files), 'eval_records': len(eval_files),
              'planned_updates': len(plan.denominators),
              'backbone_trainable_parameters': sum(p.numel() for p in backbone),
              'backbone_gradients': grad_backbone,
              'decoder_parameters': sum(p.numel() for p in decoder.parameters()),
              'init_decoder': str(args.init_decoder) if args.init_decoder else None, 'seed_actor': args.seed_actor,
              'gpu': torch.cuda.get_device_name(device) if cuda else 'cpu', 'updates': [], 'evals': []}
    retention = []
    if args.retention and processor is not None:
        cache = args.retention_cache
        if cache is not None and cache.exists():
            retention = torch.load(cache)
            report['retention_source'] = str(cache)
        else:
            # The model is still untouched pretrained Qwen here (LoRA B = 0).
            t = time.monotonic()
            retention = retention_set(model, processor, eval_files, meta, device, args.retention)
            report['retention_generation_seconds'] = time.monotonic() - t
            if cache is not None:
                torch.save(retention, cache)
                report['retention_source'] = 'generated and saved: ' + str(cache)
    report['setup_seconds'] = time.monotonic() - started
    save()
    if args.stage == 'action':
        evaluate(0)
        if args.census_start:
            run_census(0)
    current, update_started, losses = None, None, []

    def finish(update):
        optimizer.step()
        optimizer.zero_grad()
        sync()
        entry = {'update': update, 'train_loss': float(torch.stack(losses).sum()),
                 'wall_seconds': time.perf_counter() - update_started}
        if cuda:
            entry['peak_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
        report['updates'].append(entry)
        if not math.isfinite(entry['train_loss']):
            raise RuntimeError('nonfinite training loss at update %d' % update)
        if update % 10 == 0:
            log(json.dumps(entry))
            save()
        if args.stage == 'action' and (update + 1) % args.eval_every == 0:
            evaluate(update + 1)

    for item in train_loader:
        update = item['update']
        if update != current:
            if current is not None:
                finish(current)
            current, update_started, losses = update, time.perf_counter(), []
        hidden_inputs = to_device(item['backbone'], device)
        batch = to_device(item['decoder'], device)
        with (contextlib.nullcontext() if grad_backbone else torch.no_grad()):
            hidden = backbone_taps(qwen, hidden_inputs, taps)
        loss, _, _ = stage_nll(decoder_outputs(decoder, batch, hidden), batch)
        loss.backward()
        losses.append(loss.detach())
    finish(current)
    if args.stage == 'action' and (len(plan.denominators)) % args.eval_every != 0:
        evaluate(len(plan.denominators))
    if args.stage == 'action' and args.census:
        run_census(len(plan.denominators))
    if args.save_decoder is not None:
        torch.save(decoder.state_dict(), args.save_decoder)
    if getattr(args, 'save_policy', None) is not None:
        report['saved_policy'] = {'path': str(args.save_policy), 'backbone_tensors': save_policy(
            args.save_policy, model, decoder,
            info={'adaptation': args.adaptation, 'backbone_lr': args.backbone_lr, 'decoder_lr': args.decoder_lr,
                  'updates': len(plan.denominators), 'train_records': len(train_files),
                  'init_decoder': str(args.init_decoder) if args.init_decoder else None,
                  'final_heldout_sft_mean': report['evals'][-1]['heldout']['sft_mean'] if report['evals'] else None})}
        if getattr(args, 'save_moments', False):
            report['saved_moments'] = save_moments(args.save_policy, model, decoder, optimizer)
    report['wall_seconds'] = time.monotonic() - started
    save()
    return report


def main():
    args = parser().parse_args()
    sys.path.append(str(args.fla_path))
    import torch
    from transformers import AutoProcessor
    from .backbone import bind_fla

    torch.cuda.set_device(args.device)
    meta = pickle.loads((args.train_records / 'META.pkl').read_bytes())
    train_files, eval_files = _records(args.train_records), _records(args.eval_records)
    if args.eval_limit:
        eval_files = eval_files[:args.eval_limit]
    lora = args.adaptation == 'lora' or args.stage == 'warmup'
    model, decoder = build_model(args.model_dir, args.open_items, meta, device=args.device, rank=args.rank,
                                 adapter=lora, seed_actor=args.seed_actor)
    qwen = model.get_base_model().model if lora else model.model
    bound = bind_fla(qwen)
    processor = AutoProcessor.from_pretrained(args.pin_dir, local_files_only=True)
    report = run_arm(args, model=model, decoder=decoder, qwen=qwen, train_files=train_files, eval_files=eval_files,
                     meta=meta, device=args.device, processor=processor)
    report['fla_layers_bound'] = bound
    (args.out / 'RESULT.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
