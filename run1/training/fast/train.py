"""Fast teacher-forced SFT trainer: decoder warmup and the action stage.

Inputs are compiled originals (training.fast.records + view PNG + token ids)
and the pinned model/processor. Workers decode views, run the image processor
and collate decoder batches; the main process only copies pinned tensors and
runs forward/backward/optimizer.

Adaptation (action stage):
  full  (default) every parameter of the Qwen3.5 language decoder blocks and
        final norm, backbone LR 1e-5; vision tower, projector, embeddings and
        the unused LM head stay frozen. Chosen after the 2026-11-10 comparison
        (results_20261110_lora_vs_full/): held-out loss tied with LoRA r128,
        less drift from pretrained Qwen than LoRA at 1e-4.
  lora  the adopted editor LoRA rank 128 / alpha 128 (backbone LR 1e-4).
The action decoder always trains in full at --decoder-lr (1e-4). FP32-master
AdamW with weight decay 0.01. By default the learning rates are constant and
gradients are not clipped. Opt-in (plan of record 2026-11-24.56,
sft.lr_schedule_clip: --clip 1.0 --ramp-updates 200 --decay-to 0.1 for the
six-pass action stage): --clip limits the total gradient norm of each update,
--ramp-updates raises both rates linearly over the first updates, --decay-to
then lowers them along a cosine to that fraction by the last update of the
--passes plan (see lr_scale). Every update's gradient norm before clipping is
written to TRAIN.json as grad_norm.

Plans: --passes P runs exact ordered passes over the records with real tails
(the corpus run); --updates N cycles the records N times (timing runs).
Checkpoints (--checkpoint-dir/--checkpoint-every) resume exactly (--resume).

  # decoder warmup, then the two-pass action stage on the corpus
  python -m training.fast.train --stage warmup --max-updates 500 --save-decoder warm.pt ...
  python -m training.fast.train --stage action --passes 2 --init-decoder warm.pt \
      --checkpoint-dir ckpt --checkpoint-every 250 --resume --save-final final ...
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path


def _records(directory):
    return sorted(p for p in Path(directory).glob('[0-9]*.pkl'))


def load_request_mix(args, meta, files=None):
    """Load and check the opt-in request visits before model allocation; old runs return None.

    --request-visits uses the production visit files' preselected request for each
    (pair, 1-based pass) as is (visits.py). (--request-candidates, which selected among
    candidate texts per pass, was removed on 25 Nov 2026: plan of record
    code.request_candidates_removed.)
    """
    visits_dir = getattr(args, 'request_visits', None)
    if visits_dir is None:
        return None
    if args.updates:
        raise ValueError('--request-visits uses --passes, not --updates timing mode')
    # Owner decision 22 Nov 2026 ("Yes, request only"): photo + request text, nothing else.
    if getattr(args, 'eval_records', None) is not None and getattr(args, 'eval_visits', None) is None:
        raise ValueError('--eval-records with --request-visits needs --eval-visits: held-out records keep '
                         'their stored input format, so their requests must come from a validation visit '
                         'generation (training.fast.visits validation)')
    from .retokenize import REQUEST_ONLY, Prompt, verify_stored_ids
    files = _records(args.records) if files is None else files
    prompt = Prompt(args.pin_dir)
    try:
        # Proves this tokenizer and splice reproduce the capture's own stored ids.
        verify_stored_ids(files, prompt, meta)
    except ValueError as exc:
        raise ValueError('%s; refusing to train with --request-visits. '
                         'Retokenize the records with this tokenizer and system prompt first.' % exc) from exc
    from .visits import check_records, load_visits, read_index
    visits = load_visits(visits_dir)
    if args.passes > len(visits['config']['passes']):
        raise ValueError('--passes %d exceeds the %d visit files in %s'
                         % (args.passes, len(visits['config']['passes']), visits_dir))
    for entries in visits['visits'].values():
        for entry in entries:
            prompt.check_plain(entry['request'])
    coverage = check_records(files, read_index(args.records), visits)
    return {'pairs': visits['pairs'], 'visits': visits['visits'], 'coverage': coverage,
            'config': {**visits['config'], 'prompt_format': REQUEST_ONLY}}


class RecordLoader:
    """Picklable worker-side collation, with optional per-pass request ids.

    Load-time rewriting reuses retokenize's splice and leaves compiled files
    untouched. The existing exact pass plan supplies the pass on resume, so no
    sixfold record copies, alternate disk format or mutable epoch state is needed.
    """

    def __init__(self, files, meta, schema, pin_dir, denominators, image_token_id, bucket_ratio=1.5,
                 bank_budget=None, vision=None, shared_kv=True, card_chunked=True, census=False,
                 request_mix=None, updates_per_pass=None):
        self.bucket_ratio, self.bank_budget, self.vision = bucket_ratio, bank_budget, vision
        self.census = census
        self.shared_kv, self.card_chunked = shared_kv, card_chunked
        self.files, self.meta, self.schema = files, meta, schema
        self.pin_dir, self.denominators, self.image_token_id = pin_dir, denominators, image_token_id
        self.processor = None
        self.request_mix, self.updates_per_pass = request_mix, updates_per_pass
        self.request_prompt = None
        if request_mix is not None and (updates_per_pass is None or updates_per_pass <= 0):
            raise ValueError('per-pass requests need a positive updates_per_pass')

    def _load_records(self, update, indices):
        records = [pickle.loads(self.files[i].read_bytes()) for i in indices]
        if self.request_mix is not None:
            from .retokenize import Prompt, rewrite_request
            from .visits import METADATA, lookup
            if self.request_prompt is None:
                self.request_prompt = Prompt(self.pin_dir)
                self.processor = self.request_prompt.processor
            pass_index = update // self.updates_per_pass
            for record in records:
                visit = lookup(self.request_mix, record, pass_index + 1)
                rewrite_request(record, self.request_prompt, None, visit['request'], visit.get('role'),
                                request_only=True)
                # Metadata only: the editor sees the photo and the request text alone.
                record['request_visit'] = {'pass': pass_index + 1,
                                           **{k: visit[k] for k in METADATA if k in visit}}
        return records

    def _image(self, record):
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        if 'pixel_values_bf16' in record:
            pixels = torch.from_numpy(record['pixel_values_bf16']).view(torch.bfloat16)
            return pixels, torch.from_numpy(record['image_grid_thw']).long()
        if self.processor is None:
            from transformers import AutoProcessor
            self.processor = AutoProcessor.from_pretrained(self.pin_dir, local_files_only=True)
        bgr = cv2.imdecode(np.frombuffer(record['view_png'], np.uint8), cv2.IMREAD_COLOR)
        image = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
        out = self.processor.image_processor(images=[image], min_pixels=self.meta['min_pixels'],
                                             max_pixels=self.meta['max_pixels'], return_tensors='pt')
        return out['pixel_values'], out['image_grid_thw'].long()

    def __call__(self, key):
        import torch
        from . import batch as batch_module
        from .backbone import pad_inputs
        from .batch import collate
        batch_module.SHARED_KV = self.shared_kv
        batch_module.CARD_CHUNKED = self.card_chunked
        from .decoder import to_torch
        update, indices = key
        records = self._load_records(update, indices)
        items = []
        for record in records:
            pixels, grid = self._image(record)
            item = {'input_ids': torch.from_numpy(record['input_ids'].astype('int64')),
                    'pixel_values': pixels, 'image_grid_thw': grid}
            if 'mm_token_type_ids' in record:
                item['mm_token_type_ids'] = torch.from_numpy(record['mm_token_type_ids'].astype('int32'))
            items.append(item)
        backbone, _ = pad_inputs(items, image_token_id=self.image_token_id, vision=self.vision)
        extra = {} if self.bank_budget is None else {'bank_budget': self.bank_budget}
        if self.census:
            extra['census'] = True
        decoder = to_torch(collate(records, self.schema, loss_denominator=self.denominators[update],
                                   bucket_ratio=self.bucket_ratio, **extra))
        return {'update': update, 'backbone': backbone, 'decoder': decoder, 'records': len(records)}


class Plan:
    """Ordered microbatch keys: (update, record indices)."""

    def __init__(self, n_records, updates, batch, microbatch):
        self.keys, self.denominators = [], []
        cursor = 0
        for update in range(updates):
            members = [(cursor + i) % n_records for i in range(batch)]
            cursor = (cursor + batch) % n_records
            self.denominators.append(len(members))
            for start in range(0, len(members), microbatch):
                self.keys.append((update, members[start:start + microbatch]))


def build_model(model_dir, open_items, meta, *, device, rank, seed_actor=1947, seed_decoder=1911, adapter=True):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration
    sys.path.insert(0, str(open_items))
    from policy_backend_v1.router import _LANGUAGE
    from policy_decoder_v1 import SharedDecoder
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map=device, local_files_only=True,
        attn_implementation='sdpa').eval().requires_grad_(False)
    targets = sorted(name for name, module in model.named_modules()
                     if isinstance(module, torch.nn.Linear) and _LANGUAGE.fullmatch(name))
    if len(targets) != 248:
        raise RuntimeError('expected the 248 language linear adapter targets, found %d' % len(targets))
    if adapter:
        torch.manual_seed(seed_actor)
        actor = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=targets,
                                                 task_type=TaskType.CAUSAL_LM), adapter_name='editor')
        actor.to(dtype=torch.bfloat16).eval()
        for name, parameter in actor.named_parameters():
            parameter.requires_grad_('.lora_' in name and '.editor.' in name)
    else:
        actor = model
    config = decoder_config(meta, open_items)
    torch.manual_seed(seed_decoder)
    decoder = SharedDecoder(config).to(device=device, dtype=torch.bfloat16).eval()
    return actor, decoder


def decoder_config(meta, open_items):
    """The full-size DecoderConfig recorded in META.pkl (no weights)."""
    if str(open_items) not in sys.path:
        sys.path.insert(0, str(open_items))
    from policy_decoder_v1.core import DecoderConfig, HeadSpec, OperationSpec
    c = meta['decoder_config']
    return DecoderConfig(**{k: v for k, v in c.items() if k not in ('operations', 'heads')},
                         operations=tuple(OperationSpec(**o) for o in c['operations']),
                         heads=tuple(HeadSpec(**h) for h in c['heads'])).checked()


def gpu_busy_union(trace_path):
    """Union of traced GPU kernel/memcpy/memset intervals (microseconds)."""
    events = json.loads(Path(trace_path).read_text())['traceEvents']
    spans = sorted((e['ts'], e['ts'] + e.get('dur', 0)) for e in events
                   if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset'))
    total, end = 0., float('-inf')
    count = len(spans)
    for a, b in spans:
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total, count


def full_trainable(model):
    """Language decoder blocks + final norm of a Qwen3_5ForConditionalGeneration."""
    names = []
    for name, parameter in model.named_parameters():
        train = name.startswith(('model.language_model.layers.', 'model.language_model.norm.'))
        parameter.requires_grad_(train)
        if train:
            names.append(name)
    if not names:
        raise RuntimeError('no language decoder parameters found')
    return names


def pass_order(n_records, pass_index, shuffle_seed=None):
    """Record indices in the order zero-based pass `pass_index` shows them.

    Without a seed: file order, the same in every pass. With a seed (plan of
    record sft.shuffle_each_pass): a different permutation for each pass,
    defined only by SHA-256 of "seed|pass|index", so it is the same on every
    machine and Python version and a resumed run rebuilds it exactly."""
    if shuffle_seed is None:
        return list(range(n_records))
    return sorted(range(n_records),
                  key=lambda i: hashlib.sha256(('%d|%d|%d' % (shuffle_seed, pass_index, i)).encode()).digest())


class PassPlan:
    """Exact ordered passes; the last batch of a pass keeps its real size.
    Every pass shows every record once, in pass_order."""

    def __init__(self, n_records, passes, batch, microbatch, max_updates=None, shuffle_seed=None):
        self.keys, self.denominators = [], []
        update = 0
        for pass_index in range(passes):
            order = pass_order(n_records, pass_index, shuffle_seed)
            for start in range(0, n_records, batch):
                if max_updates is not None and update >= max_updates:
                    return
                members = order[start:start + batch]
                self.denominators.append(len(members))
                for m in range(0, len(members), microbatch):
                    self.keys.append((update, members[m:m + microbatch]))
                update += 1


def lr_scale(update, schedule_updates, ramp_updates=0, decay_to=1.0):
    """Multiplier on both learning rates for zero-based `update`.

    Linear ramp: (update + 1) / ramp_updates over the first ramp_updates
    updates, so the last ramp update runs at the full rate. Then a cosine from
    the full rate down to decay_to, reached exactly at the last update of the
    schedule (index schedule_updates - 1). It depends only on the update index
    and the plan, so a resumed run continues the same schedule. With
    ramp_updates=0 and decay_to=1.0 it is 1.0 everywhere."""
    if update < ramp_updates:
        return (update + 1) / ramp_updates
    if decay_to == 1.0 or schedule_updates <= ramp_updates:
        return 1.0
    progress = min(1.0, (update + 1 - ramp_updates) / (schedule_updates - ramp_updates))
    return decay_to + (1.0 - decay_to) * 0.5 * (1.0 + math.cos(math.pi * progress))


def default_microbatch(stage, adaptation):
    # Largest that fit a 96 GB RTX PRO 6000 in measurement (2026-11-08/10).
    return 32 if stage == 'warmup' else 8 if adaptation == 'full' else 16


def trainable_backbone(model, stage, adaptation):
    """(name, parameter) pairs of the backbone tensors this run updates."""
    if stage == 'warmup':
        for p in model.parameters():
            p.requires_grad_(False)
        return []
    if adaptation == 'full':
        full_trainable(model)
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def load_eval_mix(args, eval_files):
    """The held-out visit generation for --eval-visits, bound to the held-out records; None without it.

    sft.eval_during_run / val.six_requests: evaluation shows every held-out record once per visit
    file, in the same request-only input as training. Every record must have a visit and every
    accepted pair a record, so the evaluated set is exactly the validation generation."""
    directory = getattr(args, 'eval_visits', None)
    if directory is None:
        return None
    if getattr(args, 'request_visits', None) is None or args.eval_records is None:
        raise ValueError('--eval-visits goes with --request-visits and --eval-records')
    from .retokenize import REQUEST_ONLY
    from .visits import check_records, load_visits, read_index
    visits = load_visits(directory, split='validation')
    coverage = check_records(eval_files, read_index(args.eval_records), visits)
    if coverage['accepted_pairs_without_record']:
        raise ValueError('%d accepted validation pairs have no held-out record in %s'
                         % (coverage['accepted_pairs_without_record'], args.eval_records))
    return {'pairs': visits['pairs'], 'visits': visits['visits'], 'coverage': coverage,
            'config': {**visits['config'], 'prompt_format': REQUEST_ONLY}}


def run(args, *, model, decoder, qwen, files, meta, device, eval_files=(), log=print, request_mix=None,
        eval_mix=None):
    """Train one stage. model: PEFT actor (lora/warmup) or the plain
    Qwen3_5ForConditionalGeneration (full); qwen: its inner Qwen3_5Model."""
    import torch
    from torch.utils.data import DataLoader
    from . import checkpoint
    from .backbone import backbone_taps
    from .batch import DecoderSchema
    from .decoder import decoder_outputs, stage_nll, to_device
    from .optim import MasterAdamW
    from . import backbone as backbone_module, decoder as decoder_module
    if request_mix is None:
        request_mix = load_request_mix(args, meta, files)
    if request_mix is not None and eval_files and eval_mix is None:
        raise ValueError('held-out evaluation is not wired for --request-visits (request-only input) '
                         'without a validation visit generation (--eval-visits)')
    if eval_mix is not None and not eval_files:
        raise ValueError('--eval-visits needs held-out records')
    backbone_module.SYNC_FREE = decoder_module.SYNC_FREE = bool(args.sync_free)
    decoder_module.BANKED = bool(args.banked)
    attribute = bool(getattr(args, 'attribute', False))
    span = torch.profiler.record_function if attribute else contextlib.nullcontext

    cuda = str(device).startswith('cuda')
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    started = time.monotonic()
    taps = tuple(meta['taps'])
    backbone = trainable_backbone(model, args.stage, args.adaptation)
    if args.init_decoder is not None:
        # Before the optimizer: its FP32 masters are copied from these weights.
        decoder.load_state_dict(torch.load(args.init_decoder, map_location=device))
    groups = [(list(decoder.parameters()), args.decoder_lr)]
    if backbone:
        groups.append(([p for _, p in backbone], args.backbone_lr))
    optimizer = MasterAdamW(groups=groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=cuda)
    microbatch = args.microbatch or default_microbatch(args.stage, args.adaptation)
    if args.updates:
        plan = Plan(len(files), args.updates, args.batch, microbatch)
    else:
        plan = PassPlan(len(files), args.passes, args.batch, microbatch, args.max_updates,
                        shuffle_seed=args.shuffle_seed)
    total_updates = len(plan.denominators)
    info = {'records': len(files), 'passes': args.passes if not args.updates else None, 'batch': args.batch,
            'stage': args.stage, 'adaptation': args.adaptation, 'backbone_lr': args.backbone_lr,
            'decoder_lr': args.decoder_lr, 'rank': args.rank, 'microbatch': microbatch}
    # Opt-in clipping and learning-rate schedule (sft.lr_schedule_clip). The keys enter the
    # checkpoint identity only when set, so earlier checkpoints still resume unchanged.
    clip, ramp_updates, decay_to = args.clip, args.ramp_updates, args.decay_to
    if clip < 0 or ramp_updates < 0 or not 0 < decay_to <= 1:
        raise ValueError('--clip and --ramp-updates must be >= 0 and --decay-to in (0, 1]')
    scheduled = ramp_updates > 0 or decay_to != 1.0
    # The schedule spans the whole --passes plan even when --max-updates stops early,
    # so a short check run sees the first updates of the real schedule.
    updates_per_pass = (len(files) + args.batch - 1) // args.batch
    schedule_updates = args.updates or args.passes * updates_per_pass
    if clip:
        info['clip'] = clip
    if ramp_updates:
        info['ramp_updates'] = ramp_updates
    if decay_to != 1.0:
        info['decay_to'] = decay_to
    if args.shuffle_seed is not None:
        if args.updates:
            raise ValueError('--shuffle-seed orders exact passes; it does not apply to --updates timing mode')
        info['shuffle_seed'] = args.shuffle_seed
    if request_mix is not None:
        info['request_mix'] = request_mix['config']
        if 'coverage' in request_mix:
            log(json.dumps({'request_visits': request_mix['coverage']}))
    start_update = 0
    if args.resume and args.checkpoint_dir is not None and checkpoint.latest(args.checkpoint_dir) is not None:
        path = checkpoint.latest(args.checkpoint_dir)
        start_update = checkpoint.load(path, backbone=backbone, decoder=decoder, optimizer=optimizer,
                                       info=info, device=device)
        log(json.dumps({'resumed_from': str(path), 'update': start_update}))
    base_config = (model.get_base_model() if hasattr(model, 'get_base_model') else model).config
    image_token_id = base_config.image_token_id
    vision = None
    if args.host_positions:
        v = base_config.vision_config
        vision = {'spatial_merge_size': v.spatial_merge_size,
                  'num_grid_per_side': int(v.num_position_embeddings ** .5)}
    schema = DecoderSchema.from_decoder(decoder)
    keys = [key for key in plan.keys if key[0] >= start_update]
    workers = args.workers
    loader = DataLoader(keys, batch_size=None, num_workers=workers, pin_memory=cuda,
                        prefetch_factor=4 if workers else None, persistent_workers=workers > 0,
                        collate_fn=RecordLoader(files, meta, schema, args.pin_dir, plan.denominators, image_token_id,
                                                bucket_ratio=args.bucket_ratio, bank_budget=args.bank_budget,
                                                vision=vision, shared_kv=bool(args.shared_kv),
                                                card_chunked=bool(args.card_chunked), request_mix=request_mix,
                                                updates_per_pass=(len(files) + args.batch - 1) // args.batch))
    report = {'schema': 'fast-sft-train/2', **info, 'planned_updates': total_updates, 'start_update': start_update,
              'trainable_backbone_parameters': sum(p.numel() for _, p in backbone),
              'decoder_parameters': sum(p.numel() for p in decoder.parameters()),
              'gpu': torch.cuda.get_device_name(device) if cuda else 'cpu', 'updates': [], 'evals': []}
    if request_mix is not None and 'coverage' in request_mix:
        report['request_visits_coverage'] = request_mix['coverage']
    if eval_mix is not None:
        report['eval_visits'] = {**eval_mix['config'], 'coverage': eval_mix['coverage']}
    args.out.mkdir(parents=True, exist_ok=True)

    def save_report():
        (args.out / 'TRAIN.json').write_text(json.dumps(report, indent=1))

    def evaluate(update):
        if not eval_files:
            return
        from .evaluate import heldout
        # With a validation visit generation every record is shown once per visit file, each time
        # with that visit's request (the loader reads the visit from the key's first number).
        visit_count = len(eval_mix['config']['passes']) if eval_mix is not None else 1
        eval_loader = DataLoader([(k, list(range(i, min(i + args.eval_microbatch, len(eval_files)))))
                                  for k in range(visit_count)
                                  for i in range(0, len(eval_files), args.eval_microbatch)],
                                 batch_size=None, num_workers=workers, pin_memory=cuda,
                                 prefetch_factor=4 if workers else None,
                                 collate_fn=RecordLoader(eval_files, meta, schema, args.pin_dir, [1] * visit_count,
                                                         image_token_id,
                                                         bucket_ratio=args.bucket_ratio, bank_budget=args.bank_budget,
                                                         vision=vision, shared_kv=bool(args.shared_kv),
                                                         card_chunked=bool(args.card_chunked), request_mix=eval_mix,
                                                         updates_per_pass=1 if eval_mix is not None else None))
        t = time.monotonic()
        result = heldout(qwen, decoder, eval_loader, taps, device)
        per_input = result.pop('per_record_sft', None)
        if eval_mix is not None:
            n, slots = len(eval_files), eval_mix['config'].get('slots') or ''
            result['inputs'], result['records'] = result['records'], n
            result['by_visit'] = [{'visit': k + 1, 'slot': slots[k] if k < len(slots) else None,
                                   'sft_mean': sum(per_input[k * n:(k + 1) * n]) / n} for k in range(visit_count)]
        entry = {'update': update, 'heldout': result, 'eval_seconds': time.monotonic() - t}
        report['evals'].append(entry)
        log(json.dumps({'eval': entry}))
        save_report()

    profile_from = max(start_update, total_updates - args.profile_updates) if args.profile_updates else None
    profiler = profile_started = None
    current, update_started, losses = None, None, []
    if args.stage == 'action' and start_update == 0:
        evaluate(0)

    def finish(update):
        scale = None
        if scheduled:
            scale = lr_scale(update, schedule_updates, ramp_updates, decay_to)
            optimizer.set_lr_scale(scale)
        with span('ph_optimizer'):
            optimizer.step(max_norm=clip or None, measure_norm=True)
            optimizer.zero_grad()
        with span('ph_update_end_sync'):
            sync()
            train_loss = float(torch.stack(losses).sum())
            grad_norm = float(optimizer.last_grad_norm)
        entry = {'update': update, 'train_loss': train_loss, 'grad_norm': grad_norm,
                 'wall_seconds': time.perf_counter() - update_started}
        if scale is not None:
            entry['lr_scale'] = scale
        if cuda:
            entry['peak_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
        if not math.isfinite(entry['train_loss']):
            raise RuntimeError('nonfinite training loss at update %d' % update)
        if not math.isfinite(grad_norm):
            # Raised before any checkpoint of this update is written: the weights now hold this step.
            raise RuntimeError('nonfinite gradient norm at update %d' % update)
        report['updates'].append(entry)
        done = update + 1
        if update % 10 == 0 or done == total_updates:
            log(json.dumps(entry))
            save_report()
        if args.checkpoint_dir is not None and args.checkpoint_every and done % args.checkpoint_every == 0:
            t = time.monotonic()
            checkpoint.save(args.checkpoint_dir, update=done, backbone=backbone, decoder=decoder,
                            optimizer=optimizer, info=info)
            log(json.dumps({'checkpoint': done, 'seconds': round(time.monotonic() - t, 1)}))
        if args.save_pass_ends is not None and not args.updates and (done % updates_per_pass == 0
                                                                      or done == args.passes * updates_per_pass):
            # sft.pass_end_copies: a weights-only copy at the end of every pass. A copy that already
            # exists is kept (a resumed run crosses the same pass end again), so an uploaded copy never changes.
            number = (done + updates_per_pass - 1) // updates_per_pass
            target = args.save_pass_ends / ('pass_%d' % number)
            if target.exists():
                log(json.dumps({'pass_end_copy': number, 'kept_existing': str(target)}))
            else:
                t = time.monotonic()
                checkpoint.save_final(target, backbone=backbone, decoder=decoder,
                                      info={**info, 'updates': done, 'pass': number,
                                            'model_revision': meta.get('model_revision')})
                log(json.dumps({'pass_end_copy': number, 'update': done, 'path': str(target),
                                'seconds': round(time.monotonic() - t, 1)}))
        if args.stage == 'action' and args.eval_every and done % args.eval_every == 0 and done < total_updates:
            evaluate(done)

    iterator = iter(loader)
    while True:
        with span('ph_data_wait'):
            item = next(iterator, None)
        if item is None:
            break
        update = item['update']
        if update != current:
            if current is not None:
                finish(current)
            if update == profile_from and cuda:
                sync()
                activities = [torch.profiler.ProfilerActivity.CUDA]
                if attribute:
                    activities.append(torch.profiler.ProfilerActivity.CPU)
                profiler = torch.profiler.profile(activities=activities)
                profiler.__enter__()
                profile_started = time.perf_counter()
            current, update_started, losses = update, time.perf_counter(), []
        with span('ph_to_device'):
            hidden_inputs = to_device(item['backbone'], device)
            batch = to_device(item['decoder'], device)
        if args.stage == 'warmup':
            with torch.no_grad():
                hidden = backbone_taps(qwen, hidden_inputs, taps, span=span)
        else:
            hidden = backbone_taps(qwen, hidden_inputs, taps, span=span)
        with span('ph_decoder_forward'):
            outputs = decoder_outputs(decoder, batch, hidden)
        with span('ph_laws'):
            loss, _, _ = stage_nll(outputs, batch)
        with span('ph_backward'):
            loss.backward()
        losses.append(loss.detach())
    if current is not None:
        finish(current)
    if profiler is not None:
        sync()
        window = time.perf_counter() - profile_started
        profiler.__exit__(None, None, None)
        trace = args.out / 'cuda_trace.json'
        profiler.export_chrome_trace(str(trace))
        busy_us, events = gpu_busy_union(trace)
        if attribute:
            from .attribution import attribute_trace
            report['attribution'] = attribute_trace(trace)
        report['profile'] = {'window_seconds': window, 'gpu_busy_seconds': busy_us / 1e6, 'gpu_events': events,
                             'gpu_busy_fraction': busy_us / 1e6 / window,
                             'overhead_fraction': 1 - busy_us / 1e6 / window}
        trace.unlink()
    if args.stage == 'action':
        evaluate(total_updates)
    if args.save_decoder is not None:
        torch.save(decoder.state_dict(), args.save_decoder)
    if args.save_final is not None:
        checkpoint.save_final(args.save_final, backbone=backbone, decoder=decoder,
                              info={**info, 'updates': total_updates, 'model_revision': meta.get('model_revision')})
    walls = [u['wall_seconds'] for u in report['updates'][1:]] or [u['wall_seconds'] for u in report['updates']]
    if walls:
        report['steady_wall_seconds_mean'] = sum(walls) / len(walls)
    report['wall_seconds'] = time.monotonic() - started
    save_report()
    return report


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--request-visits', type=Path, default=None,
                    help='production visit generation (mix.json + sft-{1..6}.jsonl.gz); the preselected '
                         'request of each (pair, 1-based pass), bound to records by source identity; the editor '
                         'input is the photo and the request text only (no system prompt, no JSON wrapper)')
    ap.add_argument('--eval-records', type=Path, default=None)
    ap.add_argument('--eval-visits', type=Path, default=None,
                    help='validation visit generation (training.fast.visits validation): with --request-visits, '
                         'held-out evaluation shows every --eval-records record once per visit file, in the '
                         'request-only input (plan sft.eval_during_run, val.six_requests)')
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--pin-dir', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fla-path', type=Path, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--stage', choices=('action', 'warmup'), default='action')
    ap.add_argument('--adaptation', choices=('full', 'lora'), default='full')
    ap.add_argument('--backbone-lr', type=float, default=None, help='default 1e-5 full, 1e-4 lora')
    ap.add_argument('--decoder-lr', type=float, default=1e-4)
    ap.add_argument('--clip', type=float, default=0.0,
                    help='limit on the total gradient norm of an update, both learning-rate groups together; '
                         '0 = no clipping (plan sft.lr_schedule_clip: 1.0 in the six-pass action stage)')
    ap.add_argument('--ramp-updates', type=int, default=0,
                    help='both learning rates rise linearly to full over this many first updates; 0 = no ramp '
                         '(plan sft.lr_schedule_clip: 200)')
    ap.add_argument('--decay-to', type=float, default=1.0,
                    help='after the ramp both learning rates follow a cosine down to this fraction at the last '
                         'update of the --passes plan; 1.0 = constant (plan sft.lr_schedule_clip: 0.1)')
    ap.add_argument('--rank', type=int, default=128)
    ap.add_argument('--shuffle-seed', type=int, default=None,
                    help='show the records of each pass in a different shuffled order fixed by this seed; default: '
                         'file order in every pass (plan sft.shuffle_each_pass: shuffled in the six-pass action stage)')
    ap.add_argument('--passes', type=int, default=2)
    ap.add_argument('--updates', type=int, default=None, help='timing mode: cycle the records N updates')
    ap.add_argument('--max-updates', type=int, default=None)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--microbatch', type=int, default=None)
    ap.add_argument('--eval-microbatch', type=int, default=16)
    ap.add_argument('--eval-every', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--card-chunked', type=int, default=1,
                    help='1: knot-vector count DP in ~sqrt(P) chunks (depth ~2 sqrt(P)); 0: one step per position')
    ap.add_argument('--shared-kv', type=int, default=1,
                    help='1: cross-attention keys projected once per layer and shared by an original\'s rows')
    ap.add_argument('--host-positions', type=int, default=1,
                    help='1: M-RoPE ids and vision index tables are built in the loader workers')
    ap.add_argument('--banked', type=int, default=1,
                    help='1: banked output heads + one law call per kind; 0: per-head linears and laws')
    ap.add_argument('--bank-budget', type=int, default=None, help='elements per banked head chunk')
    ap.add_argument('--bucket-ratio', type=float, default=4.0,
                    help='decoder rows are padded together while longest/shortest <= this')
    ap.add_argument('--sync-free', type=int, default=1, help='0 restores boolean-mask gathers (device syncs)')
    ap.add_argument('--attribute', action='store_true',
                    help='profile CPU+CUDA over the profiled updates and attribute idle GPU time to phases')
    ap.add_argument('--profile-updates', type=int, default=0)
    ap.add_argument('--init-decoder', type=Path, default=None)
    ap.add_argument('--save-decoder', type=Path, default=None)
    ap.add_argument('--save-pass-ends', type=Path, default=None,
                    help='folder for a weights-only copy at the end of every pass (pass_1, pass_2, ...), written '
                         'like --save-final; an existing copy is kept (plan sft.pass_end_copies)')
    ap.add_argument('--checkpoint-dir', type=Path, default=None)
    ap.add_argument('--checkpoint-every', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--save-final', type=Path, default=None)
    ap.add_argument('--gradient-checkpointing', action='store_true')
    return ap


def main():
    args = parser().parse_args()
    meta = pickle.loads((args.records / 'META.pkl').read_bytes())
    files = _records(args.records)
    request_mix = load_request_mix(args, meta, files)
    if args.backbone_lr is None:
        args.backbone_lr = 1e-5 if args.adaptation == 'full' else 1e-4
    if args.fla_path is not None:
        sys.path.append(str(args.fla_path))
    import torch
    from .backbone import bind_fla
    if str(args.device).startswith('cuda'):
        torch.cuda.set_device(args.device)
    eval_files = _records(args.eval_records) if args.eval_records is not None else []
    eval_mix = load_eval_mix(args, eval_files)
    lora = args.adaptation == 'lora' or args.stage == 'warmup'
    model, decoder = build_model(args.model_dir, args.open_items, meta, device=args.device, rank=args.rank,
                                 adapter=lora)
    qwen = model.get_base_model().model if lora else model.model
    if args.fla_path is not None:
        bind_fla(qwen)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    report = run(args, model=model, decoder=decoder, qwen=qwen, files=files, meta=meta, device=args.device,
                 eval_files=eval_files, request_mix=request_mix, eval_mix=eval_mix)
    print(json.dumps({k: report.get(k) for k in ('planned_updates', 'steady_wall_seconds_mean', 'profile')}), flush=True)


if __name__ == '__main__':
    main()
