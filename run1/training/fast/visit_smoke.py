"""Loader-only proof that production visits reach the SFT trainer's batches.

``fixture`` writes a six-pass visit generation for named pairs from a label
export, one accepted slot per pass (A..F). It is scoped to the smoke test and
says so in its mix.json; production visits come only from production_visits.py
on a complete export, which keeps its own draw and completeness checks.

``batch`` runs the trainer's own load_request_mix, PassPlan and RecordLoader
collator through a CPU DataLoader (num_workers=0) on captured records. It
needs no model weights or optimizer: the decoder schema comes from META.pkl's
decoder_config and the image-token/vision settings from the pinned config.

    python -m training.fast.visit_smoke fixture --labels sft-labels.jsonl.gz \
        --pairs editor-production-pairs.jsonl.gz --pair-id PID --out visits
    python -m training.fast.visits manifest --visits visits --pairs ... --native sft_train.jsonl.gz --out m.jsonl.gz
    python -m training.fast.cpu_capture --config SFT.json --manifest m.jsonl.gz --sources images \
        --open-items open_items --out records --workers 1 --limit 1
    python -m training.fast.visit_smoke batch --records records --visits visits --pin-dir pin \
        --open-items open_items --out SMOKE.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path

from .requests import file_sha256

SLOTS = 'ABCDEF'
# production_export.IDENTITY and the visit fields production_visits.visit copies from a label row.
VISIT_IDENTITY = ('pair_id', 'pool', 'family_id', 'split', 'before_sha256', 'final_sha256',
                  'source_record_sha256', 'original_program_sha256')
VISIT_FIELDS = ('request', 'source', 'slot', 'role', 'wording_style', 'length_class', 'writer_policy',
                'word_count', 'writer_request_id', 'measured_facts', 'about_original_notes')


def _rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


def fixture(labels_path, pairs_path, pair_ids, out):
    wanted = set(pair_ids)
    labels = {pid: {} for pid in wanted}
    for row in _rows(labels_path):
        if row['pair_id'] in wanted:
            if row['slot'] in labels[row['pair_id']]:
                raise ValueError('slot %s repeats for %s' % (row['slot'], row['pair_id']))
            labels[row['pair_id']][row['slot']] = row
    frozen = {row['pair_id']: row for row in _rows(pairs_path) if row['pair_id'] in wanted}
    for pid in pair_ids:
        if set(labels[pid]) != set(SLOTS):
            raise ValueError('%s has slots %s, not A-F' % (pid, ''.join(sorted(labels[pid]))))
        if pid not in frozen:
            raise ValueError('%s is not in %s' % (pid, pairs_path))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for number, slot in enumerate(SLOTS, 1):
        with gzip.open(out / ('sft-%d.jsonl.gz' % number), 'wt', encoding='utf-8') as handle:
            for pid in pair_ids:
                label = labels[pid][slot]
                # Hydrate identity from the frozen pair; the compact label snapshot carries only digests.
                identity = {k: frozen[pid][k] for k in VISIT_IDENTITY if k in frozen[pid]}
                for key in VISIT_IDENTITY:
                    if key in label and label[key] != identity.get(key):
                        raise ValueError('%s: label %s differs from the frozen pair' % (pid, key))
                row = dict(identity, visit=number, language='en',
                           **{k: label[k] for k in VISIT_FIELDS if k in label})
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    mix = {'pool': 'sft', 'accepted_pairs': len(pair_ids), 'passes': list(range(1, len(SLOTS) + 1)),
           'seed': None, 'base_writer_policy': labels[pair_ids[0]]['A'].get('writer_policy'),
           'source_manifest': None,
           'fixture': {'scope': 'visit_smoke loader proof only; not a production draw',
                       'schedule': 'pass n shows accepted slot ABCDEF[n-1]', 'pair_ids': list(pair_ids),
                       'labels': str(labels_path), 'labels_sha256': file_sha256(labels_path),
                       'pairs': str(pairs_path), 'pairs_sha256': file_sha256(pairs_path)}}
    (out / 'mix.json').write_text(json.dumps(mix, indent=1) + '\n')
    return mix


# Decoder-batch fields sized by the Qwen context length (the cross-attention memory index).
MEMORY_LENGTH_FIELDS = frozenset({'tokens', 'kv_index', 'kv_owner'})


def _same(a, b, skip=frozenset()):
    import torch
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                and (torch.equal(a, b) or (a.is_floating_point() and torch.allclose(a, b, rtol=0, atol=0,
                                                                                   equal_nan=True))))
    if isinstance(a, dict):
        return (isinstance(b, dict) and a.keys() == b.keys()
                and all(_same(a[k], b[k], skip) for k in a if k not in skip))
    if isinstance(a, (list, tuple)):
        return (isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(_same(x, y, skip) for x, y in zip(a, b)))
    return a == b


def _shapes(value):
    import torch
    if isinstance(value, torch.Tensor):
        return '%s%s' % (str(value.dtype).replace('torch.', ''), list(value.shape))
    if isinstance(value, dict):
        return {k: _shapes(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shapes(v) for v in value]
    return value


def _numel(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel()
    if isinstance(value, dict):
        return sum(_numel(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_numel(v) for v in value)
    return 0


def _target_events(record):
    """(operation, head) of every scored teacher event in a compiled record."""
    from collections import Counter
    offsets = [0]
    for n in record['row_q'][:-1]:
        offsets.append(offsets[-1] + int(n))
    counts = Counter()
    for row, position in zip(record['e_row'], record['e_qpos']):
        query = record['q'][offsets[int(row)] + int(position)]
        counts['%s/%s' % (record['operation_names'][query[1]], record['head_names'][query[0]])] += 1
    return dict(sorted(counts.items()))


def batch(args):
    from torch.utils.data import DataLoader
    from .batch import DecoderSchema, collate
    from .decoder import to_torch
    from .retokenize import Prompt, image_count
    from .train import PassPlan, RecordLoader, _records, decoder_config, load_request_mix, parser
    meta = pickle.loads((args.records / 'META.pkl').read_bytes())
    files = _records(args.records)
    targs = parser().parse_args(['--records', str(args.records), '--request-visits', str(args.visits),
                                 '--model-dir', '-', '--pin-dir', str(args.pin_dir), '--open-items',
                                 str(args.open_items), '--out', '-', '--device', 'cpu', '--workers', '0',
                                 '--passes', str(args.passes), '--batch', str(args.batch),
                                 '--microbatch', str(args.microbatch)])
    # The trainer's own pre-allocation guard: stored-id rebuild, visit files, record index binding.
    mix = load_request_mix(targs, meta, files)
    schema = DecoderSchema.from_config(decoder_config(meta, args.open_items))
    plan = PassPlan(len(files), targs.passes, targs.batch, targs.microbatch)
    pin = json.loads((args.pin_dir / 'config.json').read_text())
    prompt = Prompt(args.pin_dir)
    if prompt.image_id != pin['image_token_id']:
        raise ValueError('pinned tokenizer and model config disagree on the image token')
    vision = {'spatial_merge_size': pin['vision_config']['spatial_merge_size'],
              'num_grid_per_side': int(pin['vision_config']['num_position_embeddings'] ** .5)}
    per_pass = (len(files) + targs.batch - 1) // targs.batch

    def collator():
        # train.run's construction with its defaults (bucket ratio 4, shared KV, chunked cards, host positions).
        return RecordLoader(files, meta, schema, args.pin_dir, plan.denominators, pin['image_token_id'],
                            bucket_ratio=targs.bucket_ratio, bank_budget=targs.bank_budget, vision=vision,
                            shared_kv=bool(targs.shared_kv), card_chunked=bool(targs.card_chunked),
                            request_mix=mix, updates_per_pass=per_pass)

    straight = collator()
    items = list(DataLoader(plan.keys, batch_size=None, num_workers=0, collate_fn=straight))
    natives = {}
    if args.manifest is not None:
        with gzip.open(args.manifest, 'rt', encoding='utf-8') as handle:
            natives = {row['pair_id']: row for row in map(json.loads, handle)}
    from .visits import program_sha256
    updates = []
    for (update, indices), item in zip(plan.keys, items):
        loaded = straight._load_records(update, indices)
        raws = [pickle.loads(files[i].read_bytes()) for i in indices]
        rows = []
        for b, (record, raw) in enumerate(zip(loaded, raws)):
            text = record['request_text']
            count = image_count(raw['input_ids'].tolist(), prompt.image_id)
            ids = record['input_ids'].tolist()
            n = len(ids)
            decoded = prompt.tokenizer.decode([t for t in ids if t != prompt.image_id])
            # Written out by hand (Qwen3.5 template, no system message, thinking off), independent of the helper.
            expected = ('<|im_start|>user\n<|vision_start|><|vision_end|>' + text
                        + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
            identity = record['source_identity']
            native = natives.get(record['pair_id'])
            rows.append({
                'pair_id': record['pair_id'], 'pass': record['request_visit']['pass'],
                'visit': record['request_visit'], 'request': text,
                'ids_equal_pinned_rebuild': ids == prompt.request_only_ids(text, count),
                'ids_reach_backbone_batch': item['backbone']['input_ids'][b, :n].tolist() == ids,
                'input_is_exactly_photo_and_request': decoded == expected,
                'no_system_turn': '<|im_start|>system' not in decoded,
                'no_json_wrapper': 'execution_semantics' not in decoded,
                'capture_request_absent': meta['role_prompt'] not in decoded and all(
                    v not in decoded for v in meta['request'].values() if isinstance(v, str)),
                'tokens': {'total': n, 'image': count, 'text': n - count,
                           'stored_total': int(raw['input_ids'].shape[0])},
                'decoded_input': decoded,
                'image_grid_thw': record['image_grid_thw'].tolist(),
                'image_grid_unchanged': record['image_grid_thw'].tolist() == raw['image_grid_thw'].tolist(),
                'image_tokens_unchanged': count == image_count(ids, prompt.image_id),
                'non_request_fields_unchanged': all(
                    _same(record[k], raw[k]) if not hasattr(raw[k], 'tolist') else
                    record[k].tolist() == raw[k].tolist() for k in raw if k not in ('input_ids', 'mm_token_type_ids')),
                'source_identity': identity,
                'teacher_program': None if native is None else {
                    'calls': native['original_program']['calls'],
                    'recomputed_sha256': program_sha256(native['original_program']['calls']),
                    'matches_record': program_sha256(native['original_program']['calls'])
                    == identity['original_program_sha256']},
                'target_events': _target_events(raw)})
        def collated(records):
            return to_torch(collate(records, schema, loss_denominator=plan.denominators[update],
                                    bucket_ratio=targs.bucket_ratio))

        raw_batch = collated(raws)
        updates.append({'update': update, 'records': rows,
                        'decoder_batch_equals_rewritten_record_collation': _same(item['decoder'], collated(loaded)),
                        # Queries, prefixes and teacher events do not depend on the request.
                        'teacher_targets_equal_raw_record': _same(item['decoder'], raw_batch, MEMORY_LENGTH_FIELDS),
                        'memory_tokens': [int(t) for t in item['decoder']['tokens']],
                        'memory_tokens_equal_prompt': [int(t) for t in item['decoder']['tokens']]
                        == [r['tokens']['total'] for r in rows],
                        'decoder_batch_elements': _numel(item['decoder']),
                        'backbone': _shapes({k: v for k, v in item['backbone'].items()}),
                        'pixel_values': list(item['backbone']['pixel_values'].shape)})
    # Simulated resume: a fresh collator starting at a later update, as a restarted process would.
    resume_keys = [key for key in plan.keys if key[0] >= args.resume_update]
    resumed = list(DataLoader(resume_keys, batch_size=None, num_workers=0, collate_fn=collator()))
    offset = len(plan.keys) - len(resume_keys)
    first = collator()._load_records(*resume_keys[0])[0]
    resume = {'from_update': args.resume_update, 'pass': first['request_visit']['pass'], 'request': first['request_text'],
              'items_equal_straight_run': all(_same(a, b) for a, b in zip(resumed, items[offset:])),
              'items': len(resumed)}
    report = {'schema': 'visit-smoke/1', 'records': str(args.records), 'visits': str(args.visits),
              'request_mix': mix['config'], 'coverage': mix['coverage'],
              'stored_ids_reproduced_before_rewrite': True, 'plan': {'passes': targs.passes, 'batch': targs.batch,
                                                                     'microbatch': targs.microbatch,
                                                                     'updates': len(plan.denominators)},
              'decoder_config': {'width': meta['decoder_config']['width'], 'layers': meta['decoder_config']['layers'],
                                 'memory_width': meta['decoder_config']['memory_width']},
              'decoder_batch_shapes': _shapes(items[0]['decoder']), 'updates': updates, 'resume': resume}
    checks = [r[k] for u in updates for r in u['records'] for k in
              ('ids_equal_pinned_rebuild', 'ids_reach_backbone_batch', 'input_is_exactly_photo_and_request',
               'no_system_turn', 'no_json_wrapper',
               'capture_request_absent', 'image_grid_unchanged', 'image_tokens_unchanged',
               'non_request_fields_unchanged')]
    checks += [u['decoder_batch_equals_rewritten_record_collation'] and u['teacher_targets_equal_raw_record']
               and u['memory_tokens_equal_prompt'] and u['decoder_batch_elements'] > 0 for u in updates]
    checks += [r['teacher_program']['matches_record'] for u in updates for r in u['records'] if r['teacher_program']]
    checks.append(resume['items_equal_straight_run'])
    report['all_checks_pass'] = all(checks)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fixture')
    f.add_argument('--labels', type=Path, required=True)
    f.add_argument('--pairs', type=Path, required=True)
    f.add_argument('--pair-id', action='append', required=True)
    f.add_argument('--out', type=Path, required=True)
    b = sub.add_parser('batch')
    b.add_argument('--records', type=Path, required=True)
    b.add_argument('--visits', type=Path, required=True)
    b.add_argument('--pin-dir', type=Path, required=True)
    b.add_argument('--open-items', type=Path, required=True)
    b.add_argument('--manifest', type=Path, default=None, help='capture manifest, to show the teacher program')
    b.add_argument('--passes', type=int, default=6)
    b.add_argument('--batch', type=int, default=1)
    b.add_argument('--microbatch', type=int, default=1)
    b.add_argument('--resume-update', type=int, default=3)
    b.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.command == 'fixture':
        print(json.dumps(fixture(args.labels, args.pairs, args.pair_id, args.out), indent=1))
    else:
        report = batch(args)
        print(json.dumps({'all_checks_pass': report['all_checks_pass'], 'resume': report['resume'],
                          'passes': [[r['pass'], r['visit'].get('slot'), r['request']]
                                     for u in report['updates'] for r in u['records']]}, indent=1,
                         ensure_ascii=False))
        if not report['all_checks_pass']:
            raise SystemExit('a smoke check failed; see %s' % args.out)


if __name__ == '__main__':
    main()
