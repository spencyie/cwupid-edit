"""Records for RL pairs, which have no recorded edit (no GPU, no renderer, no Qwen weights).

The SFT capture (cpu_capture, lean_capture) compiles a pair's recorded edit program into a
teacher trace. An RL pair has no program: only the photo before the edit and the Lightroom
final. A rollout needs none of the trace. Before its first decision the trainer reads from a
record exactly four things (rl_train.Photos):

  pair_id            binds the record to its manifest row and to its visit (the request)
  view_png           the photo as the editor sees it (the canonical 512 view), a PNG
  input_ids          only the length of the image-token run and the dtype are used: the
                     editor's initial turn is rebuilt as photo + request text
  mm_token_type_ids  only its dtype

A PROGRAM-LESS RECORD holds those, built the way the SFT capture builds them, and nothing else:

  photo   cpu_capture._decode (the JPEG's sha256 is checked against the manifest row)
  view    policy_context_v2.context._view(photo, fit_shape(...)): the capture's own call
  grid    the pinned image processor on the view, META's min_pixels / max_pixels
  ids     retokenize.Prompt.ids(META role_prompt, META request, image tokens): the capture's
          stored format, the one retokenize.verify_stored_ids rebuilds for every SFT run

So for a pair that also has a compiled record, the program-less record carries the same
input_ids, image_grid_thw, mm_token_type_ids and view pixels (test_rl_capture checks this on
the SFT loader smoke's real pair with the pinned Qwen3.5 processor), and the trainer builds
the same initial turn and photo tensor from either. It is marked ``programless: True``.
Everything that needs the human edit (SFT training, RL's warmup, anchor, replay, probes and
injected edits, held-out evaluation) goes through batch.collate, which refuses such a record.

META.pkl is COPIED from the SFT records folder the editor was trained on (--meta): the RL
trainer builds the action decoder from it and loads the SFT weights into it, so it must be
that folder's, and it also supplies the role prompt, request and pixel limits used above.

Three commands. On this Mac, time-limited download links for the photos (local signing with
the storage profile; no credential goes to the box):

  python -m training.fast.rl_capture links --photos PILOT/photos.json --out links.json --hours 6

On the box, fetch the photos (each file's size and sha256 are checked) and compile:

  python -B training/fast/fetch_many.py --out SOURCES < links.json
  python -m training.fast.rl_capture compile --manifest PILOT/manifest.jsonl.gz --sources SOURCES \\
      --meta SFT_RECORDS/META.pkl --pin-dir pin --open-items OPEN_ITEMS --out RL_RECORDS \\
      --plan PILOT/PLAN.json --workers 30

RL_RECORDS is what ``rl_train --records`` reads, with PILOT/manifest.jsonl.gz as --manifest:
record i is row i. PILOT is the folder ``training.fast.rl_subset`` writes.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import time
import traceback
from pathlib import Path

KIND = 'programless-rl-record/1'
BLOCK = 2000          # rows per block: the unit of --blocks and of an upload shard (rl_shards)
# What a record carries of its manifest row (visits.RL_IDENTITY: an RL pair has no program hash).
IDENTITY = ('pair_id', 'family_id', 'before_sha256', 'final_sha256', 'source_record_sha256')
PLAN_NAME = 'VISIT_PLAN.json'
_STATE = {}


def identity_of(row):
    """Source identity of an RL manifest row."""
    identity = {k: row[k] for k in IDENTITY if row.get(k) is not None}
    for key in ('pair_id', 'before_sha256'):
        if key not in identity:
            raise ValueError('manifest row %r lacks %s' % (row.get('pair_id'), key))
    return identity


def programless_record(row, source_path, prompt, meta):
    """The program-less record of one pair from its original photo (see the module docstring).

    row: its manifest row (pair_id, before_sha256, ...). prompt: retokenize.Prompt on the pinned
    processor. meta: the SFT records' META.pkl (role_prompt, request, min_pixels, max_pixels).
    The open_items folder must be on sys.path (the capture's view code lives there).
    """
    import cv2
    import numpy as np
    from policy_context_v2.context import _view, fit_shape, CANONICAL_LONG_EDGE
    from .cpu_capture import _decode
    started = time.monotonic()
    source = _decode(source_path, row['before_sha256'])            # refuses a JPEG whose sha256 differs
    view, _ = _view(source, fit_shape(source.shape[:2], CANONICAL_LONG_EDGE))
    processor = prompt.processor.image_processor
    grid = processor(images=[view], min_pixels=meta['min_pixels'], max_pixels=meta['max_pixels'],
                     return_tensors='pt')['image_grid_thw']
    count = int(grid.prod()) // (processor.merge_size ** 2)       # cpu_capture._template_tokens
    ids = np.asarray(prompt.ids(meta['role_prompt'], meta['request'], count), np.int32)
    ok, png = cv2.imencode('.png', np.asarray(view)[:, :, ::-1])
    if not ok:
        raise ValueError('the view could not be encoded')
    return {'kind': KIND, 'programless': True, 'pair_id': row['pair_id'], 'source_identity': identity_of(row),
            'input_ids': ids, 'image_grid_thw': grid.numpy().astype(np.int32),
            'mm_token_type_ids': (ids == prompt.image_id).astype(np.int8), 'view_png': png.tobytes(),
            'capture': {'tool': 'rl_capture', 'seconds': time.monotonic() - started,
                        'tokens_source': 'retokenize.Prompt.ids'}}


def _init_worker(pin_dir, open_items, meta_path):
    import cv2
    import torch
    if str(open_items) not in sys.path:
        sys.path.insert(0, str(open_items))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.setUseOptimized(False)                 # as cpu_capture's workers: the same resize arithmetic
    from .retokenize import Prompt
    _STATE.update(prompt=Prompt(pin_dir), meta=pickle.loads(Path(meta_path).read_bytes()))


def _capture(task):
    index, raw_row, out_dir, sources = task
    row = json.loads(raw_row)
    target = Path(out_dir) / ('%06d.pkl' % index)
    try:
        record = programless_record(row, Path(sources) / (row['before_sha256'] + '.jpg'), _STATE['prompt'],
                                    _STATE['meta'])
        data = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
        tmp = target.with_suffix('.tmp')
        tmp.write_bytes(data)
        tmp.replace(target)
        return {'index': index, 'ok': True, 'seconds': record['capture']['seconds'],
                'identity': record['source_identity'], 'record_sha256': hashlib.sha256(data).hexdigest()}
    except Exception as error:
        return {'index': index, 'ok': False, 'pair_id': row.get('pair_id'),
                'error': ''.join(traceback.format_exception_only(error))[-800:],
                'where': repr(traceback.extract_tb(error.__traceback__)[-1:])[-400:]}


def compile_records(manifest, sources, meta, pin_dir, open_items, out, *, workers=1, limit=None, plan=None,
                    blocks=None):
    """Program-less records ``out/NNNNNN.pkl`` for the manifest's rows, record i <- row i, with
    META.pkl (copied), RECORD_INDEX.jsonl and CAPTURE_REPORT.json. Existing records are kept
    (a rerun continues). plan: the subset's PLAN.json, copied to out/VISIT_PLAN.json so the
    trainer knows these records are already in visit order. blocks: 'A:B', only the rows of
    blocks A to B-1 of BLOCK rows each (several boxes take disjoint ranges; rl_shards uploads the
    same blocks). Returns the report; a failed row is listed in it and the function raises after
    writing the report."""
    from .requests import file_sha256
    from .visits import INDEX_NAME
    manifest, out = Path(manifest), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(manifest, 'rb') as handle:
        rows = [line for line in handle]
    if limit:
        rows = rows[:limit]
    seen = {}
    for i, raw in enumerate(rows):
        pid = json.loads(raw)['pair_id']
        if pid in seen:
            raise ValueError('pair %r is in the manifest twice (rows %d and %d)' % (pid, seen[pid] + 1, i + 1))
        seen[pid] = i
    meta_bytes = Path(meta).read_bytes()
    stored = out / 'META.pkl'
    if stored.exists() and stored.read_bytes() != meta_bytes:
        raise ValueError('%s holds another META.pkl; these records belong to another editor' % out)
    stored.write_bytes(meta_bytes)
    if plan is not None:
        text = Path(plan).read_text()
        if json.loads(text).get('pairs') != len(rows) and not limit:
            raise ValueError('%s plans %s pairs; the manifest has %d rows'
                             % (plan, json.loads(text).get('pairs'), len(rows)))
        (out / PLAN_NAME).write_text(text)
    from .rl_finals import block_range
    chosen = block_range(blocks, -(-len(rows) // BLOCK))
    selected = range(chosen.start * BLOCK, min(chosen.stop * BLOCK, len(rows)))
    todo = [(i, rows[i], str(out), str(sources)) for i in selected if not (out / ('%06d.pkl' % i)).exists()]
    manifest_sha256 = file_sha256(manifest)
    report = {'tool': 'rl_capture', 'kind': KIND, 'manifest': str(manifest), 'manifest_sha256': manifest_sha256,
              'records': len(rows), 'blocks': [chosen.start, chosen.stop], 'selected': len(selected),
              'todo': len(todo), 'failures': [], 'workers': workers}
    started = time.monotonic()
    spent = 0.
    index_path = out / INDEX_NAME

    def results():
        if workers <= 1:
            _init_worker(pin_dir, open_items, meta)
            yield from map(_capture, todo)
            return
        with mp.get_context('spawn').Pool(workers, initializer=_init_worker,
                                          initargs=(str(pin_dir), str(open_items), str(meta))) as pool:
            yield from pool.imap_unordered(_capture, todo, chunksize=8)
    with open(index_path, 'a', encoding='utf-8') as index_file:
        for done, result in enumerate(results(), 1):
            if not result['ok']:
                report['failures'].append(result)
            else:
                spent += result['seconds']
                index_file.write(json.dumps({'file': '%06d.pkl' % result['index'], 'manifest_line': result['index'] + 1,
                                             'manifest_sha256': manifest_sha256, 'identity': result['identity'],
                                             'record_sha256': result['record_sha256']}) + '\n')
            if done % 500 == 0 or done == len(todo):
                index_file.flush()
                report.update(done=done, seconds=time.monotonic() - started,
                              worker_seconds_per_record=spent / max(1, done - len(report['failures'])))
                print(json.dumps({'done': done, 'of': len(todo), 'failures': len(report['failures']),
                                  'seconds': round(time.monotonic() - started, 1)}), flush=True)
    report.update(done=len(todo), seconds=time.monotonic() - started,
                  present=sum((out / ('%06d.pkl' % i)).exists() for i in selected))
    name = 'CAPTURE_REPORT.json' if blocks is None else 'CAPTURE_REPORT_%d_%d.json' % (chosen.start, chosen.stop)
    (out / name).write_text(json.dumps(report, indent=1))
    if report['failures'] or report['present'] != len(selected):
        raise RuntimeError('%d of %d records failed, e.g. %s' % (len(report['failures']), len(rows),
                                                                  json.dumps(report['failures'][:1])[:600]))
    return report


def write_links(photos, out, *, hours=6., client=None):
    """Not in the public release: run 1 signed time-limited read links to its photos in its private cloud
    storage here. Point --sources at a local folder of the photos instead."""
    raise NotImplementedError('write_links read run 1\'s private storage; it is not in the public release')


def block_photos(manifest, blocks, out):
    """photos.json of the rows of some blocks: {before_sha256: {key, bytes}}, for links that fetch only
    what one range of blocks compiles (a box that works block by block keeps only those photos)."""
    from .rl_finals import block_range
    with gzip.open(manifest, 'rt', encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    chosen = block_range(blocks, -(-len(rows) // BLOCK))
    photos = {}
    for row in rows[chosen.start * BLOCK:chosen.stop * BLOCK]:
        obj = row['r2']['before_jpg']
        if obj['sha256'] != row['before_sha256']:
            raise ValueError('row %r: r2.before_jpg is not the before image' % row['pair_id'])
        photos[obj['sha256']] = {'key': obj['key'], 'bytes': obj['bytes']}
    Path(out).write_text(json.dumps(photos))
    return {'out': str(out), 'blocks': [chosen.start, chosen.stop], 'photos': len(photos),
            'bytes': sum(p['bytes'] for p in photos.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    b = sub.add_parser('photos', help='photos.json of the rows of a range of blocks (this Mac)')
    b.add_argument('--manifest', type=Path, required=True)
    b.add_argument('--blocks', required=True, help='A:B')
    b.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('compile', help='program-less records for the rows of a manifest (the box)')
    c.add_argument('--manifest', type=Path, required=True, help='RL manifest rows to compile, record i <- row i '
                                                                '(rl_subset writes PILOT/manifest.jsonl.gz)')
    c.add_argument('--sources', type=Path, required=True, help='<before_sha256>.jpg files (fetch_many.py)')
    c.add_argument('--meta', type=Path, required=True, help='META.pkl of the SFT records the editor was trained on')
    c.add_argument('--pin-dir', type=Path, required=True)
    c.add_argument('--open-items', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--plan', type=Path, default=None, help='the subset\'s PLAN.json (copied in as VISIT_PLAN.json)')
    c.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    c.add_argument('--limit', type=int, default=None, help='only the first N rows (a check on a few pairs)')
    c.add_argument('--blocks', default=None, help='A:B: only blocks A..B-1 of %d rows (default: all)' % BLOCK)
    k = sub.add_parser('links', help='time-limited download links for the subset\'s photos (this Mac)')
    k.add_argument('--photos', type=Path, required=True, help='rl_subset\'s photos.json')
    k.add_argument('--out', type=Path, required=True)
    k.add_argument('--hours', type=float, default=6.)
    args = ap.parse_args()
    if args.command == 'photos':
        print(json.dumps(block_photos(args.manifest, args.blocks, args.out), indent=1))
        return
    if args.command == 'links':
        print(json.dumps(write_links(args.photos, args.out, hours=args.hours), indent=1))
        return
    report = compile_records(args.manifest, args.sources, args.meta, args.pin_dir, args.open_items, args.out,
                             workers=args.workers, limit=args.limit, plan=args.plan, blocks=args.blocks)
    print(json.dumps({k: report.get(k) for k in ('records', 'done', 'present', 'seconds',
                                                 'worker_seconds_per_record')}), flush=True)


if __name__ == '__main__':
    main()
