"""512-pixel copies of the Lightroom finals, the reward's comparison images, named by final_sha256.

RL pairs have no recorded edit; the reward compares a render with the person's exported final.
The render pool's reward worker (training/fast/reward/pool_reward.py on the reward branch) reads
``<final_sha256>.png``: 8-bit RGB, the final's own colour profile embedded, any size (it resizes to
the render's size with cv2.INTER_AREA). This tool writes exactly that, at the render's size, so the
worker's resize is a no-op:

  decode   cpu_capture._decode's call: the JPEG's sha256 checked against final_sha256, then
           cv2.imdecode(IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION), RGB float32 / 255. No colour
           conversion: the stored pixel values, as the pool decodes a source photo
  size     the renderer's output size for the pair's photo: fit_shape(before shape, 512) (the
           renderer resizes every source to a long edge of 512, up or down; measured 25 Nov). The
           before photo's height and width come from the manifest row when it has them; otherwise
           the final's own shape is used (before and final have the same size in 130,515 of the
           130,517 rows that record both, and the same aspect ratio within 1% in all of them)
  resize   cv2.resize(..., INTER_AREA) from the full-size final
  store    PNG, lossless: np.clip(np.round(x * 255)), the embedded ICC profile kept (Display P3 on
           every final seen). PNG and not JPEG: the reward measures small distances (CIEDE2000, FLIP,
           LPIPS) between a render and this image, and JPEG's own error would sit in every distance,
           the person's own edit included. 8-bit rounding (at most 0.5/255) is the only change from
           resizing on the fly; it is also what the reward's own prepare_final does.

Measured on 40 real finals (this Mac, one core): 0.056 s per final, 326 KB per PNG (max 511 KB),
stored JPEGs 3.2 MB at 3.6 MP. A 512 JPEG at quality 95 would be 97 KB.

    # this Mac: the finals of a pair list, and time-limited download links
    python -m training.fast.rl_finals plan --manifest rl_train.jsonl.gz --pairs PILOT/pairs.jsonl --out finals.json
    python -m training.fast.rl_capture links --photos finals.json --out final-links.json --hours 12
    # box: resumable, by blocks of 2,000 finals (several boxes take disjoint --blocks)
    python -m training.fast.rl_finals make --finals finals.json --links final-links.json --out FINALS \\
        --workers 64 [--blocks 0:40]

Each finished file gets a line in FINALS/INDEX.jsonl (final, PNG bytes and sha256, shape, where the
shape came from). ``rl_shards`` packs blocks into tars and uploads them through time-limited links.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import time
import traceback
import urllib.request
from pathlib import Path

SCHEMA = 'rl-final-copies/1'
INDEX = 'INDEX.jsonl'
BLOCK = 2000              # finals per block: the unit of --blocks and of an upload shard (rl_shards)
LONG_EDGE = 512           # algorithmic_tools_20261022.resolution_v2.context.CANONICAL_LONG_EDGE


def fit_shape(shape, long_edge=LONG_EDGE):
    """resolution_v2.context.fit_shape (the renderer's working size), copied so the box needs no open_items."""
    height, width = map(int, shape)
    ratio = int(long_edge) / max(height, width)
    return max(1, round(height * ratio)), max(1, round(width * ratio))


def plan(manifest, out, *, pairs=None):
    """finals.json: {final_sha256: {key, bytes, render: [h, w] or None, pairs: n}} in first-seen order.

    pairs: rl_subset's pairs.jsonl (or a text file of pair ids); None takes every manifest row."""
    wanted = None
    if pairs is not None:
        wanted = set()
        with open(pairs, 'rb') as handle:
            for line in handle:
                line = line.strip()
                if line:
                    wanted.add(json.loads(line)['pair_id'] if line.startswith(b'{') else line.decode())
    finals, found = {}, set()
    with gzip.open(manifest, 'rt', encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if wanted is not None and row['pair_id'] not in wanted:
                continue
            found.add(row['pair_id'])
            obj, before = row['r2']['final_jpg'], row['r2']['before_jpg']
            if obj['sha256'] != row['final_sha256']:
                raise ValueError('row %r: r2.final_jpg is not the final' % row['pair_id'])
            render = fit_shape((before['height'], before['width'])) if 'height' in before else None
            entry = finals.get(row['final_sha256'])
            if entry is None:
                finals[row['final_sha256']] = {'key': obj['key'], 'bytes': obj['bytes'], 'render': render, 'pairs': 1}
            else:
                entry['pairs'] += 1
                if render is not None and entry['render'] not in (None, render):
                    raise ValueError('final %s is the final of photos of different sizes' % row['final_sha256'])
                entry['render'] = entry['render'] or render
    if wanted is not None and found != wanted:
        missing = sorted(wanted - found)
        raise ValueError('%d listed pairs are not in %s, e.g. %s' % (len(missing), manifest, missing[:3]))
    Path(out).write_text(json.dumps(finals))
    return {'out': str(out), 'finals': len(finals), 'pairs': sum(f['pairs'] for f in finals.values()),
            'bytes': sum(f['bytes'] for f in finals.values()),
            'render_size_from_manifest': sum(f['render'] is not None for f in finals.values()),
            'blocks': -(-len(finals) // BLOCK)}


def copy_final(raw, final_sha256, render=None):
    """(PNG bytes, info) of one stored final (its JPEG bytes)."""
    import cv2
    import numpy as np
    from PIL import Image
    if hashlib.sha256(raw).hexdigest() != final_sha256:
        raise ValueError('final JPEG bytes differ from final_sha256')
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError('cannot decode the final')
    pixels = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.float32) / np.float32(255)
    shape = tuple(render) if render is not None else fit_shape(pixels.shape[:2])
    if tuple(pixels.shape[:2]) != shape:
        pixels = cv2.resize(pixels, (int(shape[1]), int(shape[0])), interpolation=cv2.INTER_AREA)
    with Image.open(io.BytesIO(raw)) as opened:
        icc = opened.info.get('icc_profile')
    buffer = io.BytesIO()
    Image.fromarray(np.clip(np.round(pixels * 255), 0, 255).astype(np.uint8)).save(buffer, 'PNG', icc_profile=icc)
    data = buffer.getvalue()
    return data, {'shape': list(shape), 'shape_from': 'before (manifest)' if render is not None else 'final itself',
                  'icc_bytes': len(icc or b''), 'png_bytes': len(data), 'png_sha256': hashlib.sha256(data).hexdigest()}


def _fetch(url, size, attempts=4):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                body = response.read(size + 1)
            if len(body) == size:
                return body
            raise OSError('got %d bytes, expected %d' % (len(body), size))
        except Exception as error:           # noqa: BLE001 - retried, then reported
            if attempt == attempts - 1:
                raise OSError('download failed %d times: %s' % (attempts, str(error)[:200])) from None
            time.sleep(2 * (attempt + 1))


def _one(task):
    sha, entry, link, out = task
    target = Path(out) / (sha + '.png')
    started = time.monotonic()
    try:
        if link is None:
            raise ValueError('no download link for this final')
        data, info = copy_final(_fetch(link['url'], link['bytes']), sha, entry.get('render'))
        tmp = target.with_name('.%s.tmp' % target.name)
        tmp.write_bytes(data)
        os.replace(tmp, target)
        return {'ok': True, 'final_sha256': sha, **info, 'seconds': round(time.monotonic() - started, 3)}
    except Exception as error:                # noqa: BLE001 - the report lists it
        return {'ok': False, 'final_sha256': sha, 'error': ''.join(traceback.format_exception_only(error))[-500:]}


def block_range(text, blocks):
    """'A:B' -> range of block numbers (B open; either side may be empty)."""
    if text is None:
        return range(blocks)
    start, _, end = text.partition(':')
    start, end = int(start or 0), int(end or blocks)
    if not 0 <= start < end <= blocks:
        raise ValueError('--blocks %s is outside 0:%d' % (text, blocks))
    return range(start, end)


def make(finals, links, out, *, blocks=None, workers=8, log=print):
    """Write the PNG copies of the finals in ``blocks`` (BLOCK finals each, in finals.json order).
    Resumable: a final already in INDEX.jsonl with its file present is skipped. Raises after the
    report if any final failed."""
    from concurrent.futures import ProcessPoolExecutor
    finals = json.loads(Path(finals).read_text()) if not isinstance(finals, dict) else finals
    links = json.loads(Path(links).read_text()) if not isinstance(links, dict) else links
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    order = list(finals)
    chosen = block_range(blocks, -(-len(order) // BLOCK))
    names = [sha for b in chosen for sha in order[b * BLOCK:(b + 1) * BLOCK]]
    done = set()
    if (out / INDEX).exists():
        for line in (out / INDEX).read_text().splitlines():
            row = json.loads(line)
            if (out / (row['final_sha256'] + '.png')).exists():
                done.add(row['final_sha256'])
    todo = [(sha, finals[sha], links.get(sha), str(out)) for sha in names if sha not in done]
    report = {'schema': SCHEMA, 'finals': len(names), 'blocks': [chosen.start, chosen.stop], 'already': len(names) - len(todo),
              'todo': len(todo), 'failures': [], 'workers': workers}
    started, spent = time.monotonic(), 0.
    with open(out / INDEX, 'a', encoding='utf-8') as index, ProcessPoolExecutor(workers) as pool:
        for k, result in enumerate(pool.map(_one, todo, chunksize=4), 1):
            if result.pop('ok'):
                spent += result['seconds']
                index.write(json.dumps(result) + '\n')
            else:
                report['failures'].append(result)
            if k % 1000 == 0 or k == len(todo):
                index.flush()
                report.update(done=k, seconds=round(time.monotonic() - started, 1))
                log(json.dumps({'done': k, 'of': len(todo), 'failures': len(report['failures']),
                                'seconds': report['seconds']}))
    report.update(done=len(todo), seconds=round(time.monotonic() - started, 1),
                  worker_seconds_per_final=spent / max(1, len(todo) - len(report['failures'])))
    (out / ('REPORT_%d_%d.json' % (chosen.start, chosen.stop))).write_text(json.dumps(report, indent=1))
    if report['failures']:
        raise RuntimeError('%d of %d finals failed, e.g. %s' % (len(report['failures']), len(todo),
                                                                json.dumps(report['failures'][:1])[:500]))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan', help='finals.json for a manifest (this Mac)')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--pairs', type=Path, default=None, help='rl_subset pairs.jsonl or pair ids; default: every row')
    p.add_argument('--out', type=Path, required=True)
    m = sub.add_parser('make', help='download, check and copy the finals (the box)')
    m.add_argument('--finals', type=Path, required=True)
    m.add_argument('--links', required=True, help='rl_capture links output for finals.json, or - for stdin')
    m.add_argument('--out', type=Path, required=True)
    m.add_argument('--blocks', default=None, help='A:B, blocks of %d finals (default: all)' % BLOCK)
    m.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) * 2))
    args = ap.parse_args(argv)
    if args.command == 'plan':
        print(json.dumps(plan(args.manifest, args.out, pairs=args.pairs), indent=1))
        return 0
    links = json.load(sys.stdin) if args.links == '-' else json.loads(Path(args.links).read_text())
    report = make(json.loads(args.finals.read_text()), links, args.out, blocks=args.blocks, workers=args.workers)
    print(json.dumps({k: report[k] for k in ('finals', 'blocks', 'already', 'todo', 'seconds', 'worker_seconds_per_final')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
