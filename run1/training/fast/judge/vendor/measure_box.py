"""measure_box.py - box side of fs-meas-v1: render with our own renderer and measure. AWS box only.

For every manifest row: decode the before JPEG as cpu_capture does (no colour management),
reduce it to the render size exactly as the E4 contrast set did, render the empty program
(before) and the original program (after) with the metered native renderer (built by
training/fast/judge_e4/render.py, as cpu_capture builds it), reduce both to the measurement
size, rasterize the program's own masks with the engine's policy_masks_v3.rasterize, and
measure (measure.py). Looks, calibration and per-channel curves get one extra render each
(the program without them), measured against the full render.

No image is written. One JSON line per pair goes to the output file (numbers only), appended
as it is produced, so a restart skips the pairs already done.

  python -B measure_box.py --manifest heldout.jsonl.gz train_subset.jsonl.gz \
      --config $B/prepared/SFT.json --open-items $OI --sources $B/sources --out MEASUREMENTS.jsonl
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
_W = {}


def icc_description(raw):
    """A short name for the JPEG's embedded ICC profile: 'Display P3', 'sRGB', 'none' or 'other'."""
    chunks, position = {}, 2
    while position + 4 <= len(raw) and raw[position] == 0xFF:
        marker = raw[position + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            position += 2
            continue
        length = int.from_bytes(raw[position + 2:position + 4], 'big')
        body = raw[position + 4:position + 2 + length]
        if marker == 0xE2 and body.startswith(b'ICC_PROFILE\0') and len(body) > 14:
            chunks[body[12]] = body[14:]
        if marker == 0xDA:
            break
        position += 2 + length
    if not chunks:
        return 'none'
    profile = b''.join(chunks[k] for k in sorted(chunks))
    for name in ('Display P3', 'sRGB'):
        if name.encode('ascii') in profile or name.encode('utf-16-be') in profile:
            return name
    return 'other'


def _init(spec):
    import cv2
    import torch
    sys.path.insert(0, spec['package'])
    sys.path.insert(0, spec['open_items'])
    sys.path.insert(0, HERE)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from training.fast.judge_e4.render import build_renderer
    _W['renderer'], _W['schema'] = build_renderer(spec)
    _W['spec'] = spec


def _float(image):
    import numpy as np
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image[..., :3]).astype(np.float32) / np.float32(255)
    return np.clip(np.nan_to_num(image[..., :3].astype(np.float32)), 0.0, 1.0)


def _resize_long(image, long_edge):
    import cv2
    h, w = image.shape[:2]
    scale = long_edge / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def task(line):
    import cv2
    import numpy as np
    import measure
    import measured_sheet
    from policy_masks_v3 import definitions, rasterize
    spec = _W['spec']
    row = json.loads(line)
    out = {'pair_id': row.get('pair_id'), 'ok': False, 'box_version': 'box-v3', 'measure_version': measure.MEASURE_VERSION}
    clock = {}
    started = time.monotonic()
    try:
        raw = (Path(spec['sources']) / (row['before_sha256'] + '.jpg')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['before_sha256']:
            raise ValueError('source JPEG bytes differ from manifest sha256')
        icc = icc_description(raw)
        space = 'display_p3' if icc == 'Display P3' else 'srgb'
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        source8 = _resize_long(np.ascontiguousarray(bgr[:, :, ::-1]), spec['render_long_edge'])   # as the E4 contrast set
        work = source8.astype(np.float32) / np.float32(255)
        clock['decode'] = time.monotonic() - started
        calls = row['original_program']['calls']
        context = _W['renderer'].prepare(work, source_id='meas:' + row['pair_id'])
        mark = time.monotonic()
        try:
            before, _ = context.render([])
            before, before_from = _float(before), 'empty_program_render'
        except Exception as error:                      # recorded; the decoded source stands in
            before, before_from = work, 'source_array (%s: %s)' % (type(error).__name__, str(error)[:120])
        after, _ = context.render(copy.deepcopy(calls))
        after = _float(after)
        clock['render'] = time.monotonic() - mark
        out.update(icc=icc, space=space, source_shape=list(bgr.shape[:2]), render_shape=list(work.shape[:2]),
                   before_from=before_from)
        # The renderer emits its own (smaller) size; compare its empty-program output with the source reduced to it.
        shrunk = work if before.shape == work.shape else cv2.resize(work, (before.shape[1], before.shape[0]), interpolation=cv2.INTER_AREA)
        gap = np.abs(before - shrunk)
        out['identity'] = {'max_abs': round(float(gap.max()), 5), 'mean_abs': round(float(gap.mean()), 6)}
        out['output_shape'] = list(before.shape[:2])
        small = lambda image: _resize_long(image, spec['measure_long_edge'])
        before_s, after_s = small(before), small(after)
        masks = {}
        mark = time.monotonic()
        try:
            specs, _ = definitions(copy.deepcopy(calls))
            for name, mask_spec in specs.items():
                mask = rasterize(mask_spec, work.shape[:2], work)
                masks[name] = cv2.resize(mask, (before_s.shape[1], before_s.shape[0]), interpolation=cv2.INTER_AREA) \
                    if mask.shape != before_s.shape[:2] else mask
        except Exception as error:
            out['mask_error'] = (type(error).__name__ + ': ' + str(error))[:200]
        clock['masks'] = time.monotonic() - mark
        mark = time.monotonic()
        zones = measured_sheet.region_zone_pairs(row)
        session = measure.Session(before_s, after_s, space, masks)
        out['main'] = session.measure(None, zones)
        clock['measure'] = time.monotonic() - mark
        out['ablations'] = {}
        mark = time.monotonic()
        for kind, ablated in measured_sheet.ablation_programs(calls).items():
            try:
                image, _ = context.render(copy.deepcopy(ablated))
                out['ablations'][kind] = session.measure(small(_float(image)))
            except Exception as error:
                out['ablations'][kind] = {'error': (type(error).__name__ + ': ' + str(error))[:200]}
        clock['ablations'] = time.monotonic() - mark
        # Each fact's own effect: the program without that fact's settings, measured against the full render.
        out['isolated'] = {}
        mark = time.monotonic()
        for fact_id, plan in measured_sheet.isolation_plans(row).items():
            scope = plan['scope']
            kind, ref = scope['type'], scope.get('ref')
            scopes, only = {'whole': (('whole',), None), 'zone': (('zones',), {'zones': [ref]}),
                            'band': (('bands',), {'bands': [ref]}), 'region': (('regions',), {'regions': [ref]})}[kind]
            pairs = [(ref, scope['zone'])] if kind == 'region' and scope.get('zone') else ()
            # A cell the sheet will not read (hue band under 3% of the frame, region under 1% or over 99%) needs no render.
            if kind == 'band' and ((out['main'].get('bands') or {}).get(ref) or {}).get('share', 0.0) < measured_sheet.BAND_MIN_SHARE:
                out['isolated'][fact_id] = {'skipped': 'band_below_3pct'}
                continue
            if kind == 'region':
                area = ((out['main'].get('regions') or {}).get(ref) or {}).get('area')
                if area is None or area < measured_sheet.REGION_MIN_AREA or area > measured_sheet.REGION_MAX_AREA:
                    out['isolated'][fact_id] = {'skipped': 'region_not_measurable'}
                    continue
            try:
                image, _ = context.render(copy.deepcopy(plan['calls']))
                result = session.measure(small(_float(image)), pairs, scopes, only)
                for name in ('measure_version', 'space', 'shape'):
                    result.pop(name, None)
                out['isolated'][fact_id] = result
            except Exception as error:
                out['isolated'][fact_id] = {'error': (type(error).__name__ + ': ' + str(error))[:200]}
        clock['isolated'] = time.monotonic() - mark
        out['ok'] = True
    except Exception as error:
        out['error'] = ''.join(traceback.format_exception_only(type(error), error))[-400:].strip()
    clock['total'] = time.monotonic() - started
    out['seconds'] = {k: round(v, 3) for k, v in clock.items()}
    return json.dumps(out)


def main():
    import argparse
    import gzip
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, nargs='+', required=True)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--sources', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--render-long-edge', type=int, default=1024)
    ap.add_argument('--measure-long-edge', type=int, default=768)
    ap.add_argument('--limit', type=int, default=None, help='first N rows of each manifest')
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())                      # run from the training package root
    from training.fast.judge_e4.render import renderer_spec
    spec = renderer_spec(a.config, a.open_items)
    spec.update(package=os.getcwd(), sources=str(a.sources), render_long_edge=a.render_long_edge, measure_long_edge=a.measure_long_edge)
    done = set()
    if a.out.exists():
        for line in open(a.out):
            try:
                done.add(json.loads(line)['pair_id'])
            except (ValueError, KeyError):
                pass
    rows = []
    for manifest in a.manifest:
        lines = [line for line in gzip.open(manifest, 'rt') if line.strip()]
        rows += lines[:a.limit] if a.limit else lines
    todo = [line for line in rows if json.loads(line)['pair_id'] not in done]
    print(json.dumps({'rows': len(rows), 'already_done': len(rows) - len(todo), 'workers': a.workers}), flush=True)
    failed, started = 0, time.monotonic()
    with open(a.out, 'a') as handle, mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(spec,)) as pool:
        for index, record in enumerate(pool.imap_unordered(task, todo, chunksize=4)):
            handle.write(record + '\n')
            failed += '"ok": false' in record
            if (index + 1) % 200 == 0 or index + 1 == len(todo):
                handle.flush()
                print(json.dumps({'done': index + 1, 'failed': failed, 'seconds': round(time.monotonic() - started, 1)}), flush=True)
    print(json.dumps({'finished': len(todo), 'failed': failed, 'seconds': round(time.monotonic() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
