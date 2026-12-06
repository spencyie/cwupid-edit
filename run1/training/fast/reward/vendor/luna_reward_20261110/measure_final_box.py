"""measure_final_box.py - box side of fs-final-v1: measure the original against the human final. AWS box only.

For every manifest row: read the before JPEG and the final JPEG, check their hashes, read each
file's embedded colour profile from its bytes, decode both without EXIF rotation, bring both to
the same size (the before reduced to 512 px on the long edge, the final to that same frame),
and measure (measure.py; each image in its own colour space). No renderer, no program, no
isolated render. No image is written: one JSON line of numbers per pair, appended as produced,
so a restart skips the pairs already done.

A pair whose two files differ in shape by more than 1% of the aspect ratio is not measured: it
is recorded as a geometry change (a crop or a rotation), which the labeling design flags and
never describes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ASPECT_TOLERANCE = 0.01          # PLACEHOLDER
_SPEC = {}


def icc_description(raw):
    """'Display P3', 'sRGB', 'none', or 'other' for the JPEG's embedded ICC profile (read from the bytes)."""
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


SPACE = {'Display P3': 'display_p3', 'sRGB': 'srgb', 'none': 'srgb'}       # no profile is read as sRGB


def _init(spec):
    import cv2
    cv2.setNumThreads(1)
    _SPEC.update(spec)


def measure_files(raw_before, raw_final, long_edge=512):
    """The measurement record fields for two JPEG byte strings (no hashing, no manifest)."""
    import cv2
    import numpy as np
    import measure
    out = {}
    icc_b, icc_f = icc_description(raw_before), icc_description(raw_final)
    out.update(before_icc=icc_b, after_icc=icc_f, before_space=SPACE.get(icc_b), after_space=SPACE.get(icc_f))
    if icc_b not in SPACE or icc_f not in SPACE:
        raise ValueError('unsupported colour profile (before %s, final %s)' % (icc_b, icc_f))
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    before = cv2.imdecode(np.frombuffer(raw_before, np.uint8), flags)
    final = cv2.imdecode(np.frombuffer(raw_final, np.uint8), flags)
    if before is None or final is None:
        raise ValueError('JPEG did not decode')
    out.update(before_shape=list(before.shape[:2]), after_shape=list(final.shape[:2]))
    aspect_b, aspect_f = before.shape[1] / before.shape[0], final.shape[1] / final.shape[0]
    out['aspect_gap'] = round(abs(aspect_b - aspect_f) / aspect_b, 5)
    if out['aspect_gap'] > ASPECT_TOLERANCE:
        out['geometry_changed'] = True
        return out
    h, w = before.shape[:2]
    scale = min(1.0, long_edge / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    shrink = lambda image: image if (image.shape[1], image.shape[0]) == size else cv2.resize(
        image, size, interpolation=cv2.INTER_AREA if image.shape[1] >= size[0] else cv2.INTER_LINEAR)
    to_float = lambda image: np.ascontiguousarray(shrink(image)[:, :, ::-1]).astype(np.float32) / np.float32(255)
    session = measure.Session(to_float(before), to_float(final), out['before_space'], None, out['after_space'])
    out['main'] = session.measure(None, (), ('whole', 'zones', 'bands'))
    out['ok'] = True
    return out


def task(line):
    row = json.loads(line)
    out = {'pair_id': row.get('pair_id'), 'ok': False, 'box_version': 'final-box-v1'}
    started = time.monotonic()
    try:
        before, final = row['r2']['before_jpg'], row['r2']['final_jpg']
        out['identical_files'] = before['sha256'] == final['sha256']
        raws = []
        for item in (before, final):
            raw = (Path(_SPEC['sources']) / (item['sha256'] + '.jpg')).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError('JPEG bytes differ from the manifest sha256')
            raws.append(raw)
        geometry = row.get('endpoint_geometry') or {}
        orientations = [(geometry.get(k) or {}).get('exif_orientation') for k in ('before', 'final')]
        out['exif_orientation'] = orientations
        out.update(measure_files(raws[0], raws[1], _SPEC['long_edge']))
        if orientations[0] != orientations[1]:
            out['orientation_differs'] = True
    except Exception as error:
        out['ok'] = False
        out['error'] = ''.join(traceback.format_exception_only(type(error), error))[-300:].strip()
    out['seconds'] = round(time.monotonic() - started, 3)
    return json.dumps(out)


def main():
    import argparse
    import gzip
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, nargs='+', required=True)
    ap.add_argument('--sources', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--long-edge', type=int, default=512)
    ap.add_argument('--limit', type=int, default=None, help='first N rows of each manifest')
    a = ap.parse_args()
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
    spec = {'sources': str(a.sources), 'long_edge': a.long_edge}
    with open(a.out, 'a') as handle, mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(spec,)) as pool:
        for index, record in enumerate(pool.imap_unordered(task, todo, chunksize=8)):
            handle.write(record + '\n')
            failed += '"ok": false' in record
            if (index + 1) % 1000 == 0 or index + 1 == len(todo):
                handle.flush()
                print(json.dumps({'done': index + 1, 'not_measured': failed, 'seconds': round(time.monotonic() - started, 1)}), flush=True)
    print(json.dumps({'finished': len(todo), 'not_measured': failed, 'seconds': round(time.monotonic() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
