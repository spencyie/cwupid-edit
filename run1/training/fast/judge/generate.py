"""Render and measure every candidate of every pair (DESIGN.md 4.1). The box side of M1; needs numpy.

For one pair: build the pair's own request from the labeling session's measured label, plan the candidates
(candidates.plan), render each with our own renderer, save it as a JPEG beside the others (AWS only), and
measure its net change against the original in every place (vendor/measure.py). One JSON line per pair goes to
the output file: programs and numbers, no image. A restart skips pairs already written.

``run_pair`` takes the renderer as an object, so the CPU tests drive it with a synthetic renderer.

  python -B -m training.fast.judge.generate --manifest heldout.jsonl.gz --split heldout \
      --measurements MEASUREMENTS.jsonl.gz --config $B/prepared/SFT.json --open-items $OI \
      --sources $B/sources --out /data/cjudge --e4-requests requests_heldout_seed0.jsonl.gz
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

from . import candidates as cand
from . import label as lab
from .vendor import fact_sheet as fs
from .vendor import measured_sheet as ms

GENERATE_VERSION = 'gen-v0'
_W = {}


# ------------------------------------------------------------------------------------- measurement helpers
def luna_record(render, calls, row, session, small):
    """The labeling session's measurement record for one pair (its measure_box.task, without the file I/O):
    net change, one ablation per look / calibration / channel-curve kind, and each fact's own effect.
    Used when no record from their run is supplied."""
    zones = ms.region_zone_pairs(row)
    out = {'pair_id': row['pair_id'], 'ok': True, 'main': session.measure(None, zones), 'ablations': {}, 'isolated': {}}
    for kind, ablated in ms.ablation_programs(calls).items():
        try:
            out['ablations'][kind] = session.measure(small(render(ablated)))
        except Exception as error:
            out['ablations'][kind] = {'error': (type(error).__name__ + ': ' + str(error))[:200]}
    for fact_id, plan in ms.isolation_plans(row).items():
        scope = plan['scope']
        kind, ref = scope['type'], scope.get('ref')
        scopes, only = {'whole': (('whole',), None), 'zone': (('zones',), {'zones': [ref]}),
                        'band': (('bands',), {'bands': [ref]}), 'region': (('regions',), {'regions': [ref]})}[kind]
        pairs = [(ref, scope['zone'])] if kind == 'region' and scope.get('zone') else ()
        if kind == 'band' and ((out['main'].get('bands') or {}).get(ref) or {}).get('share', 0.0) < ms.BAND_MIN_SHARE:
            out['isolated'][fact_id] = {'skipped': 'band_below_3pct'}
            continue
        if kind == 'region':
            area = ((out['main'].get('regions') or {}).get(ref) or {}).get('area')
            if area is None or area < ms.REGION_MIN_AREA or area > ms.REGION_MAX_AREA:
                out['isolated'][fact_id] = {'skipped': 'region_not_measurable'}
                continue
        try:
            result = session.measure(small(render(plan['calls'])), pairs, scopes, only)
            for name in ('measure_version', 'space', 'shape'):
                result.pop(name, None)
            out['isolated'][fact_id] = result
        except Exception as error:
            out['isolated'][fact_id] = {'error': (type(error).__name__ + ': ' + str(error))[:200]}
    return out


def run_pair(row, record, env, *, siblings=(), donors=(), e4_request=None, space='srgb', extras='one', only_kinds=None):
    """Plan, render, save and measure one pair's candidates.

    env: render(calls) -> float RGB array in 0..1; check(calls) raises if invalid; masks(calls, shape) ->
    {region name: float mask}; save(name, image) -> stored path; small(image) -> image at measurement size.
    record: the labeling session's measurement record for this pair, or None to measure it here.
    extras: candidates.plan's (the enlarged P8 test uses 'all'); only_kinds: render only candidates of these kinds
    (the person's edit and the unedited photo are always kept).
    """
    import measure                                           # vendored; needs numpy
    pair = row['pair_id']
    human_calls = row['original_program']['calls']
    out = {'pair_id': pair, 'ok': False, 'generate_version': GENERATE_VERSION, 'space': space, 'candidates': []}
    try:
        before = env.render([])
        out['before_from'] = 'empty_program_render'
    except Exception as error:
        before = env.source()
        out['before_from'] = 'source_array (%s)' % (type(error).__name__ + ': ' + str(error))[:120]
    human = env.render(copy.deepcopy(human_calls)) if human_calls else before
    before_s, human_s = env.small(before), env.small(human)
    masks = env.masks(human_calls, before_s.shape[:2])
    session = measure.Session(before_s, human_s, space, masks)
    if session.size_mismatch:
        raise ValueError('render size differs from the original: %s' % (session.shapes,))
    human_prepared = session.A
    zones = ms.region_zone_pairs(row)
    if record is None:
        record = luna_record(lambda calls: env.render(copy.deepcopy(calls)), human_calls, row, session, env.small)
        out['record_from'] = 'measured_here'
        out['record'] = record
    else:
        out['record_from'] = 'supplied'
    label = ms.build_label_v1(row, record, seed=0)
    own, ctx = lab.own_request(label, human_calls)
    single = lab.single_group(ctx, own['clauses']) if own['items'] else None
    planned, aliases = cand.plan(row, own, single, env.check, siblings=siblings, donors=donors, extras=extras)
    if only_kinds:
        planned = [c for c in planned if c['kind'] in only_kinds or c['cid'] in ('human', 'source')]
    out.update(label={'role': label['role'], 'register': label['register'], 'text': label['text'],
                      'text_source': label['text_source'], 'eligible': label.get('eligible'),
                      'reproduces_text': own['meta'].get('reproduces_text')},
               aliases=aliases, single_clause=single, shape=[int(v) for v in before_s.shape[:2]])
    if e4_request is not None:
        try:
            from ..judge_e4 import contrasts
            plan = contrasts.plan_pair(row, e4_request, env.check)
            e4 = {k: plan[k] for k in ('excluded', 'role', 'register', 'request', 'flips', 'flipped_excluded',
                                       'flipped_partial') if k in plan}
            if 'items' in plan:
                e4['items'] = [{k: i[k] for k in ('id', 'text', 'families', 'attributes', 'scopes')} for i in plan['items']]
            flipped = (plan.get('programs') or {}).get('flipped')
            if flipped is not None:
                key = cand.canonical(flipped)
                match = next((c['cid'] for c in planned if cand.canonical(c['calls']) == key), None)
                if match is None:
                    planned.append({'cid': 'e4_flipped', 'kind': 'e4_flipped', 'calls': flipped, 'meta': {}})
                    match = 'e4_flipped'
                e4['flipped_cid'] = match
        except Exception as error:                           # the E4 plan never costs the pair its other candidates
            e4 = {'error': (type(error).__name__ + ': ' + str(error))[:300]}
        out['e4'] = e4
    for candidate in planned:
        entry = {'cid': candidate['cid'], 'kind': candidate['kind'], 'meta': candidate['meta']}
        if candidate['kind'] not in ('human', 'source', 'sibling', 'transplant'):
            entry['calls'] = candidate['calls']              # the others are a manifest row's own program
        try:
            if candidate['cid'] == 'human':
                image = human
            elif candidate['cid'] == 'source':
                image = before
            else:
                image = env.render(copy.deepcopy(candidate['calls']))
            image_s = env.small(image)
            if image_s.shape != before_s.shape:
                raise ValueError('render size %s differs from the original %s' % (image_s.shape, before_s.shape))
            session.A = human_prepared if candidate['cid'] == 'human' else measure.Prepared(image_s, space)
            entry['main'] = session.measure(None, zones)
            entry['sim'] = measure._Pair(session, human_prepared).cell(None).get('delta_e')
            entry['image'] = env.save(candidate['cid'], image)
            entry['status'] = 'rendered'
        except Exception as error:                           # reported, never replaced
            entry['status'] = 'failed: ' + (type(error).__name__ + ': ' + str(error))[:300]
        out['candidates'].append(entry)
    out['ok'] = True
    return out


# --------------------------------------------------------------------------------------------- box side
def _init(spec):
    import cv2
    import torch
    sys.path.insert(0, spec['open_items'])
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from ..judge_e4.render import build_renderer
    _W['renderer'], _W['schema'] = build_renderer(spec)
    _W['spec'] = spec


def _check(calls):
    """The engine's own final checks (schema, mask definitions, native normalize)."""
    from policy_masks_v3 import definitions
    from policy_tools_v4.validation import validate
    validate({'calls': copy.deepcopy(calls)}, _W['schema'])
    definitions(copy.deepcopy(calls))
    _W['renderer'].normalize(copy.deepcopy(calls))


class BoxEnv:
    def __init__(self, row, spec):
        import cv2
        import hashlib
        import numpy as np
        from .vendor.measure_box import icc_description
        self.np, self.cv2, self.spec, self.row = np, cv2, spec, row
        raw = (Path(spec['sources']) / (row['before_sha256'] + '.jpg')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['before_sha256']:
            raise ValueError('source JPEG bytes differ from manifest sha256')
        self.icc = icc_description(raw)
        self.space = 'display_p3' if self.icc == 'Display P3' else 'srgb'
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        source8 = self._resize(np.ascontiguousarray(bgr[:, :, ::-1]), spec['render_long_edge'])   # as the E4 contrast set
        self.work = source8.astype(np.float32) / np.float32(255)
        self.context = _W['renderer'].prepare(self.work, source_id='cjudge:' + row['pair_id'])
        stem = row['pair_id'].replace(':', '_')
        self.dir = Path(spec['out']) / 'images' / row['before_sha256'][:2]
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stem = stem
        self.check = _check

    def _resize(self, image, long_edge):
        h, w = image.shape[:2]
        scale = long_edge / max(h, w)
        if scale >= 1:
            return image
        return self.cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=self.cv2.INTER_AREA)

    def _float(self, image):
        np = self.np
        image = np.asarray(image)
        if image.dtype == np.uint8:
            return np.ascontiguousarray(image[..., :3]).astype(np.float32) / np.float32(255)
        return np.clip(np.nan_to_num(image[..., :3].astype(np.float32)), 0.0, 1.0)

    def render(self, calls):
        image, _ = self.context.render(calls)
        return self._float(image)

    def source(self):
        return self.work

    def small(self, image):
        return self._resize(image, self.spec['measure_long_edge'])

    def masks(self, calls, shape):
        from policy_masks_v3 import definitions, rasterize
        out = {}
        try:
            specs, _ = definitions(copy.deepcopy(calls))
            for name, mask_spec in specs.items():
                mask = rasterize(mask_spec, self.work.shape[:2], self.work)
                out[name] = self.cv2.resize(mask, (shape[1], shape[0]), interpolation=self.cv2.INTER_AREA) \
                    if mask.shape != tuple(shape) else mask
        except Exception as error:
            self.mask_error = (type(error).__name__ + ': ' + str(error))[:200]
        return out

    def save(self, cid, image):
        np = self.np
        rgb = (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        ok, data = self.cv2.imencode('.jpg', np.ascontiguousarray(rgb[:, :, ::-1]), [self.cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError('jpeg encode failed')
        path = self.dir / ('%s.%s.jpg' % (self.stem, cid))
        path.write_bytes(data.tobytes())
        return str(path.relative_to(self.spec['out']))


def task(payload):
    line, record_line, sibling_lines, donor_lines, e4_line = payload
    started = time.monotonic()
    row = json.loads(line)
    try:
        env = BoxEnv(row, _W['spec'])
        out = run_pair(row, json.loads(record_line) if record_line else None, env,
                       siblings=[json.loads(s) for s in sibling_lines], donors=[json.loads(s) for s in donor_lines],
                       e4_request=json.loads(e4_line) if e4_line else None, space=env.space,
                       extras=_W['spec'].get('extras', 'one'), only_kinds=_W['spec'].get('only_kinds'))
        out['icc'] = env.icc
        if getattr(env, 'mask_error', None):
            out['mask_error'] = env.mask_error
    except Exception as error:
        out = {'pair_id': row.get('pair_id'), 'ok': False,
               'error': ''.join(traceback.format_exception_only(type(error), error))[-500:].strip()}
    out['split'] = _W['spec']['split']
    out['seconds'] = round(time.monotonic() - started, 2)
    return json.dumps(out)


def _open(path):
    import gzip
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def main():
    import argparse
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--split', required=True, help='name written on every line (train or heldout)')
    ap.add_argument('--measurements', type=Path, default=None, help="the labeling session's MEASUREMENTS file")
    ap.add_argument('--e4-requests', type=Path, default=None, help='seed-0 program-derived requests: also plan the E4 flip')
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--sources', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--render-long-edge', type=int, default=1024)
    ap.add_argument('--measure-long-edge', type=int, default=768)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--extras', choices=('one', 'all'), default='one', help="candidates.plan's extras ('all': the enlarged P8 test)")
    ap.add_argument('--only-kinds', default=None, help='comma list: render only these candidate kinds (and the person\'s edit and the original)')
    a = ap.parse_args()
    from ..judge_e4.render import renderer_spec
    spec = renderer_spec(a.config, a.open_items)
    spec.update(sources=str(a.sources), out=str(a.out), split=a.split, render_long_edge=a.render_long_edge,
                measure_long_edge=a.measure_long_edge, extras=a.extras,
                only_kinds=sorted(a.only_kinds.split(',')) if a.only_kinds else None)
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / ('GENERATED_%s.jsonl' % a.split)
    done = set()
    if target.exists():
        for line in open(target):
            try:
                done.add(json.loads(line)['pair_id'])
            except (ValueError, KeyError):
                pass
    lines = [line for line in _open(a.manifest) if line.strip()]
    rows = [json.loads(line) for line in lines]
    by_pair = dict(zip((r['pair_id'] for r in rows), lines))
    near = cand.neighbours(rows)                              # siblings and donors come from this split only
    records = {}
    if a.measurements:
        wanted = set(by_pair)
        for line in _open(a.measurements):
            pair = json.loads(line).get('pair_id')
            if pair in wanted:
                records[pair] = line
    e4 = {}
    if a.e4_requests:
        for line in _open(a.e4_requests):
            e4[json.loads(line)['pair_id']] = line
    todo = [r for r in (rows[:a.limit] if a.limit else rows) if r['pair_id'] not in done]
    payloads = [(by_pair[r['pair_id']], records.get(r['pair_id']),
                 [by_pair[s['pair_id']] for s in near[r['pair_id']]['siblings']],
                 [by_pair[d['pair_id']] for d in near[r['pair_id']]['donors']], e4.get(r['pair_id'])) for r in todo]
    print(json.dumps({'rows': len(rows), 'already_done': len(done), 'todo': len(todo), 'workers': a.workers,
                      'with_record': sum(p[1] is not None for p in payloads)}), flush=True)
    failed, started = 0, time.monotonic()
    with open(target, 'a') as handle, mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(spec,)) as pool:
        for index, line in enumerate(pool.imap_unordered(task, payloads, chunksize=2)):
            handle.write(line + '\n')
            failed += '"ok": false' in line
            if (index + 1) % 200 == 0 or index + 1 == len(payloads):
                handle.flush()
                print(json.dumps({'done': index + 1, 'failed': failed, 'seconds': round(time.monotonic() - started, 1)}), flush=True)
    print(json.dumps({'finished': len(payloads), 'failed': failed, 'seconds': round(time.monotonic() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
