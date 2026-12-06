"""Exactness and bounded throughput checks; no fitting or image selection."""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import jpath_fast
from action_units_v2 import digest
from training_renderer_io import decode_srgb
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from algorithmic_tools_20261022.masked_export_v3.layers import project_contribution as reference
from policy_guarded_v8 import GuardedNativeRenderer
from . import select


def timed(function):
    start = time.perf_counter(); value = function()
    return value, time.perf_counter()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--cfg', type=Path, required=True); parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--source', type=Path, action='append', required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(); cv2.setNumThreads(1)
    os.environ['PT_PROJECTION_LIBRARY'] = str(args.library.resolve())
    fused, acceleration = select(); rng = np.random.default_rng(601)
    rows = []
    for H, W, h, w, kind in [(73, 119, 17, 29, 'none'), (200, 219, 64, 65, 'fractional'),
                              (1420, 1893, 384, 512, 'fractional')]:
        source = rng.uniform(.03, .97, (H, W, 3)).astype(np.float32)
        initial = np.clip(source+.035*np.sin(np.arange(W, dtype=np.float32)[None, :, None]/50), 0, 1)
        mask = None if kind == 'none' else rng.uniform(0, 1, (H, W)).astype(np.float32)
        if mask is not None: mask[:, :W//7] = 0; mask[:, W//7:W//5] = 1
        delta = rng.uniform(-.05, .05, (h, w, 3)).astype(np.float32)
        base_times = []; fast_times = []
        for _ in range(3):
            (a, ar), seconds = timed(lambda: reference(source, initial, delta, mask, (h, w))); base_times.append(seconds)
            (b, br), seconds = timed(lambda: fused(source, initial, delta, mask, (h, w))); fast_times.append(seconds)
            assert np.array_equal(a, b) and ar['trace'] == br['trace']
            if mask is not None: assert np.array_equal(b[mask == 0], source[mask == 0])
        row = {'shape': [H, W], 'mask': kind, 'pixel_exact': True, 'projection_trace_exact': True,
               'reference_seconds_median3': float(np.median(base_times)), 'fused_seconds_median3': float(np.median(fast_times)),
               'speedup': float(np.median(base_times)/np.median(fast_times))}
        rows.append(row); print(json.dumps(row), flush=True)
    F = jpath_fast.Fast(args.cfg, args.models)
    program = [{'op': 'mask', 'params': {'name': 'right', 'spec': {'kind': 'linear', 'zero': [.3, 0], 'full': [.8, 0]}}},
        {'op': 'exposure', 'params': {'Exposure2012': .15}},
        {'op': 'curves', 'params': {'curves': {'ToneCurvePV2012': [[0, 0], [64, 58], [128, 128], [192, 198], [255, 255]]}}},
        {'op': 'exposure', 'params': {'Exposure2012': -.12, 'target': 'right'}},
        {'op': 'clarity', 'params': {'amount': .12, 'target': 'right'}},
        {'op': 'grain', 'params': {'GrainAmount': 10, 'GrainSeed': 7, 'target': 'right'}}]
    photos = []
    for source_path in args.source:
        source = decode_srgb(source_path); contexts = []; runtimes = []
        for backend in ['reference', 'fused']:
            if backend == 'reference': os.environ.pop('PT_PROJECTION_LIBRARY', None)
            else: os.environ['PT_PROJECTION_LIBRARY'] = str(args.library.resolve())
            r = GuardedNativeRenderer(F); context = r.prepare(source, source_id=str(source_path))
            context.render(program)  # Warm canonical caches; every timing below performs the native export.
            times = []
            for _ in range(3):
                context._native_last = None
                (output, receipt), seconds = timed(lambda: context.render(program, export=True)); times.append(seconds)
            (cached, cached_receipt), hit_time = timed(lambda: context.render(program, export=True))
            assert np.array_equal(output, cached) and receipt == cached_receipt
            # Both pixel and nested receipt buffers returned to a caller must
            # be independent of the single cached native result.
            cached[:] = 0; cached_receipt['model_calls'].clear()
            replay, rr = context.render(program, export=True)
            assert np.array_equal(output, replay) and receipt == rr
            original_hash = pixel_sha256(output)
            changed = copy.deepcopy(program); changed[1]['params']['Exposure2012'] = .3
            changed_output, _ = context.render(changed, export=True)
            assert pixel_sha256(changed_output) != original_hash
            restored, _ = context.render(program, export=True)
            assert np.array_equal(output, restored)
            # A geometry change cannot reuse the prior native frame.
            warped = [{'op': 'warp', 'params': {'quad': [[.03, .03], [.97, .03], [.97, .97], [.03, .97]]}}]+program
            context.render(warped)
            assert context._native_last is None
            context.render(program, export=True)
            context.identity['cache_test_mutation'] = True
            try: context.render(program, export=True)
            except ValueError: pass
            else: raise AssertionError('cache bypassed changed executor binding')
            runtimes.append({'backend': backend, 'export_seconds_median3': float(np.median(times)),
                'identical_export_cache_seconds': hit_time, 'identical_export_cache_speedup': float(np.median(times)/hit_time),
                'output_sha256': original_hash, 'pixel_and_receipt_copies_independent': True,
                'changed_program_and_geometry_invalidate_cache': True, 'changed_identity_refused': True})
            contexts.append((output, receipt))
        assert np.array_equal(contexts[0][0], contexts[1][0])
        row = {'source_path': str(source_path), 'source_sha256': pixel_sha256(source), 'shape': list(source.shape),
               'pixel_exact': True, 'reference_and_fused': runtimes,
               'native_export_speedup': runtimes[0]['export_seconds_median3']/runtimes[1]['export_seconds_median3']}
        photos.append(row); print(json.dumps(row), flush=True)
    result = {'schema': 'guarded-projection-speed-check/1', 'passed': True,
              'scope': 'three deterministic projector cases and two fixed source photographs; no quality fit',
              'acceleration': acceleration, 'projection': rows, 'photos': photos,
              'program': program, 'program_sha256': digest(program), 'training_launched': False}
    args.report.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__': main()
