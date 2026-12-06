"""CPU-only one-time compilation of originals for the fast trainer (no GPU, no Qwen).

Teacher forcing makes every stage's queries, prefixes, laws, targets and V
rasters independent of decoder outputs, so the ORIGINAL engine
(policy_joint_editor_v1.controller.run_joint_editor) is driven here with a
tiny random decoder and an all-zero memory bank. The real native renderer
supplies V rasters, and the real compact Qwen context supplies the exact
editor token ids. Each worker process owns one metered renderer, context and
tiny decoder; run one worker per core on a large CPU instance.

Validated by comparing its records field-for-field with gpu_parity's records,
which come from the original strict GPU path on the same originals.

  python -m training.fast.cpu_capture --config prepared/SFT.json \
      --manifest workloads/x.jsonl.gz --out DIR --workers 190
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time
import traceback
from pathlib import Path

_STATE = {}


def _resolve(value, base):
    path = Path(value)
    return path if path.is_absolute() else (base / path)


def _init_worker(config_path, records_per_worker, open_items):
    import cv2
    import torch
    sys.path.insert(0, str(open_items))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.setUseOptimized(False)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision('highest')
    from action_units_v2 import digest
    from policy_context_compact_v1 import CompactQwen35Context
    from policy_decoder_numeric_v1 import DecoderNumericalProfile
    from policy_decoder_v1 import SharedDecoder
    from policy_joint_observed_editor_v1 import ObservedJointProfile
    from policy_look_program_events_v1.resources import inventory_looks, verify_inventory
    from policy_native_render_budget_v1 import budget as native
    import policy_render_meter_v2 as capacity
    import jpath_fast
    config = json.loads(Path(config_path).read_text())
    base = Path(config_path).parent
    resources_path = _resolve(config['resource_controls'], base)
    resources = json.loads(resources_path.read_text())
    look_directory = _resolve(resources['look_directory'], resources_path.parent)
    census = tuple(_resolve(p, resources_path.parent) for p in resources['census_paths'])
    inventory = inventory_looks(look_directory, census, max_table_bytes=64 * 2 ** 20)
    verify_inventory(inventory)
    schema = json.loads(_resolve(config['tool_contract'], base).read_text())['model_tool']['input_schema']
    calls = 8 * records_per_worker + 64
    work = Path(tempfile.mkdtemp(prefix='capture_%d_' % os.getpid()))
    renderer, meter = native.metered_renderer(
        work / 'NATIVE_CAPACITY.sqlite',
        jpath_fast.Fast(_resolve(config['native_config'], base), _resolve(config['native_models'], base)),
        run_id=str(work), max_calls=calls, deadline_unix=int(time.time() + 7 * 24 * 3600),
        meter_limits=capacity.MeterLimits(16, 2 * calls, calls, 4096, 2 ** 26, 2 * calls + 64, 2 ** 31, 1000),
        budget_limits=native.NativeBudgetLimits(2 ** 20, 2 ** 25, calls, 4 * calls, calls, 1),
        look_catalog=inventory['catalog'], native_colour_model_dir=_resolve(config['native_colour_models'], base))
    profile = ObservedJointProfile(schema, look_inventory=inventory, renderer_identity=renderer.identity)
    context_config = json.loads(_resolve(config['context_config'], base).read_text())
    context = CompactQwen35Context(_resolve(config['pin_dir'], base), config['pin_receipt_sha256'],
                                   state_limits=context_config['context_state_limits'],
                                   role_prompts=dict(config['role_prompts']), context_limit=4096,
                                   min_pixels=config['min_pixels'], max_pixels=config['max_pixels'],
                                   assessor_generation_tokens=4)
    torch.manual_seed(0)
    decoder = SharedDecoder(profile.config(schema, memory_width=8, memory_layers=(0, 16, 32), width=8, layers=1,
                                           attention_heads=1, feedforward_width=8)).float().eval()
    _STATE.update(config=config, base=base, schema=schema, renderer=renderer, meter=meter, profile=profile,
                  context=context, decoder=decoder, numerical=DecoderNumericalProfile(mha_fastpath_enabled=False),
                  work=work, digest=digest, request=dict(config['request']))


VERIFY_TOKENS = 3   # real context preparations per worker before the template is trusted


def _make_template(tokens, context):
    """Fixed editor token ids around the single image-placeholder run.

    The mechanical training request and editor prompt are the same for every
    original, so only the number of image tokens varies (the processor expands
    one placeholder into grid_t*grid_h*grid_w / merge^2 tokens).
    """
    ids = tokens['input_ids'][0].tolist()
    image = context._config['image_token_id']
    where = [i for i, t in enumerate(ids) if t == image]
    if not where or where != list(range(where[0], where[-1] + 1)):
        raise ValueError('expected one contiguous image-token run')
    return {'prefix': ids[:where[0]], 'suffix': ids[where[-1] + 1:], 'image': image,
            'has_mm': 'mm_token_type_ids' in tokens}


def _template_tokens(view):
    import torch
    s = _STATE
    template, processor = s['template'], s['context']._processor.image_processor
    out = processor(images=[view], min_pixels=s['config']['min_pixels'], max_pixels=s['config']['max_pixels'],
                    return_tensors='pt')
    grid = out['image_grid_thw']
    count = int(grid.prod()) // (processor.merge_size ** 2)
    ids = template['prefix'] + [template['image']] * count + template['suffix']
    tokens = {'input_ids': torch.tensor([ids]), 'image_grid_thw': grid}
    if template['has_mm']:
        tokens['mm_token_type_ids'] = (tokens['input_ids'] == template['image']).long()
    return tokens


def _decode(path, expected_sha256):
    import cv2
    import numpy as np
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('source JPEG bytes differ from manifest sha256')
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.float32) / np.float32(255)


def _capture(task):
    """One original -> compiled record pickle (or a bounded failure)."""
    index, raw_row, out_dir, sources = task
    import cv2
    import numpy as np
    import torch
    from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
    from policy_context_v2.context import _view, fit_shape, CANONICAL_LONG_EDGE
    from policy_decoder_v1 import MemoryBank
    from policy_joint_editor_v1 import controller
    from policy_replace_v1 import DurableReplacementEpisode
    from policy_tools_v4 import ToolsSession
    from training.fast.records import compile_result
    from training.fast.visits import record_identity
    s = _STATE
    started = time.monotonic()
    row = json.loads(raw_row)
    target = Path(out_dir) / ('%06d.pkl' % index)
    try:
        identity = record_identity(row)
        source = _decode(Path(sources) / (row['before_sha256'] + '.jpg'), row['before_sha256'])
        digest = s['digest']
        component = digest('fast-capture-editor-component')
        view, _ = _view(source, fit_shape(source.shape[:2], CANONICAL_LONG_EDGE))
        receipt = None
        if s.get('verified', 0) < VERIFY_TOKENS:
            # Real compact-context preparation; also builds/checks the template.
            with tempfile.TemporaryDirectory(dir=s['work']) as scratch:
                episode = DurableReplacementEpisode.create(
                    Path(scratch) / 'EPISODE.sqlite',
                    ToolsSession.diagnostic(s['renderer'], source, source_id=row['before_sha256']),
                    policy_identity_sha256=component, request_sha256=digest(s['request']),
                    requirement_ids=list(s['request']), assessor_identity_sha256=digest('mechanical unused assessor'),
                    comparison_identity_sha256=digest('no semantic comparator'))
                ticket = episode.reserve_attempt(export=False)
                prepared = s['context'].prepare(episode, s['request'], role='editor', ticket=ticket)
                tokens = prepared._batch
                receipt = prepared.receipt
                episode = ticket = prepared = None
            if s.get('template') is None:
                s['template'] = _make_template(tokens, s['context'])
            expected = _template_tokens(view)
            for key in ('input_ids', 'image_grid_thw', 'mm_token_type_ids'):
                if key in tokens and not torch.equal(expected[key].long(), tokens[key].long()):
                    raise ValueError('token template differs from the compact context: ' + key)
            s['verified'] = s.get('verified', 0) + 1
            tokens_source = 'context'
        else:
            tokens = _template_tokens(view)
            tokens_source = 'template'
        source_sha = pixel_sha256(source)
        width = s['decoder'].config.memory_width
        memory = MemoryBank(tuple(torch.zeros(1, 4, width) for _ in range(33)), torch.ones(1, 4, dtype=torch.bool),
                            role='editor', component_sha256=component,
                            context_sha256=digest('fast-capture-context'), source_sha256=source_sha)
        bounds = s['profile'].resource_bounds(s['schema'])
        with torch.no_grad():
            result = controller.run_joint_editor(
                s['decoder'], memory, s['renderer'], source, s['schema'], numerical_profile=s['numerical'],
                max_stage_queries=bounds['max_stage_queries'], max_prefix_events=bounds['max_prefix_events'],
                max_fingerprint_bytes=2 ** 31, teacher_calls=row['original_program']['calls'],
                _numeric_profile=s['profile'])
        if (result['terminal'] != 'complete' or not result['executable']
                or digest(result['restored_original_calls']) != row['original_program']['program_sha256']):
            raise ValueError('original did not restore exactly: ' + str(result.get('invalid_reason'))[:300])
        record = compile_result(result, s['decoder'].config, pair_id=row['pair_id'])
        # The restored calls hashed to this row's program_sha256 above, so the
        # compiled target is bound to this exact source, not only its pair id.
        record['source_identity'] = identity
        record['input_ids'] = tokens['input_ids'][0].numpy().astype(np.int32)
        record['image_grid_thw'] = tokens['image_grid_thw'].numpy().astype(np.int32)
        if 'mm_token_type_ids' in tokens:
            record['mm_token_type_ids'] = tokens['mm_token_type_ids'][0].numpy().astype(np.int8)
        # Re-score the compiled events on the engine's own raw outputs: the
        # compiled record must reproduce the original trace loss exactly.
        from training.fast.batch import DecoderSchema, collate
        from training.fast.decoder import outputs_from_raws, stage_nll, to_torch
        from training.fast.records import stage_raw_rows
        batch = to_torch(collate([record], DecoderSchema.from_decoder(s['decoder']), loss_denominator=1))
        with torch.no_grad():
            _, sft, whole = stage_nll(outputs_from_raws(batch, stage_raw_rows(result, record)), batch)
        for got, want in ((float(sft[0]), record['reference_sft_loss']), (float(whole[0]), record['reference_whole_log_prob'])):
            if abs(got - want) > 1e-9 * (1 + abs(want)):
                raise ValueError('compiled record does not reproduce the engine loss: %r vs %r' % (got, want))
        ok, png = cv2.imencode('.png', np.asarray(view)[:, :, ::-1])
        record['view_png'] = png.tobytes()
        record['capture'] = {'tool': 'cpu_capture', 'seconds': time.monotonic() - started,
                             'tokens_source': tokens_source}
        tmp = target.with_suffix('.tmp')
        data = pickle.dumps(record)
        tmp.write_bytes(data)
        tmp.replace(target)
        return {'index': index, 'ok': True, 'seconds': time.monotonic() - started, 'identity': identity,
                'record_sha256': hashlib.sha256(data).hexdigest()}
    except Exception as error:
        return {'index': index, 'ok': False, 'pair_id': row.get('pair_id'),
                'error': ''.join(traceback.format_exception_only(error))[-800:],
                'where': traceback.extract_tb(error.__traceback__)[-1:].__repr__()[-400:]}


def write_meta(config_path, open_items, out):
    """META.pkl for the fast trainer: the full-size decoder config and conditioning.

    Same profile.config call and dimensions as training.runtime (memory_width
    2560, taps 0/16/32, width 1024, 8 layers, 16 heads, feed-forward 4096).
    """
    _init_worker(config_path, 1, open_items)
    s = _STATE
    config = s['profile'].config(s['schema'], memory_width=2560, memory_layers=(0, 16, 32), width=1024,
                                 layers=8, attention_heads=16, feedforward_width=4096)
    meta = {'decoder_config': config.to_dict(), 'request': s['request'], 'taps': (0, 16, 32),
            'min_pixels': s['config']['min_pixels'], 'max_pixels': s['config']['max_pixels'],
            'role_prompt': s['config']['role_prompts']['editor']}
    (Path(out) / 'META.pkl').write_bytes(pickle.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--sources', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / 'META.pkl').exists():
        ctx = mp.get_context('spawn')
        with ctx.Pool(1) as pool:
            pool.apply(write_meta, (str(args.config), str(args.open_items), str(args.out)))
    rows = [line for line in gzip.open(args.manifest, 'rb')]
    if args.limit:
        rows = rows[:args.limit]
    todo = [(i, raw, str(args.out), str(args.sources)) for i, raw in enumerate(rows)
            if not (args.out / ('%06d.pkl' % i)).exists()]
    per_worker = max(1, -(-len(todo) // args.workers))
    started = time.monotonic()
    from training.fast.requests import file_sha256
    from training.fast.visits import INDEX_NAME
    manifest_sha256 = file_sha256(args.manifest)
    index_path = args.out / INDEX_NAME
    indexed = set()
    if index_path.exists():
        indexed = {json.loads(line)['file'] for line in index_path.read_text().splitlines()}
    skipped = {'%06d.pkl' % i for i in range(len(rows))} - {'%06d.pkl' % t[0] for t in todo}
    report = {'manifest': str(args.manifest), 'manifest_sha256': manifest_sha256, 'records': len(rows),
              'todo': len(todo), 'failures': [], 'existing_without_index': sorted(skipped - indexed)}
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=_init_worker,
                  initargs=(str(args.config), per_worker, str(args.open_items))) as pool, \
            open(index_path, 'a', encoding='utf-8') as index_file:
        done = 0
        for result in pool.imap_unordered(_capture, todo, chunksize=1):
            done += 1
            if not result['ok']:
                report['failures'].append(result)
            else:
                index_file.write(json.dumps({'file': '%06d.pkl' % result['index'], 'manifest_line': result['index'] + 1,
                                             'manifest_sha256': manifest_sha256, 'identity': result['identity'],
                                             'record_sha256': result['record_sha256']}) + '\n')
                index_file.flush()
            if done % 50 == 0 or done == len(todo):
                report.update(done=done, seconds=time.monotonic() - started)
                (args.out / 'CAPTURE_REPORT.json').write_text(json.dumps(report, indent=1))
                print(json.dumps({'done': done, 'failures': len(report['failures']),
                                  'seconds': round(time.monotonic() - started, 1)}), flush=True)
    report.update(done=len(todo), seconds=time.monotonic() - started)
    (args.out / 'CAPTURE_REPORT.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
