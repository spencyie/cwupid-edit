"""Local CPU frame for engine tests: real tool schema, look catalog, native
renderer and ObservedJointProfile, a tiny float64 decoder and a synthetic
source image. No photos and no learned policy weights.

Paths default to this repository's evidence tree and the developer renderer
resources; override with FAST_TEST_SCHEMA, FAST_TEST_LOOKS, FAST_TEST_NATIVE_CFG,
FAST_TEST_NATIVE_MODELS, FAST_TEST_WORKLOADS. Tests skip when they are absent.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPEN_ITEMS = ROOT / 'engine/open_items'
ASSETS = Path(os.environ.get('EDITOR_RENDERER_ASSETS', ROOT.parent / 'assets/renderer'))
SCHEMA = Path(os.environ.get('FAST_TEST_SCHEMA', ROOT.parent / 'configs/run1/v9_tool_contract.json'))
LOOKS = Path(os.environ.get('FAST_TEST_LOOKS', ASSETS / 'looks'))
NATIVE_CFG = Path(os.environ.get('FAST_TEST_NATIVE_CFG', ASSETS / 'jpath/cfg_final.json'))
NATIVE_MODELS = Path(os.environ.get('FAST_TEST_NATIVE_MODELS', ASSETS / 'jpath/fast/models_s3g'))
WORKLOADS = Path(os.environ.get('FAST_TEST_WORKLOADS', ''))
COLOUR_MODELS = Path(os.environ.get('FAST_TEST_COLOUR_MODELS', ASSETS / 'colour'))
FULL_TOOLBOX = {
    'clarity_coarse': str(ASSETS / 'tone_nets/clarity_coarse.pt'),
    'clarity_fine': str(ASSETS / 'tone_nets/clarity_fine.pt'),
    'jpath': str(ASSETS / 'jpath/models_final'),
    'jpath_ops': str(ASSETS / 'jpath/ops_v2'),
    'shadows': str(ASSETS / 'tone_nets/shadows.pt'),
    'xtools_root': str(ASSETS / 'xtools'),
}

if str(OPEN_ITEMS) not in sys.path:
    sys.path.insert(0, str(OPEN_ITEMS))


def available():
    paths = [SCHEMA, LOOKS / 'tables_v1', NATIVE_MODELS, *map(Path, FULL_TOOLBOX.values())]
    return all(p.exists() for p in paths)


def source_image(height=48, width=64, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    base = np.stack([.15 + .6 * x / width, .1 + .7 * y / height, .4 + .1 * x / width], -1)
    return np.ascontiguousarray(np.clip(base + .05 * rng.standard_normal(base.shape).astype(np.float32), 0, 1))


_FRAME = {}


def frame():
    """Build (once per process) schema, renderer, profile and bounds."""
    if _FRAME:
        return _FRAME
    import cv2
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    from policy_decoder_numeric_v1 import DecoderNumericalProfile
    from policy_joint_observed_editor_v1 import ObservedJointProfile
    from policy_look_program_events_v1.resources import inventory_looks, verify_inventory
    from policy_native_render_budget_v1 import budget as native
    import policy_render_meter_v2 as capacity
    import jpath_fast
    schema = json.loads(SCHEMA.read_text())['model_tool']['input_schema']
    inventory = inventory_looks(LOOKS / 'tables_v1', (LOOKS / 'looks_census_full.json', LOOKS / 'looks_census.json'),
                                max_table_bytes=64 * 2 ** 20)
    verify_inventory(inventory)
    work = Path(tempfile.mkdtemp(prefix='fast_engine_test_'))
    cfg = work / 'FULL_TOOLBOX_CFG.json'
    cfg.write_text(json.dumps({**FULL_TOOLBOX, 'looks': str(LOOKS / 'tables_v1')}))
    # Render calls this one process-wide test renderer may make. Every test of a run shares it, so it
    # is the whole suite's allowance: 4,096 ran out once the suite grew to 216 tests (25 Nov 2026;
    # the last tests then fail with RenderMeterHeld "fixed capacity exhausted", or with "no gradients
    # to apply" because every rollout was held). The metadata allowance grows with it.
    calls = 16384
    renderer, meter = native.metered_renderer(
        work / 'NATIVE_CAPACITY.sqlite', jpath_fast.Fast(cfg, NATIVE_MODELS),
        run_id=str(work), max_calls=calls, deadline_unix=int(time.time() + 24 * 3600),
        meter_limits=capacity.MeterLimits(16, 2 * calls, calls, 4096, 2 ** 28, 2 * calls + 64, 2 ** 31, 1000),
        budget_limits=native.NativeBudgetLimits(2 ** 20, 2 ** 25, calls, 4 * calls, calls, 1),
        look_catalog=inventory['catalog'], native_colour_model_dir=COLOUR_MODELS)
    profile = ObservedJointProfile(schema, look_inventory=inventory, renderer_identity=renderer.identity)
    _FRAME.update(schema=schema, inventory=inventory, renderer=renderer, meter=meter, profile=profile,
                  bounds=profile.resource_bounds(schema), work=work,
                  numerical=DecoderNumericalProfile(mha_fastpath_enabled=False))
    return _FRAME


def tiny_decoder(seed=0, *, dtype=None, memory_width=8, memory_layers=(0, 16, 32), width=16, layers=1,
                 attention_heads=2, feedforward_width=16, role='editor'):
    import torch
    from policy_decoder_v1 import SharedDecoder
    f = frame()
    config = f['profile'].config(f['schema'], memory_width=memory_width, memory_layers=memory_layers, width=width,
                                 layers=layers, attention_heads=attention_heads, feedforward_width=feedforward_width)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        decoder = SharedDecoder(config, role=role)
    return decoder.to(dtype or torch.float64).eval()


def memory_bank(decoder, source, *, tokens=5, seed=0, hidden_layers=33):
    """Random 'backbone' hidden states shaped like Qwen taps (33 layers)."""
    import torch
    from action_units_v2 import digest
    from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
    from policy_decoder_v1 import MemoryBank
    dtype = decoder.query_head.weight.dtype
    g = torch.Generator().manual_seed(seed)
    hidden = tuple(torch.randn(1, tokens, decoder.config.memory_width, generator=g, dtype=torch.float64).to(dtype)
                   for _ in range(hidden_layers))
    return MemoryBank(hidden, torch.ones(1, tokens, dtype=torch.bool), role=decoder.role,
                      component_sha256=digest('fast-engine-test-component'),
                      context_sha256=digest('fast-engine-test-context-%d' % seed), source_sha256=pixel_sha256(source))


def workload(name, limit=None):
    path = WORKLOADS / (name + '.jsonl.gz')
    if not path.exists():
        return []
    rows = [json.loads(line) for line in gzip.open(path, 'rb')]
    return rows[:limit] if limit else rows


def run_original(decoder, memory, source, *, teacher_calls=None, generator=None, replay=None):
    import torch
    from policy_joint_editor_v1 import controller
    f = frame()
    with torch.no_grad():
        return controller.run_joint_editor(
            decoder, memory, f['renderer'], source, f['schema'], numerical_profile=f['numerical'],
            max_stage_queries=f['bounds']['max_stage_queries'], max_prefix_events=f['bounds']['max_prefix_events'],
            max_fingerprint_bytes=2 ** 31, teacher_calls=teacher_calls, generator=generator, replay=replay,
            _numeric_profile=f['profile'])


def bias_decoder(decoder, seed=0, *, presence=-2.6, curve_presence=0.5):
    """Push output biases toward small realistic programs so sampled traces
    reach T/G/V and complete (a random decoder stops at S)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for head, layer in zip(decoder.config.heads, decoder.output_heads):
            if not head.output_width:
                continue
            b = layer.bias
            if head.name == 'mask_count':
                b.copy_(torch.tensor([1.5, 1.5, 1., .5] + [-6.] * 13, dtype=b.dtype))
            elif head.kind == 'presence' and head.name.endswith('_presence'):
                b.fill_(curve_presence if head.name == 'curves_presence' else presence)
            elif head.name in ('count_brush', 'count_polygon'):
                b.copy_(torch.where(torch.arange(len(b)) < 4, 0., -9.).to(b.dtype))
            elif head.name == 'count_combine':
                b.copy_(torch.tensor([1., .5] + [-6.] * 14, dtype=b.dtype))
            elif head.name == 'coverage_curve_x':
                b.fill_(-3.)
            elif head.name == 'node_kind':
                b.copy_(torch.tensor([0., 0., 0., 0., 0., 0., -.5], dtype=b.dtype))
            elif head.kind == 'categorical' and head.output_width > 64:
                b.copy_(torch.randn(len(b), generator=g, dtype=torch.float64).to(b.dtype) * 2.)
    return decoder


def pool_spec():
    """RenderPool resource spec for the local frame."""
    f = frame()
    return {'open_items': str(OPEN_ITEMS), 'repo': str(ROOT), 'tool_contract': str(SCHEMA),
            'look_directory': str(LOOKS / 'tables_v1'),
            'census_paths': [str(LOOKS / 'looks_census_full.json'), str(LOOKS / 'looks_census.json')],
            'native_config': str(f['work'] / 'FULL_TOOLBOX_CFG.json'), 'native_models': str(NATIVE_MODELS),
            'native_colour_models': str(COLOUR_MODELS)}
