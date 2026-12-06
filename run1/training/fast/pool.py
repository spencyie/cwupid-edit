"""Native render / reward worker pool for RL rollouts.

Two kinds of CPU work per rollout:
  raster  between G and V: the sampled structural (mask) program rendered on
          the source and summarised as the V-stage mask features
  final   after V: the engine's final checks (schema, definitions, native
          normalize), the full program render (native delivery) and the reward

Each worker process owns one native renderer. Tasks of one source always go
to the same worker (source affinity), so a worker decodes and prepares each
source once per update and reuses that context for the raster and final
renders of all four sibling rollouts (renderer.prepare is ~0.16 s on a real
photo, a full program render ~0.19 s). Raster features are computed exactly
as policy_decoder_v1.observe_rasters does, without its integrity hashing.

The reward is the engineering-executability rule (1 complete, 0 stopped or
invalid). With spec['reward'] (the trainer's --reward similarity) a worker also
measures each valid final render against the pair's comparison image: task kind
'final_reward', payload {'program', 'final_sha256'}, result as 'final' plus
'reward' (the raw distances; training/fast/reward/pool_reward.py). The rendered
image stays in the worker.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path

_W = {}


def _init(spec):
    import cv2
    import torch
    sys.path.insert(0, spec['open_items'])
    if spec.get('repo'):
        sys.path.insert(0, spec['repo'])
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.setUseOptimized(spec.get('cv2_optimized', False))
    from training.fast.pool import build_renderer
    renderer, schema = build_renderer(spec)
    _W.update(renderer=renderer, schema=schema, contexts={}, sources={}, spec=spec)
    _init_reward(spec)


def _init_reward(spec):
    """The similarity reward's measuring half, when the trainer asked for it (spec['reward'])."""
    _W.pop('reward', None)
    if spec.get('reward'):
        from training.fast.reward.pool_reward import WorkerReward
        _W['reward'] = WorkerReward(spec['reward'])


def build_renderer(spec):
    """Metered native renderer exactly as cpu_capture builds it."""
    import json
    import tempfile
    from policy_look_program_events_v1.resources import inventory_looks, verify_inventory
    from policy_native_render_budget_v1 import budget as native
    import policy_render_meter_v2 as capacity
    import jpath_fast
    schema = json.loads(Path(spec['tool_contract']).read_text())['model_tool']['input_schema']
    inventory = inventory_looks(Path(spec['look_directory']), tuple(Path(p) for p in spec['census_paths']),
                                max_table_bytes=64 * 2 ** 20)
    verify_inventory(inventory)
    work = Path(tempfile.mkdtemp(prefix='render_worker_%d_' % os.getpid()))
    calls = spec.get('max_calls', 1 << 20)
    renderer, _ = native.metered_renderer(
        work / 'NATIVE_CAPACITY.sqlite', jpath_fast.Fast(Path(spec['native_config']), Path(spec['native_models'])),
        run_id=str(work), max_calls=calls, deadline_unix=int(time.time() + 7 * 24 * 3600),
        meter_limits=capacity.MeterLimits(16, 2 * calls, calls, 4096, 2 ** 26, 2 * calls + 64, 2 ** 31, 1000),
        budget_limits=native.NativeBudgetLimits(2 ** 20, 2 ** 25, calls, 4 * calls, calls, 1),
        look_catalog=inventory['catalog'], native_colour_model_dir=Path(spec['native_colour_models']))
    return renderer, schema


def _source(key, path, sha256):
    import numpy as np
    sources = _W['sources']
    s = sources.pop(key, None)
    if s is None:
        if str(path).endswith('.npy'):
            s = np.load(path)
        else:
            from training.fast.cpu_capture import _decode
            s = _decode(path, sha256)
    sources[key] = s                    # LRU: most recent last
    dropped = False
    while len(sources) > _W['spec'].get('cache_sources', 8):
        old = next(iter(sources))
        sources.pop(old)
        dropped = _W['contexts'].pop(old, None) is not None or dropped
    if dropped and _W['spec'].get('free_dropped', True):
        # A prepared context is held in a reference cycle (the budget wrapper's render closes over it),
        # so dropping it here frees nothing until Python's cycle collector next runs a full pass, which
        # in a process this size is rare: a worker kept every photo it had ever prepared, a decoded
        # full-size photo and its buffers each, until the kernel killed the trainer (rung A, 26 Nov
        # 2026: about 0.12 GB per photo, 3.8 GB per update over the pool). Collect now.
        import gc
        gc.collect()
    return s


def _context(key, path, sha256):
    ctx = _W['contexts'].get(key)
    if ctx is None:
        source = _source(key, path, sha256)
        started = time.perf_counter()
        ctx = _W['renderer'].prepare(source, source_id='rl-pool:' + key)
        _W['contexts'][key] = ctx
        _W['prepare_seconds'] = time.perf_counter() - started
    return ctx


def lean_raster(context, structural):
    """observe_rasters(...).body['masks'] features without integrity hashing."""
    import copy
    from policy_decoder_v1.raster import moments
    from policy_masks_v3 import definitions
    from policy_symbols_v1.binding import ALIASES
    _, receipt = context.render(copy.deepcopy(structural))
    specs, body = definitions(receipt['model_calls'])
    if any(c['op'] != 'warp' for c in body):
        raise RuntimeError('structural observation applied a photometric action')
    registry = context._registry(specs)
    rows = []
    for name in sorted(specs):
        if name not in ALIASES:
            raise ValueError('bind original mask names to fixed slots before neural use')
        rows.append((ALIASES.index(name), tuple(float(v) for v in moments(registry.canonical(name)))))
    return rows


def _validate(program):
    """The engine's final checks only (no pixels): status for the engineering reward."""
    import copy
    from policy_masks_v3 import definitions
    from policy_tools_v4.validation import validate
    try:
        validate({'calls': program}, _W['schema'])
        definitions(program)
        _W['renderer'].normalize(copy.deepcopy(program))
    except ValueError as error:
        return {'reason': 'complete_native_validation: ' + str(error), 'utility': 0., 'rendered': False}
    return {'reason': None, 'utility': 1., 'rendered': False}


def _render(context, program):
    """Native delivery of a validated program (pixels for a semantic reward)."""
    import copy
    image, _ = context.render(copy.deepcopy(program))
    return {'rendered': True, 'mean': float(image.mean())}


def _final(context, program, measure=None):
    import copy
    from policy_masks_v3 import definitions
    from policy_tools_v4.validation import validate
    renderer = _W['renderer']
    try:
        validate({'calls': program}, _W['schema'])
        definitions(program)
        renderer.normalize(copy.deepcopy(program))
    except ValueError as error:
        return {'reason': 'complete_native_validation: ' + str(error), 'utility': 0., 'rendered': False}
    image, _ = context.render(copy.deepcopy(program))
    value = {'reason': None, 'utility': 1., 'rendered': True, 'mean': float(image.mean())}
    if measure is not None:
        value['reward'] = measure(image)
    return value


def _final_reward(context, key, path, sha256, payload):
    """A final render measured against the pair's comparison image (an invalid program is not rendered)."""
    reward = _W.get('reward')
    if reward is None:
        raise RuntimeError('final_reward task without spec["reward"]: the pool was not started with the reward')
    return _final(context, payload['program'],
                  lambda image: reward.measure(key, _source(key, path, sha256), path, payload['final_sha256'], image,
                                                payload.get('changes'), payload.get('image_name')))


def _run_task(kind, key, path, sha256, payload):
    prepared_before = key in _W['contexts']
    context = None if kind == 'validate' else _context(key, path, sha256)
    prep = 0. if prepared_before else _W.get('prepare_seconds', 0.)
    if kind == 'raster':
        value = lean_raster(context, payload)
    elif kind == 'prepare':
        value = None
    elif kind == 'validate':
        value = _validate(payload)
    elif kind == 'render':
        value = _render(context, payload)
    elif kind == 'final_reward':
        value = _final_reward(context, key, path, sha256, payload)
    else:
        value = _final(context, payload)
    return value, prep


def _worker(spec, tasks, results, low=None):
    _init(spec)
    results.put(('ready', os.getpid(), None, 0.))
    while True:
        # rasters (on the rollout critical path) before final renders / prepares-ahead
        try:
            item = tasks.get_nowait()
        except queue.Empty:
            if low is None:
                item = tasks.get()
            else:
                try:
                    item = low.get(timeout=.002)
                except queue.Empty:
                    continue
        if item is None:
            break
        kind, task_id, key, path, sha256, payload = item
        started, began = time.perf_counter(), time.time()
        try:
            value, prep = _run_task(kind, key, path, sha256, payload)
            results.put((kind, task_id, value, {'seconds': time.perf_counter() - started, 'prepare_seconds': prep,
                                                 'pid': os.getpid(), 'began': began, 'ended': time.time(),
                                                 'key': key}))
        except Exception as error:
            results.put(('error', task_id, ''.join(traceback.format_exception_only(error))[-800:],
                         {'seconds': time.perf_counter() - started, 'pid': os.getpid()}))


_UNSET = object()
# A look at the results queue costs a system call, and the trainer's loop asks "is it ready?" of every
# outstanding handle each time round (up to a few hundred times). Looks closer together than this share one.
POLL_GAP_SECONDS = 0.0002


class Handle:
    def __init__(self, pool, task_id):
        self.pool, self.task_id = pool, task_id
        self._value = _UNSET

    def ready(self):
        if self._value is not _UNSET:
            return True
        self.pool.poll()
        return self.task_id in self.pool.done

    def result(self):
        if self._value is _UNSET:
            while self.task_id not in self.pool.done:
                self.pool.poll(block=True)
            self._value = self.pool.done.pop(self.task_id)
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


class RenderPool:
    """Source-affine process pool; spec carries renderer resource paths."""

    def __init__(self, workers, spec):
        ctx = mp.get_context('spawn')
        self.n = workers
        self.tasks = [ctx.Queue() for _ in range(workers)]
        self.low = [ctx.Queue() for _ in range(workers)]
        self.results = ctx.Queue()
        self.procs = [ctx.Process(target=_worker, args=(spec, self.tasks[i], self.results, self.low[i]), daemon=True)
                      for i in range(workers)]
        for p in self.procs:
            p.start()
        ready, deadline = 0, time.time() + 900
        while ready < workers:
            try:
                kind, *_ = self.results.get(timeout=1)
                ready += kind == 'ready'
            except queue.Empty:
                if any(not p.is_alive() for p in self.procs) or time.time() > deadline:
                    self.close()
                    raise RuntimeError('render worker failed to start')
        self.next_id = 0
        self.done = {}
        self.stats = []
        self._looked = 0.
        self.sources = {}
        self.outstanding = [0] * workers
        self.worker_of = {}
        self.replicas = {}
        self._dealt, self._deal_from = [], 0

    def register(self, key, path, sha256=None, worker=None, replicas=1):
        """Bind a source key to a file (JPEG by sha256 or .npy) and to worker(s).

        replicas > 1 spreads a source over that many workers (evenly spaced):
        each prepares its own context, and every task of the source goes to
        the replica with the fewest outstanding tasks, so the rasters of four
        sibling rollouts run in parallel instead of queueing on one worker.
        """
        first = len(self.sources) % self.n if worker is None else worker
        self.replicas[key] = replicas
        self.sources[key] = (str(path), sha256, self._spread(first, replicas))

    def _spread(self, first, replicas):
        r = max(1, min(replicas, self.n))
        return sorted({(first + j * self.n // r) % self.n for j in range(r)})

    def assign(self, keys, *, tag=None):
        """Deal these sources (one update's photos, in visit order) out over the workers, one after the
        other, continuing where the last deal stopped. ``register`` binds a source to its record number
        modulo the worker count, which is even only while an update's photos are neighbours in the pool: in
        a shuffled visit order 32 photos fall on 20 workers like balls into bins, and the worker that gets
        four of them renders sixteen finals in a row. Dealt in order, no worker holds more than its share,
        and the photos that share a worker are a whole worker count apart in the update, so in different
        rollout waves. A deal under a ``tag`` already dealt is left alone (a photo prepared ahead must be
        found on the same worker). A render does not depend on which worker makes it."""
        if tag is not None:
            if tag in self._dealt:
                return False
            self._dealt = (self._dealt + [tag])[-8:]
        for position, key in enumerate(keys):
            path, sha256, _ = self.sources[key]
            self.sources[key] = (path, sha256, self._spread((self._deal_from + position) % self.n,
                                                            self.replicas.get(key, 1)))
        self._deal_from = (self._deal_from + len(keys)) % self.n
        return True

    def _send(self, worker, kind, key, payload, low):
        path, sha256, _ = self.sources[key]
        task_id = self.next_id
        self.next_id += 1
        self.outstanding[worker] += 1
        self.worker_of[task_id] = worker
        (self.low if low else self.tasks)[worker].put((kind, task_id, key, path, sha256, payload))
        return Handle(self, task_id)

    def submit(self, kind, key, payload, *, low=False):
        workers = self.sources[key][2]
        worker = min(workers, key=lambda w: self.outstanding[w]) if len(workers) > 1 else workers[0]
        return self._send(worker, kind, key, payload, low)

    def prepare(self, keys, *, low=False):
        """Prepare sources ahead of their rasters on every replica (idempotent per worker cache)."""
        return [self._send(w, 'prepare', key, None, low) for key in keys for w in self.sources[key][2]]

    def poll(self, block=False):
        if not block:
            now = time.perf_counter()
            if now - getattr(self, '_looked', 0.) < POLL_GAP_SECONDS:
                return
            self._looked = now
        while True:
            try:
                kind, task_id, value, stats = self.results.get(block=block, timeout=5 if block else None)
            except queue.Empty:
                if block and any(not p.is_alive() for p in self.procs):
                    raise RuntimeError('render worker died')
                if block:
                    continue
                return
            block = False
            worker = self.worker_of.pop(task_id, None)
            if worker is not None:
                self.outstanding[worker] -= 1
            if kind == 'error':
                self.done[task_id] = RuntimeError('render worker failed: ' + value)
            else:
                self.done[task_id] = value
                self.stats.append({'kind': kind, **stats})

    def close(self):
        for q in self.tasks:
            q.put(None)
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        # Tasks still queued for a worker that has gone (low-priority delivery renders on a small
        # box) sit in a feeder thread writing to a full pipe; without this the interpreter waits
        # for those threads at exit and the run hangs after its last update (12 Nov 2026: two runs
        # sat until the 20-minute timeout with all 40 updates done and saved).
        for q in (*self.tasks, *self.low, self.results):
            q.cancel_join_thread()
            q.close()


class _Done:
    def __init__(self, value):
        self.value = value

    def ready(self):
        return True

    def result(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class InlinePool:
    """RenderPool's interface with every task run synchronously in this
    process: a deterministic schedule (resume tests, single-process debugging)."""

    def __init__(self, spec, *, renderer=None, schema=None):
        if renderer is None:
            _init(spec)
        else:
            # the native budget caps live renderers per process: reuse the caller's
            _W.update(renderer=renderer, schema=schema, contexts={}, sources={}, spec=spec)
            _init_reward(spec)
        self.sources, self.stats = {}, []

    def register(self, key, path, sha256=None, worker=None, replicas=1):
        self.sources[key] = (str(path), sha256)

    def assign(self, keys, *, tag=None):
        return False                        # one process: nothing to deal out

    def submit(self, kind, key, payload, *, low=False):
        path, sha256 = self.sources[key]
        started, began = time.perf_counter(), time.time()
        try:
            value, prep = _run_task(kind, key, path, sha256, payload)
        except Exception as error:
            return _Done(RuntimeError('render worker failed: ' + ''.join(traceback.format_exception_only(error))[-800:]))
        self.stats.append({'kind': kind, 'seconds': time.perf_counter() - started, 'prepare_seconds': prep,
                           'pid': os.getpid(), 'began': began, 'ended': time.time(), 'key': key})
        return _Done(value)

    def prepare(self, keys, *, low=False):
        return [self.submit('prepare', key, None) for key in keys]

    def poll(self, block=False):
        return None

    def close(self):
        return None
