"""The similarity-only reward of the pilot's first rung, measured inside the render pool.

The trainer never sees rendered pixels: the render pool worker renders a draw
and hands back a status. So the worker also measures the draw against the
pair's comparison image (Lightroom's exported final) and hands back the raw
distances; the trainer turns them into U with ``formula.score_parts`` in
``similarity_only`` mode and writes every raw part to a per-update log.

Two halves:

    WorkerReward   lives in each pool worker (``pool._init_reward``): loads the final, brings
                   the render, the untouched photo and the final to sRGB, measures the distances
    TrainerReward  lives in the trainer: checks everything before the pool starts, scores,
                   logs, and (control run) pays each photo another photo's four rewards

Colour. The corpus JPEGs carry an embedded Display P3 profile, and so do the
stored finals seen so far (67 of 67 checked on 25 Nov 2026). Our renderer does no
colour management, so a render holds pixel values in its source photo's
encoding. Every image is therefore brought to sRGB by its own embedded profile
before anything is measured: the render and the untouched photo by the source
JPEG's profile, the final by its own. A file with no profile is read as sRGB.

Comparison images on disk: a folder holding, for each pair, one file named by the
row's ``final_sha256``:

    <final_sha256>.jpg   the stored final, unmodified (its bytes are checked against the name), or
    <final_sha256>.png   a smaller copy, 8-bit RGB, with the final's colour profile embedded
                         unless it was converted to sRGB (``prepare_final`` writes one)

Any size is accepted; the worker resizes the final to the render's exact size
with cv2.INTER_AREA, as the preview work resized its comparison images
(diag_render.py, 25 Nov 2026).
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .formula import FULL, SIMILARITY_ONLY, score_parts
from .labels import Label
from .parts import DRAW, FAILED_STATUSES, VALID_STATUSES, RewardParts, log_record
from .settings import METRICS, ROLES, Settings

FINAL_SUFFIXES = ('.jpg', '.png', '.npy')
REPAIR = 'repair'
# What each distance needs installed. CIEDE2000 is numpy only (adapters.delta_e_2000).
METRIC_PACKAGES = {'ciede2000': ('numpy',), 'flip': ('flip_evaluator', 'numpy'), 'lpips': ('lpips', 'torch')}
P3, SRGB, OTHER = 'Display P3', 'sRGB', 'other'


class RewardSetupError(RuntimeError):
    """The reward cannot run as asked. Raised before the pool starts, never mid-run."""


# --------------------------------------------------------------------------
# Settings, with the measured scales laid over them
# --------------------------------------------------------------------------

def load_settings(settings_path: Optional[str | Path] = None, overrides_path: Optional[str | Path] = None) -> Settings:
    """The settings file, with an overrides file laid over it.

    The overrides file is a small JSON of setting name -> value, for numbers a
    measurement produced, e.g. ``{"similarity.metric_scale": {"ciede2000": 3.6,
    "flip": 0.11, "lpips": 0.14}}``. Names starting with "_" are notes and are
    ignored. Statuses in the settings file are not changed by it.
    """
    settings = Settings.load(settings_path)
    if overrides_path is None:
        return settings
    overrides = json.loads(Path(overrides_path).read_text(encoding='utf-8'))
    if not isinstance(overrides, dict):
        raise RewardSetupError('%s must be a JSON object of setting name -> value' % overrides_path)
    return settings.replace({name: value for name, value in overrides.items() if not name.startswith('_')})


def requested_metrics(settings: Settings) -> Sequence[str]:
    """The distances the settings give weight to. Only these are measured."""
    weights = settings.get('similarity.metric_weight')
    return tuple(metric for metric in METRICS if weights[metric] > 0)


def missing_packages(metrics: Sequence[str]) -> Mapping[str, Sequence[str]]:
    out = {}
    for metric in metrics:
        absent = [name for name in METRIC_PACKAGES[metric] if importlib.util.find_spec(name) is None]
        if absent:
            out[metric] = absent
    return out


def build_metrics(metrics: Sequence[str]) -> Mapping[str, Callable]:
    """One function per requested distance. Raises if a requested one cannot be built."""
    from . import adapters
    makers = {'ciede2000': adapters.Ciede2000, 'flip': adapters.Flip, 'lpips': adapters.Lpips}
    return {metric: makers[metric]() for metric in metrics}


# --------------------------------------------------------------------------
# Colour profiles and files
# --------------------------------------------------------------------------

def profile_name(icc: Optional[bytes]) -> Optional[str]:
    """'Display P3', 'sRGB', 'other', or None for no embedded profile. Reads the profile's own text."""
    if not icc:
        return None
    for name in (P3, SRGB):
        if name.encode('ascii') in icc or name.encode('utf-16-be') in icc:
            return name
    return OTHER


def file_profile(path: str | Path) -> Optional[str]:
    """The embedded colour profile of an image file (a .npy array has none)."""
    if str(path).endswith('.npy'):
        return None
    from PIL import Image
    with Image.open(path) as image:
        return profile_name(image.info.get('icc_profile'))


def to_srgb(image, profile: Optional[str]):
    """Pixel values 0..1 in the named profile's encoding, as sRGB pixel values (float32)."""
    import numpy as np
    from .adapters import p3_to_srgb
    if profile == OTHER:
        raise ValueError('unsupported colour profile (neither sRGB nor Display P3)')
    pixels = np.clip(np.asarray(image, np.float32), 0, 1)
    return np.asarray(p3_to_srgb(pixels), np.float32) if profile == P3 else pixels


def find_final(finals: str | Path, final_sha256: str) -> Optional[Path]:
    for suffix in FINAL_SUFFIXES:
        path = Path(finals) / (final_sha256 + suffix)
        if path.exists():
            return path
    return None


def read_pixels(path: Path, expected_sha256: Optional[str] = None):
    """(float32 RGB 0..1 as stored, bytes verified against the name or not).

    Decoded exactly as the pool decodes a source photo (cpu_capture._decode): no
    colour conversion and the EXIF orientation ignored, so a final lines up with
    the render of its own source.
    """
    import cv2
    import numpy as np
    if path.suffix == '.npy':
        return np.asarray(np.load(path), np.float32), False
    raw = path.read_bytes()
    verified = expected_sha256 is not None and hashlib.sha256(raw).hexdigest() == expected_sha256
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError('cannot decode %s' % path.name)
    return np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.float32) / np.float32(255), verified


def fit_to(image, shape):
    """Resize to (height, width) with cv2.INTER_AREA, as diag_render.py resized the original."""
    import cv2
    if tuple(image.shape[:2]) == tuple(shape[:2]):
        return image
    return cv2.resize(image, (int(shape[1]), int(shape[0])), interpolation=cv2.INTER_AREA)


def prepare_final(source: str | Path, target: str | Path, long_edge: int) -> Path:
    """Write a smaller copy of a stored final for the finals folder: 8-bit PNG, the stored pixel
    values resized with cv2.INTER_AREA so the long edge is ``long_edge``, colour profile kept."""
    import cv2
    import numpy as np
    from PIL import Image
    source, target = Path(source), Path(target)
    with Image.open(source) as opened:
        icc = opened.info.get('icc_profile')
    pixels, _ = read_pixels(source)
    height, width = pixels.shape[:2]
    scale = long_edge / max(height, width)
    if scale < 1:
        pixels = cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.round(pixels * 255), 0, 255).astype(np.uint8)).save(target, 'PNG', icc_profile=icc)
    return target


# --------------------------------------------------------------------------
# In the pool worker
# --------------------------------------------------------------------------

class WorkerReward:
    """Measures one render against its pair's final. One per pool worker process.

    spec: {'finals': folder, 'settings': path or None, 'overrides': path or None,
    'cache': how many photos' finals to keep in memory, 'mode': 'similarity_only' or 'full',
    'image_dir': folder the full mode writes each render to, for the trainer's model scorers,
    'inputs': None, or {'factory': "module:function", 'config': plain values} naming what prepares the
    model scorers' inputs here in the worker (the scorers' own code; see ``_inputs``)}.

    Full mode also measures the label's changes on the render (facts.FactMeter, the
    labels' own measuring code) and writes the render, and once per photo the untouched
    photo at the render's size, as 8-bit .npy files of the pixel values as rendered.
    """

    def __init__(self, spec: Mapping[str, Any]):
        self.finals = Path(spec['finals'])
        settings = load_settings(spec.get('settings'), spec.get('overrides'))
        self.requested = requested_metrics(settings)
        absent = missing_packages(self.requested)
        if absent:
            raise RewardSetupError('missing packages for the requested distances: %s' % absent)
        self.metrics = build_metrics(self.requested)
        self.keep = int(spec.get('cache') or 1)
        self.pairs: dict = {}
        self.full = spec.get('mode') == FULL
        self.image_dir = Path(spec['image_dir']) if spec.get('image_dir') else None
        self.meter = None
        self.inputs = None
        if self.full:
            from .facts import FactMeter
            self.meter = FactMeter()
            if self.image_dir is None:
                raise RewardSetupError('the full reward needs an image folder (spec["image_dir"])')
            self.image_dir.mkdir(parents=True, exist_ok=True)
            if spec.get('inputs'):
                self.inputs = load_factory(spec['inputs']['factory'], '--reward-worker-inputs')(
                    dict(spec['inputs']['config']))

    def distances(self, image, reference) -> tuple:
        out, seconds = {}, {}
        for metric in METRICS:
            if metric not in self.metrics:
                out[metric] = None          # not requested by the settings, so not measured
                continue
            started = time.perf_counter()
            out[metric] = float(self.metrics[metric](image, reference))
            seconds[metric] = time.perf_counter() - started
        return out, seconds

    def _pair(self, key, source, source_path, final_sha256, shape) -> dict:
        """What is fixed for one photo at one render size: its final in sRGB at that size, and how
        far the untouched photo is from it."""
        cached = self.pairs.pop(key, None)
        if cached is None or cached['final_sha256'] != final_sha256 or cached['shape'] != tuple(shape[:2]):
            cached = {'final_sha256': final_sha256, 'shape': tuple(shape[:2]), 'unresolved': None, 'final': None,
                      'untouched_distances': None, 'info': {}, 'source_profile': None, 'before': None,
                      'untouched_image': None, 'source_unresolved': None, 'final_path': None,
                      'own_measurement': None, 'own_unresolved': None, 'untouched_inputs': None,
                      'final_stored': None}
            try:
                cached['source_profile'] = file_profile(source_path)
                cached['before'] = fit_to(source, shape)          # the untouched photo at the render's size, as stored
                cached['info']['source_profile'] = cached['source_profile']
            except Exception as error:        # noqa: BLE001
                cached['source_unresolved'] = '%s: %s' % (type(error).__name__, str(error)[:200])
            try:
                if cached['source_unresolved']:
                    raise ValueError(cached['source_unresolved'])
                path = find_final(self.finals, final_sha256)
                if path is None:
                    raise ValueError('no comparison image for final %s' % final_sha256)
                pixels, verified = read_pixels(path, final_sha256)
                if self.full:                       # as stored: the person's own change is measured from it
                    cached['final_stored'] = pixels
                if (pixels.shape[0] > pixels.shape[1]) != (shape[0] > shape[1]):
                    raise ValueError('the final and the render are turned differently (%s against %s)'
                                     % (list(pixels.shape[:2]), list(shape[:2])))
                final_profile = file_profile(path)
                cached['final_path'] = path
                cached['info'].update(final_file=path.name, final_bytes_verified=bool(verified),
                                      final_stored_shape=[int(v) for v in pixels.shape[:2]], final_profile=final_profile)
                cached['final'] = to_srgb(fit_to(pixels, shape), final_profile)
                untouched = to_srgb(cached['before'], cached['source_profile'])
                cached['untouched_distances'], _ = self.distances(untouched, cached['final'])
            except Exception as error:        # noqa: BLE001  one bad file must not end a run
                cached['unresolved'] = '%s: %s' % (type(error).__name__, str(error)[:200])
        self.pairs[key] = cached            # most recent last
        while len(self.pairs) > self.keep:
            self.pairs.pop(next(iter(self.pairs)))
        return cached

    def measure(self, key, source, source_path, final_sha256, image, changes=None, image_name=None) -> dict:
        """The raw parts of one valid render. Never raises on a bad comparison image: it reports
        ``unresolved`` with the reason, and the formula then pays no similarity.

        Full mode, also: ``measurements`` (change id -> size the asked way, for ``changes``, a list of
        Change.to_json dicts), ``whole_change``, and ``image`` / ``untouched_image`` (the .npy paths the
        trainer's model scorers read; ``image_name`` names the render's file)."""
        import numpy as np
        started = time.perf_counter()
        render = np.asarray(image, np.float32)
        pair = self._pair(key, source, source_path, final_sha256, render.shape)
        out = dict(pair['info'], render_shape=[int(v) for v in render.shape[:2]], distances=None,
                   untouched_distances=pair['untouched_distances'], unresolved=pair['unresolved'], metric_seconds={})
        if pair['unresolved'] is None:
            out['distances'], out['metric_seconds'] = self.distances(to_srgb(render, pair['source_profile']),
                                                                     pair['final'])
        if self.full:
            self._full(out, pair, key, render, changes or (), image_name)
        out['seconds'] = time.perf_counter() - started
        return out

    def _full(self, out, pair, key, render, changes, image_name):
        """Measured checks on the render, and its image for the trainer's model scorers."""
        from .facts import space_of
        from .labels import Change
        out.update(measurements={}, own_measurements={}, whole_change=None, image=None, untouched_image=None,
                   image_profile=pair['source_profile'], checks_unresolved=None, own_unresolved=None)
        if pair['source_unresolved']:
            out['checks_unresolved'] = pair['source_unresolved']
            return
        started = time.perf_counter()
        try:
            space = space_of(pair['source_profile'])
            measurement = self.meter.measure(pair['before'], render, space, space)
            out['measurements'] = dict(self.meter.values(measurement, [Change.from_json(c) for c in changes]))
            out['whole_change'] = dict(self.meter.whole_change(measurement))
        except Exception as error:            # noqa: BLE001  the checks then count as unmeasured
            out['checks_unresolved'] = '%s: %s' % (type(error).__name__, str(error)[:200])
        out['metric_seconds']['checks'] = time.perf_counter() - started
        self._own(out, pair, changes)
        untouched_stem = self.image_dir / ('%s_untouched_%dx%d' % (key, pair['shape'][0], pair['shape'][1]))
        # the trainer deletes a photo's files a few updates after its last visit: a later visit writes them again
        if pair['untouched_image'] is None or not Path(pair['untouched_image']).exists():
            pair['untouched_image'] = str(write_image(untouched_stem.with_name(untouched_stem.name + '.npy'),
                                                      pair['before']))
        out['untouched_image'] = pair['untouched_image']
        if image_name:
            out['image'] = str(write_image(self.image_dir / (image_name + '.npy'), render))
            if self.inputs is not None:
                self._inputs(out, pair, render, untouched_stem, image_name)

    def _inputs(self, out, pair, render, untouched_stem, image_name):
        """The model scorers' inputs, prepared here: ``inputs`` (this render's) and ``untouched_inputs`` (the
        photo's, once) go back to the trainer in place of work it would do on its main thread. Each is
        handed the pixel values a scorer reads from the 8-bit files (``ScoreImage.pixels``): the same
        numbers, so the same inputs. An error here ends the task, as an error in a scorer ends the run."""
        started = time.perf_counter()
        handed = pair['untouched_inputs']
        if handed is None or any(isinstance(value, str) and not Path(value).exists() for value in handed.values()):
            handed = pair['untouched_inputs'] = self.inputs.untouched(
                as_float(as_stored(pair['before'])), pair['source_profile'], untouched_stem)
        out['untouched_inputs'] = {name: value for name, value in handed.items() if isinstance(value, (str, type(None)))}
        out['inputs'] = self.inputs.result(as_float(as_stored(render)), pair['source_profile'],
                                           self.image_dir / image_name, handed)
        out['metric_seconds']['inputs'] = time.perf_counter() - started


    def _own(self, out, pair, changes):
        """The person's own change for each fact: the pair's final against the untouched photo, measured in
        the render's frame exactly as a result is (checks.unstated_cap_rule reads it). Once per photo."""
        from .facts import space_of
        from .labels import Change
        if pair['own_measurement'] is None and pair['own_unresolved'] is None:
            try:
                if pair['final_path'] is None:
                    raise ValueError(pair['unresolved'] or 'no comparison image')
                stored = pair['final_stored']       # the pixels _pair decoded; decoded again only if absent
                if stored is None:
                    stored, _ = read_pixels(Path(pair['final_path']))
                final = self.meter.shrink_to(stored, pair['before'].shape[:2])
                pair['own_measurement'] = self.meter.measure(pair['before'], final, space_of(pair['source_profile']),
                                                             space_of(pair['info'].get('final_profile')))
            except Exception as error:        # noqa: BLE001  the plausible cap is then kept
                pair['own_unresolved'] = '%s: %s' % (type(error).__name__, str(error)[:200])
            finally:
                pair['final_stored'] = None         # full size: not kept once both readers have used it
        out['own_unresolved'] = pair['own_unresolved']
        if pair['own_measurement'] is not None:
            out['own_measurements'] = dict(self.meter.values(pair['own_measurement'],
                                                             [Change.from_json(c) for c in changes]))


def as_stored(pixels):
    """Float pixel values 0..1 as the 8-bit values ``write_image`` stores."""
    import numpy as np
    return np.clip(np.round(np.asarray(pixels, np.float32) * 255), 0, 255).astype(np.uint8)


def as_float(stored):
    """8-bit values as the float32 0..1 values ``read_image`` gives."""
    import numpy as np
    return stored.astype(np.float32) / np.float32(255)


def write_image(path: Path, pixels) -> Path:
    """8-bit pixel values as rendered, written whole before the name appears (another worker may write the
    same untouched photo)."""
    import os
    import numpy as np
    temporary = path.with_name('.%s.%d.tmp.npy' % (path.stem, os.getpid()))
    np.save(temporary, as_stored(pixels))
    os.replace(temporary, path)
    return path


def read_image(path: str | Path):
    """An image written by ``write_image``, as float32 0..1."""
    import numpy as np
    return as_float(np.load(path))


# --------------------------------------------------------------------------
# In the trainer
# --------------------------------------------------------------------------

def control_order(seed: int, update: int, groups: int) -> Sequence[int]:
    """For the control run: which photo's four rewards each photo of an update is paid.

    One seeded cycle through all the update's photos, so no photo keeps its own
    rewards (with two or more photos) and every photo's rewards are paid once.
    """
    order = list(range(groups))
    random.Random('reward-control|%d|%d' % (seed, update)).shuffle(order)
    source = list(range(groups))
    for position, group in enumerate(order):
        source[group] = order[(position + 1) % groups]
    return source


class ScoreImage:
    """One image handed to a model scorer: a render, or the untouched photo at the render's size.

    ``pixels()`` gives float32 RGB 0..1 as rendered (the source photo's encoding, ``profile``);
    ``srgb()`` the same brought to sRGB. Which one Cwupid and the judge should read is the scorer's
    to choose; the reward does not convert for it.
    """

    __slots__ = ('path', 'profile')

    def __init__(self, path: str | Path, profile: Optional[str]):
        self.path, self.profile = str(path), profile

    def pixels(self):
        return read_image(self.path)

    def srgb(self):
        return to_srgb(self.pixels(), self.profile)

    def __repr__(self):
        return 'ScoreImage(%r, %r)' % (self.path, self.profile)


def load_factory(spec: str, option: str) -> Callable:
    """The function a "module:function" string names."""
    import importlib
    module, _, name = str(spec).partition(':')
    if not module or not name:
        raise RewardSetupError('%s must be "module:function", got %r' % (option, spec))
    return getattr(importlib.import_module(module), name)


def load_scorers(spec: Any, context: Mapping[str, Any]):
    """The model scorers: an object with ``quality`` and/or ``judge`` (see TrainerReward), or a
    "module:function" string naming a factory that is called with ``context`` and returns one."""
    if spec is None or not isinstance(spec, str):
        return spec
    return load_factory(spec, '--reward-scorers')(dict(context))


def read_label_rows(path: str | Path) -> dict:
    """{pair_id: row} of a per-pair label file (labels.PAIR_ROW_FIELDS), JSON lines, optionally .gz."""
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    rows = {}
    with opener(path, 'rt', encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ('pair_id', 'edit_facts', 'visit'):
                if field not in row:
                    raise RewardSetupError('%s line %d has no %r' % (path, number, field))
            if row['pair_id'] in rows:
                raise RewardSetupError('%s holds pair %s twice; one request per pair per run' % (path, row['pair_id']))
            rows[row['pair_id']] = row
    return rows


def label_for(pair_id: str, visit: Optional[Mapping[str, Any]], request: Optional[str]) -> Label:
    """The label the log carries for a result. Similarity-only scoring reads none of it.

    The trainer holds a visit's request, role and wording style, not the pair's
    measured changes, so ``changes`` is empty here. Without a visit (a run on a
    request map or the placeholder request) the role is unknown: the label says
    'specific' and ``source`` says 'no-visit' so nobody takes it for a real role.
    """
    if visit is not None and visit.get('role') in ROLES:
        return Label(pair_id=pair_id, role=visit['role'], request=visit.get('request') or '',
                     wording_style=visit.get('wording_style'), source=visit.get('source'),
                     length_class=visit.get('length_class'), language=visit.get('language'), slot=visit.get('slot'))
    return Label(pair_id=pair_id, role='specific', request=request or '', source='no-visit')


class TrainerReward:
    """The run's reward: checked before the pool starts, then one ``UpdateReward`` per update."""

    def __init__(self, *, finals: str | Path, log_dir: str | Path, settings_path: Optional[str | Path] = None,
                 overrides_path: Optional[str | Path] = None, control_seed: Optional[int] = None,
                 mode: str = SIMILARITY_ONLY, cache: int = 24, labels_path: Optional[str | Path] = None,
                 scorers: Any = None, image_dir: Optional[str | Path] = None, keep_images: bool = False,
                 worker_inputs: bool = False, stream: bool = False, untouched_keep_updates: Optional[int] = 4,
                 stream_batch: int = 0):
        """Full mode (``mode='full'``) also needs ``labels_path`` (the per-pair label file), ``image_dir``
        (where workers put each render for the model scorers; memory-backed on the box) and ``scorers``,
        an object with either or both of:

            quality(images: list[ScoreImage]) -> list[{quality part: score} or None]
                parts as in the settings' quality.part_weight; called on the renders and, once per
                photo, on the untouched photo at the render's size
            judge(untouched: list[ScoreImage], results: list[ScoreImage], requests: list[str])
                -> list[level 1 to 5 or None]

        Both are called once per batch of results (a wave of an update), in the trainer process.

        ``worker_inputs`` (the trainer's --reward-worker-inputs 1): the render workers prepare the scorers'
        inputs, and the scorers are asked through three more members instead:

            worker_inputs() -> {'factory': "module:function", 'config': plain values}
                what a worker builds its preparer from: factory(config) gives an object with
                untouched(pixels, profile, stem) -> {name: path, ...} once per photo, and
                result(pixels, profile, stem, untouched) -> {name: path or plain value} per render
            quality_start(inputs: list[path]) -> ticket      (the 'quality' entry of each hand-over)
            judge_start(inputs: list[the render's hand-over], requests: list[str]) -> ticket

        A ticket has ``ready()`` and ``result()``; ``result()`` is what ``quality`` / ``judge`` return for
        the same images and waits for the card if it must. ``stream`` (--reward-stream 1) uses that: a
        batch is queued when its results are in and read when the card has answered, and the trainer's
        main thread is not held meanwhile (UpdateReward.pump). Without ``stream`` a batch is read at once.

        ``stream_batch`` (--reward-stream-batch): with ``stream``, a batch asked for is held back until this
        many results are in, or until every result still unscored is in (0: queued as soon as it is asked
        for). Fewer, larger batches cost the trainer's main thread less; a learning unit may wait longer.

        ``untouched_keep_updates``: a photo's untouched files and its cached Cwupid parts are dropped this
        many updates after its last visit (None: never, as before 26 Nov 2026, when a pass over the whole
        pool would have left 131 GB of them in memory-backed storage)."""
        if mode not in (SIMILARITY_ONLY, FULL):
            raise RewardSetupError('unknown reward mode %r' % mode)
        self.mode = mode
        self.full = mode == FULL
        self.scorers = scorers
        self.keep_images = keep_images
        self.labels, self._labels = {}, {}
        self.untouched_quality: dict = {}
        self.untouched_keep_updates = untouched_keep_updates
        self._untouched_used: dict = {}     # untouched image path -> (last update that visited it, its other files)
        self._untouched_pending: dict = {}  # untouched image path -> its Cwupid parts are being scored
        self.worker_inputs = bool(worker_inputs) and self.full
        self.stream = bool(stream) and self.full
        self.stream_batch = max(0, int(stream_batch or 0))
        if (worker_inputs or stream) and not self.full:
            raise RewardSetupError('--reward-worker-inputs and --reward-stream are for --reward full')
        if self.stream and not self.worker_inputs:
            raise RewardSetupError('--reward-stream 1 needs --reward-worker-inputs 1: only inputs prepared in '
                                   'the render workers can be queued without holding the trainer')
        if self.full:
            if labels_path is None:
                raise RewardSetupError('the full reward needs the per-pair label file (--reward-labels)')
            if image_dir is None:
                raise RewardSetupError('the full reward needs a folder for the renders (--reward-image-dir)')
            self.labels = read_label_rows(labels_path)
            Path(image_dir).mkdir(parents=True, exist_ok=True)
        self.settings = load_settings(settings_path, overrides_path)
        self.requested = requested_metrics(self.settings)
        self.finals, self.log_dir, self.control_seed = Path(finals), Path(log_dir), control_seed
        absent = missing_packages(self.requested)
        if absent:
            raise RewardSetupError(
                'the reward settings ask for %s, but %s not installed here. Install them, or give those '
                'distances weight 0 in similarity.metric_weight (the --reward-overrides file); a requested '
                'distance is never dropped silently'
                % (', '.join(sorted(absent)), '; '.join('%s needs %s' % (m, ', '.join(p)) for m, p in absent.items())))
        if not self.finals.is_dir():
            raise RewardSetupError('the comparison-image folder %s does not exist' % self.finals)
        build_metrics(self.requested)       # builds each once here, so a broken install stops the run now
        self.spec = {'finals': str(self.finals), 'settings': None if settings_path is None else str(settings_path),
                     'overrides': None if overrides_path is None else str(overrides_path), 'cache': cache,
                     'mode': mode, 'image_dir': None if image_dir is None else str(image_dir), 'inputs': None}
        if self.worker_inputs:
            describe = getattr(self.scorers, 'worker_inputs', None)
            handed = describe() if callable(describe) else None
            if not handed or not all(callable(getattr(self.scorers, name, None)) or
                                     not callable(getattr(self.scorers, name.split('_')[0], None))
                                     for name in ('quality_start', 'judge_start')):
                raise RewardSetupError('--reward-worker-inputs 1 needs model scorers that say how a render worker '
                                       'prepares their inputs (worker_inputs, quality_start, judge_start); '
                                       'these do not')
            self.spec['inputs'] = {'factory': handed['factory'], 'config': handed['config']}
        if self.full:
            from .facts import load_vendor
            load_vendor()                   # the measuring code's hashes are checked here, before the pool starts
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def preflight(self, rows: Sequence[Mapping[str, Any]], indices: Optional[Sequence[int]] = None) -> dict:
        """Every pair the run will visit must have a comparison image, before anything starts."""
        indices = range(len(rows)) if indices is None else indices
        no_sha = [i for i in indices if not rows[i].get('final_sha256')]
        if no_sha:
            raise RewardSetupError('%d manifest rows have no final_sha256 (first: row %d, pair %r)'
                                   % (len(no_sha), no_sha[0], rows[no_sha[0]].get('pair_id')))
        missing = [i for i in indices if find_final(self.finals, rows[i]['final_sha256']) is None]
        if missing:
            raise RewardSetupError(
                '%d of %d pairs have no comparison image in %s (first: row %d, final %s). Each needs '
                '<final_sha256>.jpg (the stored final) or <final_sha256>.png'
                % (len(missing), len(indices), self.finals, missing[0], rows[missing[0]]['final_sha256']))
        out = {'pairs': len(indices), 'finals': str(self.finals)}
        if self.full:
            out.update(self.preflight_full([rows[i]['pair_id'] for i in indices]))
        return out

    def preflight_full(self, pair_ids: Sequence[str], requests: Optional[Mapping[str, str]] = None) -> dict:
        """Every pair of the run has a label, its request is the one the editor is given, and a model
        scorer is supplied for every part the settings give weight to in a role the run has."""
        from .labels import checked_changes
        absent = [pid for pid in pair_ids if pid not in self.labels]
        if absent:
            raise RewardSetupError('%d of %d pairs of the run have no row in the label file (first: %s)'
                                   % (len(absent), len(pair_ids), absent[0]))
        if requests:
            differ = [pid for pid in pair_ids if pid in requests and self.label(pid).request != requests[pid]]
            if differ:
                raise RewardSetupError('%d pairs have another request in the label file than in the run\'s visits '
                                       '(first: %s)' % (len(differ), differ[0]))
        roles, checks = {}, 0
        for pid in pair_ids:
            label = self.label(pid)
            roles[label.role] = roles.get(label.role, 0) + 1
            checks += len(checked_changes(label, self.settings))
        need = self.required_scorers(roles)
        lacking = {part: roles_ for part, roles_ in need.items()
                   if not callable(getattr(self.scorers, part, None))}
        if lacking:
            raise RewardSetupError(
                'the full reward needs model scorers the run was not given: %s. The settings give these weight '
                'in roles the run has; supply them (--reward-scorers) or give them weight 0 in the settings'
                % '; '.join('%s for %s' % (part, ', '.join(sorted(r))) for part, r in sorted(lacking.items())))
        return {'roles': roles, 'measured_checks': checks, 'scorers_needed': {k: sorted(v) for k, v in need.items()}}

    def required_scorers(self, roles: Mapping[str, int]) -> Mapping[str, set]:
        """{'quality': roles whose quality weight is above 0, 'judge': roles the judge counts for}."""
        need: dict = {}
        for role in roles:
            ends = self.settings.get('weights.%s.quality' % role)
            if max(ends.values()) > 0:
                need.setdefault('quality', set()).add(role)
            if self.settings.get('judge.counts_for_role.' + role) and self.settings.get('judge.weight.' + role) > 0:
                need.setdefault('judge', set()).add(role)
        return need

    def label(self, pair_id: str) -> Label:
        """The full reward's label of a pair, from the label file."""
        from .labels import label_from_pair_row
        if pair_id not in self._labels:
            self._labels[pair_id] = label_from_pair_row(self.labels[pair_id])
        return self._labels[pair_id]

    def changes(self, pair_id: str) -> list:
        """What a worker measures on this pair's renders: its checked changes, as plain dicts."""
        from .labels import checked_changes
        return [change.to_json() for change in checked_changes(self.label(pair_id), self.settings)]

    def start_models(self, items: Sequence[Mapping[str, Any]]):
        """As ``score_models``, on inputs the render workers prepared, without waiting for the card: a
        ticket whose ``result()`` is what ``score_models`` returns for the same items. Tickets must be read
        in the order they were started (a later one may wait for an untouched photo an earlier one scores).

        items: as for ``score_models``, plus 'inputs' (the render's hand-over) and 'untouched_inputs'."""
        for item in items:
            if not item.get('inputs') or item.get('untouched_inputs') is None:
                raise RuntimeError('a result came back from the render pool without its prepared model inputs; '
                                   'the pool was not started with them (spec["reward"]["inputs"])')
        quality = getattr(self.scorers, 'quality_start', None) if callable(getattr(self.scorers, 'quality', None)) else None
        judge = getattr(self.scorers, 'judge_start', None) if callable(getattr(self.scorers, 'judge', None)) else None
        fresh, quality_ticket, judge_ticket = [], None, None
        if quality is not None and items:
            path_of = {item['untouched_image']: item['untouched_inputs']['quality'] for item in items}
            fresh = sorted(set(path_of) - set(self.untouched_quality) - set(self._untouched_pending))
            quality_ticket = quality([item['inputs']['quality'] for item in items] + [path_of[key] for key in fresh])
            for key in fresh:
                self._untouched_pending[key] = True
        if judge is not None and items:
            judge_ticket = judge([item['inputs'] for item in items], [item['request'] for item in items])
        return ModelTicket(self, list(items), fresh, quality_ticket, judge_ticket)

    def score_models(self, items: Sequence[Mapping[str, Any]]) -> list:
        """Judge grades and Cwupid parts for a batch of results, one call to each scorer.

        items: {'image', 'untouched_image', 'profile', 'request'}. Returns, per item,
        {'judge_grade', 'quality_result', 'quality_untouched'}; an absent scorer gives None."""
        if self.worker_inputs and items and all(item.get('inputs') for item in items):
            return self.start_models(items).result()
        results = [ScoreImage(item['image'], item['profile']) for item in items]
        out = [{'judge_grade': None, 'quality_result': None, 'quality_untouched': None} for _ in items]
        quality = getattr(self.scorers, 'quality', None)
        judge = getattr(self.scorers, 'judge', None)
        if callable(quality) and items:
            profile_of = {item['untouched_image']: item['profile'] for item in items}
            fresh = sorted(set(profile_of) - set(self.untouched_quality))
            images = results + [ScoreImage(path, profile_of[path]) for path in fresh]
            scores = list(quality(images))
            if len(scores) != len(images):
                raise RuntimeError('the quality scorer returned %d scores for %d images' % (len(scores), len(images)))
            for path, score in zip(fresh, scores[len(results):]):
                self.untouched_quality[path] = score
            for entry, item, score in zip(out, items, scores):
                entry['quality_result'] = score
                entry['quality_untouched'] = self.untouched_quality.get(item['untouched_image'])
        if callable(judge) and items:
            grades = list(judge([ScoreImage(item['untouched_image'], item['profile']) for item in items], results,
                                [item['request'] for item in items]))
            if len(grades) != len(items):
                raise RuntimeError('the judge returned %d grades for %d results' % (len(grades), len(items)))
            for entry, grade in zip(out, grades):
                entry['judge_grade'] = grade
        return out

    def used_untouched(self, update: int, items: Sequence[Mapping[str, Any]]) -> None:
        """Note which photos' untouched files this update read."""
        for item in items:
            others = [value for value in (item.get('untouched_inputs') or {}).values() if isinstance(value, str)]
            self._untouched_used[item['untouched_image']] = (update, others)

    def forget_untouched(self, update: int) -> int:
        """Drop the untouched files and cached Cwupid parts of photos last visited more than
        ``untouched_keep_updates`` updates ago. A later visit writes and scores them again (the worker
        checks that its files are still there)."""
        if self.untouched_keep_updates is None or self.keep_images:
            return 0
        old = [key for key, (last, _) in self._untouched_used.items() if update - last >= self.untouched_keep_updates]
        for key in old:
            _, others = self._untouched_used.pop(key)
            self.untouched_quality.pop(key, None)
            for path in [key] + others:
                Path(path).unlink(missing_ok=True)
        return len(old)

    def describe(self) -> dict:
        return {'mode': self.mode, 'settings_sha256': self.settings.sha256, 'plan_version': self.settings.plan_version,
                'worker_inputs': self.worker_inputs, 'stream': self.stream, 'stream_batch': self.stream_batch,
                'distances': list(self.requested), 'metric_weight': self.settings.get('similarity.metric_weight'),
                'metric_scale': self.settings.get('similarity.metric_scale'), 'finals': str(self.finals),
                'log_dir': str(self.log_dir), 'control_seed': self.control_seed,
                'settings_file': self.spec['settings'] or 'the package default', 'overrides_file': self.spec['overrides']}

    def write_settings(self, path: str | Path) -> Path:
        """The settings exactly as this run scores with them (overrides applied), for offline re-scoring."""
        path = Path(path)
        path.write_text(json.dumps(self.settings.document(), indent=1, sort_keys=True) + '\n', encoding='utf-8')
        return path

    def begin_update(self, update: int, groups: int, root: Callable[[int], Optional[Mapping[str, Any]]]):
        return UpdateReward(self, update, groups, root)


class ModelTicket:
    """One batch of model scoring under way (TrainerReward.start_models)."""

    def __init__(self, run: 'TrainerReward', items: list, fresh: list, quality, judge):
        self._run, self._items, self._fresh, self._quality, self._judge = run, items, fresh, quality, judge
        self._value = None
        self.wait_seconds = 0.0

    def ready(self) -> bool:
        return self._value is not None or all(t is None or t.ready() for t in (self._quality, self._judge))

    def result(self) -> list:
        if self._value is not None:
            return self._value
        run, items, fresh = self._run, self._items, self._fresh
        out = [{'judge_grade': None, 'quality_result': None, 'quality_untouched': None} for _ in items]
        if self._quality is not None:
            scores = list(self._quality.result())
            self.wait_seconds += getattr(self._quality, 'wait_seconds', 0.0)
            if len(scores) != len(items) + len(fresh):
                raise RuntimeError('the quality scorer returned %d scores for %d images'
                                   % (len(scores), len(items) + len(fresh)))
            for key, score in zip(fresh, scores[len(items):]):
                run.untouched_quality[key] = score
                run._untouched_pending.pop(key, None)
            for entry, item, score in zip(out, items, scores):
                if item['untouched_image'] in run._untouched_pending:
                    raise RuntimeError('model tickets were read out of order: the untouched photo of this result '
                                       'is scored by a batch that has not been read yet')
                entry['quality_result'] = score
                entry['quality_untouched'] = run.untouched_quality.get(item['untouched_image'])
        if self._judge is not None:
            grades = list(self._judge.result())
            self.wait_seconds += getattr(self._judge, 'wait_seconds', 0.0)
            if len(grades) != len(items):
                raise RuntimeError('the judge returned %d grades for %d results' % (len(grades), len(items)))
            for entry, grade in zip(out, grades):
                entry['judge_grade'] = grade
        self._value, self._quality, self._judge = out, None, None
        return out


class UpdateReward:
    """The rewards of one update's roots (four per photo), computed once each and logged.

    ``root(j)`` is the trainer's: None while root j's result is not known yet,
    else {'terminal', 'invalid_reason', 'final' (the pool's result or None),
    'label', 'extra'}. ``utility(i)`` is what the trainer pays root i: its own
    reward, or in a control run the reward of the same-numbered root of another
    photo.
    """

    def __init__(self, run: TrainerReward, update: int, groups: int, root: Callable):
        self.run, self.update, self.groups, self._root = run, update, groups, root
        self.control = run.control_seed is not None
        self.source = control_order(run.control_seed, update, groups) if self.control else list(range(groups))
        self._scored: dict = {}
        self._repairs: dict = {}
        self._models: dict = {}             # full mode: root -> {'judge_grade', 'quality_result', 'quality_untouched'}
        self._infos: dict = {}              # root -> what the trainer said of it, once its result is in
        self._tickets: list = []            # --reward-stream: (roots, ticket) of the batches under way, oldest first
        self._started: set = set()          # roots in a batch under way
        self.model_seconds, self.model_batches, self.model_wait_seconds = 0.0, 0, 0.0
        self.batch_times: list = []         # --reward-stream: [queued at, results, read at] per batch (perf_counter)

    # ---- which results a photo's reward reads --------------------------------

    def groups_read(self, group: int) -> Sequence[int]:
        """The photos whose results must be in before ``group`` can be paid."""
        return (group,) if self.source[group] == group else (group, self.source[group])

    def source_root(self, i: int) -> int:
        return 4 * self.source[i // 4] + i % 4

    # ---- scoring -------------------------------------------------------------

    @staticmethod
    def _measured(info: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
        if info['terminal'] not in VALID_STATUSES:
            return None
        measured = (info.get('final') or {}).get('reward')
        if measured is None:
            raise RuntimeError('a valid result came back from the render pool without its reward measurement; '
                               'the pool was not started with the reward (spec["reward"])')
        return measured

    def _parts(self, info: Mapping[str, Any], candidate: str, models: Optional[Mapping[str, Any]] = None
               ) -> Optional[RewardParts]:
        terminal = info['terminal']
        if terminal not in VALID_STATUSES + FAILED_STATUSES:
            return None                    # a held rollout: not a result, paid 0 as before
        measured = self._measured(info)
        extra = dict(info.get('extra') or {}, terminal=terminal, invalid_reason=info.get('invalid_reason'))
        if measured is not None:
            extra['worker'] = {k: v for k, v in measured.items()
                               if k not in ('distances', 'untouched_distances', 'measurements', 'own_measurements',
                                            'whole_change')}
        measured, models = measured or {}, models or {}
        return RewardParts(label=info['label'], status=terminal, candidate=candidate,
                           distances=measured.get('distances'),
                           untouched_distances=measured.get('untouched_distances'),
                           measurements=measured.get('measurements') or {},
                           own_measurements=measured.get('own_measurements') or {},
                           whole_change=measured.get('whole_change'),
                           judge_grade=models.get('judge_grade'), quality_result=models.get('quality_result'),
                           quality_untouched=models.get('quality_untouched'), extra=extra)

    def _model_item(self, info: Mapping[str, Any]) -> Optional[dict]:
        measured = self._measured(info)
        if measured is None or not measured.get('image') or not measured.get('untouched_image'):
            return None
        return {'image': measured['image'], 'untouched_image': measured['untouched_image'],
                'profile': measured.get('image_profile'), 'request': info['label'].request,
                'inputs': measured.get('inputs'), 'untouched_inputs': measured.get('untouched_inputs')}

    def _info(self, j: int):
        """What the trainer says of root j: None while its result is not in; kept once it is (a result does
        not change, and the trainer's loop asks about every root each time round)."""
        info = self._infos.get(j)
        if info is None:
            info = self._root(j)
            if info is not None:
                self._infos[j] = info
        return info

    def _collect(self, roots: int) -> tuple:
        """(roots, their model items) of every result that is in and neither scored nor being scored."""
        todo, items = [], []
        for j in range(roots):
            if j in self._models or j in self._scored or j in self._started:
                continue
            info = self._info(j)
            if info is None:
                continue
            item = self._model_item(info) if info['terminal'] in VALID_STATUSES else None
            if item is None:
                self._models[j] = {}
                continue
            todo.append(j)
            items.append(item)
        if items:
            self.run.used_untouched(self.update, items)
        return todo, items

    def _ensure_models(self, roots: int) -> None:
        """Full mode: one batch of judge and Cwupid calls for every result that is in and not scored yet.
        Returns when their scores are in (with --reward-stream, after waiting for every batch under way)."""
        started = time.perf_counter()
        if self.run.stream:
            self._start(roots)
            self._harvest(block=True)
            self.model_seconds += time.perf_counter() - started
            return
        todo, items = self._collect(roots)
        if not items:
            return
        for j, scored in zip(todo, self.run.score_models(items)):
            self._models[j] = scored
        self.model_seconds += time.perf_counter() - started
        self.model_batches += 1

    # ---- --reward-stream: batches queued on the card and read when it has answered -----------------

    def _start(self, roots: int) -> bool:
        todo, items = self._collect(roots)
        if not items:
            return False
        self._tickets.append((todo, self.run.start_models(items)))
        self._started.update(todo)
        self.model_batches += 1
        self.batch_times.append([time.perf_counter(), len(todo), None])
        return True

    def _harvest(self, block: bool = False) -> bool:
        """Read the batches the card has finished, oldest first (all of them, waiting, with ``block``)."""
        read = False
        while self._tickets and (block or self._tickets[0][1].ready()):
            todo, ticket = self._tickets.pop(0)
            for j, scored in zip(todo, ticket.result()):
                self._models[j] = scored
                self._started.discard(j)
            self.model_wait_seconds += ticket.wait_seconds
            for times in self.batch_times:
                if times[2] is None:
                    times[2] = time.perf_counter()
                    break
            read = True
        return read

    def pump(self, roots: int, need: Sequence[int] = (), eager: Optional[int] = None) -> bool:
        """--reward-stream, called by the trainer whenever it comes round: read what the card has finished;
        and when a root in ``need`` (the trainer could use its reward now) has its result in but no model
        scores under way, queue one batch for every result that is in, as ``_ensure_models`` batches them.
        With ``eager`` a batch is also queued once that many results are in and unscored, whether or not a
        learning pass is asking yet (--reward-stream-eager; and a scan, which has no learning pass to ask):
        the queueing then happens while the trainer would otherwise wait for final renders, instead of all
        at once when the first whole unit is in. Never waits. True when it read or queued something."""
        if not self.run.stream:
            return False
        started = time.perf_counter()
        progressed = self._harvest()

        def unscored(j):
            return j not in self._models and j not in self._scored and j not in self._started
        wanted = any(unscored(j) for j in need)
        if wanted and self.run.stream_batch:
            waiting = [self._info(j) is not None for j in range(roots) if unscored(j)]
            wanted = sum(waiting) >= self.run.stream_batch or all(waiting)
        if not wanted and eager:
            wanted = sum(1 for j in range(roots) if unscored(j) and self._info(j) is not None) >= eager
        if wanted:
            progressed = self._start(roots) or progressed
        self.model_seconds += time.perf_counter() - started
        return progressed

    def models_in(self, roots: Sequence[int]) -> bool:
        """Whether these roots' rewards can be read without waiting for the card (always, without --reward-stream:
        the first read then scores them)."""
        if not self.run.stream:
            return True
        return all(j in self._models or j in self._scored for j in roots)

    def batches_under_way(self) -> int:
        return len(self._tickets)

    def batch_ready(self) -> bool:
        return bool(self._tickets) and self._tickets[0][1].ready()

    def _score(self, j: int):
        if j not in self._scored:
            info = self._info(j)
            if info is None:
                return None
            models = None
            if self.run.full:
                if j not in self._models:
                    self._ensure_models(4 * self.groups)
                models = self._models.get(j)
            parts = self._parts(info, DRAW, models)
            self._scored[j] = (parts, None if parts is None else score_parts(parts, self.run.settings, self.run.mode))
        return self._scored[j]

    def own_utility(self, j: int) -> Optional[float]:
        """Root j's own reward; None while its result is not known."""
        scored = self._score(j)
        if scored is None:
            return None
        return 0.0 if scored[1] is None else scored[1].utility

    def utility(self, i: int) -> float:
        """What the trainer pays root i. NaN only while the result it reads is not in yet (a control
        run, asked too early); the trainer waits for ``groups_read`` before it uses the value."""
        value = self.own_utility(self.source_root(i))
        return math.nan if value is None else value

    def repair_utility(self, k: int, info: Mapping[str, Any]) -> float:
        """A repair attempt's own reward (never shuffled)."""
        if k not in self._repairs:
            models = None
            if self.run.full:
                item = self._model_item(info) if info['terminal'] in VALID_STATUSES else None
                if item is not None:
                    self.run.used_untouched(self.update, [item])
                    if self.run.stream:
                        self._harvest(block=True)       # tickets are read in order: none may be left behind this one
                models = self.run.score_models([item])[0] if item is not None else {}
            parts = self._parts(info, REPAIR, models)
            self._repairs[k] = (parts, None if parts is None else score_parts(parts, self.run.settings, self.run.mode))
        result = self._repairs[k][1]
        return 0.0 if result is None else result.utility

    # ---- the update's log and summary ----------------------------------------

    def finish(self, roots: int) -> dict:
        """Write this update's log (one line per result, every raw part) and return its summary."""
        path = self.run.log_dir / ('reward_%06d.jsonl.gz' % self.update)
        lines, own, paid, distances, untouched, closer, unresolved, held, seconds = [], [], [], [], [], [], 0, 0, []
        input_seconds = []
        for j in range(roots):
            scored = self._score(j)
            if scored is None or scored[0] is None:
                held += 1
                continue
            parts, result = scored
            record = log_record(parts, result)
            record['raw']['extra'].update(update=self.update, group=j // 4, root=j % 4,
                                          paid_utility=self.own_utility(self.source_root(j)),
                                          reward_from_group=self.source[j // 4], control=self.control)
            lines.append(record)
            own.append(result.utility)
            if record['raw']['extra']['paid_utility'] is not None:
                paid.append(record['raw']['extra']['paid_utility'])
            if parts.valid:
                unresolved += bool(result.unresolved)
                worker = parts.extra.get('worker') or {}
                if worker.get('seconds') is not None:
                    seconds.append(worker['seconds'])
                if (worker.get('metric_seconds') or {}).get('inputs') is not None:
                    input_seconds.append(worker['metric_seconds']['inputs'])
                if result.parts.get('D') is not None:
                    distances.append(result.parts['D'])
                if result.parts.get('D_untouched') is not None:
                    untouched.append(result.parts['D_untouched'])
                if result.parts.get('closer_than_untouched') is not None:
                    closer.append(result.parts['closer_than_untouched'])
        for k in sorted(self._repairs):
            parts, result = self._repairs[k]
            if parts is not None:
                record = log_record(parts, result)
                record['raw']['extra'].update(update=self.update, repair=k)
                lines.append(record)
        with gzip.open(path, 'wt', encoding='utf-8', compresslevel=3) as handle:
            for record in lines:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
        checks = [check['passed'] for record in lines for check in record['scored']['checks']]
        if self.run.full and not self.run.keep_images:
            for record in lines:            # the renders and their prepared inputs were for the model scorers
                worker = record['raw']['extra'].get('worker') or {}
                for used in [worker.get('image')] + list((worker.get('inputs') or {}).values()):
                    if isinstance(used, str):
                        Path(used).unlink(missing_ok=True)
            self.run.forget_untouched(self.update)      # the untouched photos stay for a few updates

        def mean(values):
            return math.fsum(values) / len(values) if values else None
        return {'log': path.name, 'results': len(lines), 'held': held, 'valid_unresolved': unresolved,
                'mean_reward': mean(own), 'mean_paid': mean(paid), 'mean_D': mean(distances),
                'mean_D_untouched': mean(untouched), 'closer_than_untouched': mean(closer),
                'worker_seconds_per_result': mean(seconds), 'control': self.control,
                'mode': self.run.mode, 'checks': len(checks), 'checks_passed': mean([float(c) for c in checks]),
                'model_seconds': self.model_seconds if self.run.full else None,
                'model_wait_seconds': self.model_wait_seconds if self.run.stream else None,
                'model_batches': self.model_batches if self.run.full else None,
                'worker_input_seconds_per_result': mean(input_seconds) if self.run.worker_inputs else None,
                'settings_sha256': self.run.settings.sha256}


def _main(argv: Optional[Sequence[str]] = None) -> int:
    """python -m training.fast.reward.pool_reward prepare --stored DIR --out DIR [--long-edge N]

    Makes the smaller comparison images from a folder of stored finals (<final_sha256>.jpg).
    """
    import argparse
    parser = argparse.ArgumentParser(description='Prepare the comparison-image folder for the similarity reward.')
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare', help='write smaller PNG copies of stored finals, colour profile kept')
    prepare.add_argument('--stored', type=Path, required=True, help='folder of stored finals named <final_sha256>.jpg')
    prepare.add_argument('--out', type=Path, required=True)
    prepare.add_argument('--long-edge', type=int, required=True, help='long edge of the copies, in pixels')
    args = parser.parse_args(argv)
    done = 0
    for source in sorted(args.stored.glob('*.jpg')):
        target = args.out / (source.stem + '.png')
        if not target.exists():
            prepare_final(source, target, args.long_edge)
            done += 1
    print(json.dumps({'written': done, 'out': str(args.out)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
