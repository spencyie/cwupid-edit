"""The two model scorers' inputs, prepared in the render worker that holds the render.

In rung B (26 Nov 2026) the judge and Cwupid step took 9.0 of each update's 18.9 seconds on the trainer's
main thread, and about two thirds of that was not model work: per image, the stored-file JPEG step, the
Display P3 conversion, a PNG file and cwupid12_transform.pixels for Cwupid, and the base model's image
processor for the judge. A render worker already holds the render and is idle for most of an update, so with
the trainer's ``--reward-worker-inputs 1`` it runs those steps and hands over the arrays the models take.

Nothing here is a second implementation. Every step calls the function the trainer-side path calls
(images.stored_pixels, images.display_p3_to_srgb8, icc_srgb.open_rgb, cwupid12_transform.pixels,
judge_inputs.image_inputs), on the same values, in the same order; test_prepared.py holds the two paths
against each other array for array, and ModelScorers checks one triple against its own path when it loads.

What a worker hands over, as files in the reward's image folder (memory-backed on the box):

    <stem>.cw.npy   float32 [1, 3, H, W]: what cwupid12_transform.pixels returns for the image
    <stem>.jg.npy   float32 [patches, 1536]: the image processor's pixel values of (untouched, result)

and, in the task's result, each file's path and the judge's grid ([[1, h, w], [1, h, w]]).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

from . import images, judge_inputs

P3 = 'Display P3'                 # reward.pool_reward.P3; repeated so a worker need not import that module here
FACTORY = 'training.fast.scorers.prepared:worker'
CWUPID_SUFFIX, JUDGE_SUFFIX = '.cw.npy', '.jg.npy'


def load_transform(repo, expect_sha256: Optional[str] = None):
    """cwupid12_transform.py of the product checkout, loaded by path. With ``expect_sha256`` (the serving
    binding's TRANSFORM_SHA256) a file with other bytes is refused, as the service refuses it."""
    path = Path(repo) / 'cwupid12_transform.py'
    if not path.is_file():
        raise FileNotFoundError('cwupid12_transform.py is not in %s' % repo)
    if expect_sha256 is not None:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expect_sha256:
            raise ValueError('%s hashes to %s..., not the bound transform (%s...)' % (path, actual[:12], expect_sha256[:12]))
    spec = importlib.util.spec_from_file_location('scorers_cwupid12_transform', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cwupid_pixels(stored8, profile, *, icc_srgb, transform, long_side, processor, tmp):
    """The tensor Cwupid's backbone is given for 8-bit pixels that have been through the stored-file step:
    CwupidScorer.score_pixels from its colour conversion on, and the first line of service.native_scores."""
    from PIL import Image
    rgb8 = images.display_p3_to_srgb8(stored8, icc_srgb) if profile == P3 else stored8
    try:
        rgb = icc_srgb.open_rgb(Image.fromarray(rgb8))
        rgb.save(tmp, format='PNG', compress_level=1)
        pixel, _ = transform.pixels(str(tmp), long_side, processor)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return pixel


def write_array(path: Path, array) -> str:
    """Written whole before the name appears: the trainer may look for the file as soon as the task returns."""
    import numpy as np
    temporary = path.with_name('.%s.%d.tmp.npy' % (path.name, os.getpid()))
    np.save(temporary, np.ascontiguousarray(array))
    os.replace(temporary, path)
    return str(path)


class WorkerInputs:
    """One per render worker. ``config`` is ModelScorers.worker_inputs()['config'] (plain values only):

        {'jpeg_quality': 95,
         'cwupid': {'repo', 'open_items', 'transform_sha256', 'long_side', 'processor'} or None,
         'judge': {'pin_dir', 'max_pixels'} or None}
    """

    def __init__(self, config: Mapping[str, Any]):
        self.jpeg_quality = config.get('jpeg_quality', images.STORED_JPEG_QUALITY)
        self.cwupid, self.judge = config.get('cwupid'), config.get('judge')
        if self.cwupid:
            self.icc_srgb = images.load_icc_srgb(self.cwupid.get('open_items'))
            self.transform = load_transform(self.cwupid['repo'], self.cwupid.get('transform_sha256'))
            folder = Path('/dev/shm' if os.path.isdir('/dev/shm') else tempfile.gettempdir())
            self._tmp = folder / ('cwupid_inputs_%d_%d.png' % (os.getpid(), id(self)))
        if self.judge:
            self.image_processor, self.merge = judge_inputs.load_image_processor(self.judge['pin_dir'])
            self.max_pixels = int(self.judge['max_pixels'])

    def stored(self, pixels):
        """8-bit pixels after the stored-file step: what both scorers start from."""
        return images.stored_pixels(pixels, self.jpeg_quality)

    def _cwupid(self, stored8, profile, stem: Path) -> Optional[str]:
        if not self.cwupid:
            return None
        pixel = cwupid_pixels(stored8, profile, icc_srgb=self.icc_srgb, transform=self.transform,
                              long_side=self.cwupid['long_side'], processor=self.cwupid['processor'], tmp=self._tmp)
        return write_array(Path(str(stem) + CWUPID_SUFFIX), pixel.numpy())

    def untouched(self, pixels, profile, stem) -> dict:
        """Once per photo. ``pixels`` are float32 0..1 as rendered (what ScoreImage.pixels gives). Returns
        {'quality': path of the photo's Cwupid input or None, 'stored': its 8-bit stored-file pixels}."""
        stored8 = self.stored(pixels)
        return {'quality': self._cwupid(stored8, profile, Path(stem)), 'stored': stored8}

    def result(self, pixels, profile, stem, untouched: Mapping[str, Any]) -> dict:
        """Once per valid render. Returns what the trainer's scorers read instead of the image:
        {'quality': path, 'judge': path, 'judge_grid': [[t, h, w], [t, h, w]]} (None where not asked for)."""
        from PIL import Image
        stored8 = self.stored(pixels)
        out = {'quality': self._cwupid(stored8, profile, Path(stem)), 'judge': None, 'judge_grid': None}
        if self.judge:
            values, grid, _ = judge_inputs.image_inputs(
                self.image_processor, self.merge, self.max_pixels,
                Image.fromarray(untouched['stored']), Image.fromarray(stored8))
            out['judge'] = write_array(Path(str(stem) + JUDGE_SUFFIX), values.numpy())
            out['judge_grid'] = grid.tolist()
        return out


def worker(config: Mapping[str, Any]) -> WorkerInputs:
    """The factory a render worker calls (reward.pool_reward.WorkerReward, spec['inputs'])."""
    return WorkerInputs(config)


def read_array(path):
    """A handed-over array as a torch tensor (one host copy)."""
    import numpy as np
    import torch
    return torch.from_numpy(np.load(path))
