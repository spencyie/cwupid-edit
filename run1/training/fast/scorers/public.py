"""The compliance judge and a stand-in quality model, for rl_train's ``--reward-scorers`` factory.

Added for the public release. Run 1 loaded ``training.fast.scorers.trainer:load``, which scored quality with Cwupid
1.2, a private photo-quality model that is not released. This factory keeps the same interface (see trainer.py's
docstring, and reward/pool_reward.py near ``quality_start``) with one change: quality comes from ``UnchangedQuality``,
which gives every image the same scores. The quality gain of every edit is then 0, so the reward's quality value Q is
``quality.unchanged_value`` (0.5 in reward/settings.json), and the paid term is 0.5 x gate1 x gate2: it still rewards
doing what was asked (gate 1) and staying near the person's edit (gate 2), but no longer rewards a better-looking photo.

To use an aesthetic model of your own, replace ``UnchangedQuality.parts_for`` with one that returns, per image, a value
for each name in reward/settings.json ``quality.part_weight`` (higher is better, in standard-deviation units).

Config (--reward-scorer-config), the judge entries of run 1's own config:

    {"judge": {"judge": "JUDGE.pt", "model_dir": "<Qwen3.5-4B>", "pin_dir": "<Qwen3.5-4B>", "fla_path": null,
               "device": "cuda:0", "batch": 16}}
"""
from __future__ import annotations

from pathlib import Path

from . import images, prepared
from .judge_score import QUALIFYING_BATCH, JudgeScorer


class Done:
    """A ticket that is already answered (pending.py's interface)."""

    wait_seconds = 0.0

    def __init__(self, value):
        self._value = value

    def ready(self) -> bool:
        return True

    def result(self):
        return self._value


class UnchangedQuality:
    """Every image gets the same score on every quality part, so every quality gain is 0."""

    def __init__(self, part_names):
        self.part_names = tuple(part_names)

    def parts_for(self, image) -> dict:
        return {name: 0.0 for name in self.part_names}


class PublicScorers:
    def __init__(self, quality, judge, batch, *, worker_config=None):
        self._quality, self._judge, self._judge_batch = quality, judge, batch
        self._worker_config = worker_config

    def quality(self, images_to_score):
        return [self._quality.parts_for(photo) for photo in images_to_score]

    def judge(self, untouched, results, requests):
        """As trainer.ModelScorers.judge: both photos after the stored-file step, graded in batches."""
        from PIL import Image
        levels = []
        for start in range(0, len(requests), self._judge_batch):
            photos = {}

            def stored(photo):
                if photo.path not in photos:
                    rgb = images.stored_pixels(photo.pixels(), images.STORED_JPEG_QUALITY)
                    photos[photo.path] = Image.fromarray(rgb)
                return photos[photo.path]

            stop = min(len(requests), start + self._judge_batch)
            triples = [(stored(untouched[i]), stored(results[i]), requests[i]) for i in range(start, stop)]
            levels.extend(self._judge.grade_many(triples, batch=self._judge_batch))
        return levels

    def worker_inputs(self):
        if self._worker_config is None:
            return None
        return {'factory': prepared.FACTORY, 'config': self._worker_config}

    def quality_start(self, inputs):
        return Done([self._quality.parts_for(path) for path in inputs])

    def judge_start(self, inputs, requests):
        rows = [{'pixel_values': prepared.read_array(item['judge']), 'grid': item['judge_grid'], 'request': request}
                for item, request in zip(inputs, requests)]
        return self._judge.start_prepared(rows, batch=self._judge_batch)


def resolve_device(device: str) -> str:
    """'auto' is the GPU when there is one and the CPU otherwise (as cwupid_score.resolve_device)."""
    if device != 'auto':
        return device
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load(context):
    """rl_train calls this once with {'config', 'settings', 'device', 'worker_inputs', ...}."""
    from .judge_inputs import IMAGE_EDGE
    config = context.get('config')
    if not isinstance(config, dict) or 'judge' not in config:
        raise ValueError('the public scorer needs --reward-scorer-config with a judge object')
    judge = config['judge']
    device = resolve_device(str(judge.get('device', context['device'])))
    batch = int(judge.get('batch', QUALIFYING_BATCH))
    if batch < 1:
        raise ValueError('judge.batch must be positive')
    h1b = JudgeScorer.load(judge=Path(judge['judge']), model_dir=Path(judge['model_dir']),
                           pin_dir=Path(judge['pin_dir']), fla_path=judge.get('fla_path'), device=device)
    quality = UnchangedQuality(context['settings'].get('quality.part_weight'))
    worker_config = None
    if context.get('worker_inputs'):
        worker_config = {'jpeg_quality': images.STORED_JPEG_QUALITY, 'cwupid': None,
                         'judge': {'pin_dir': str(judge['pin_dir']),
                                   'max_pixels': int(judge.get('image_edge', IMAGE_EDGE)) ** 2}}
    return PublicScorers(quality, h1b, batch, worker_config=worker_config)
