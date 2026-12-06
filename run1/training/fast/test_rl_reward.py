"""CPU check of --reward similarity through rl_train.run on the tiny model (inline render pool).

- a run pays each valid sampled edit 2 + F from the render pool's measurement against the pair's
  comparison image, and 0 for an invalid or stopped edit; every result is in the update's log,
  and re-scoring the log reproduces what was paid
- the control run (--reward-control-seed) pays each photo another photo's four rewards
- the default run (--reward valid) is untouched: no reward log, no measurement

The reward's own arithmetic and the pool worker's measuring are tested without a renderer in
training/fast/reward/ (test_pool_reward.py).

Run: python -B -m unittest training.fast.test_rl_reward
"""
from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.fast import test_support as ts

AVAILABLE = ts.available()
CIEDE_ONLY = {'similarity.metric_weight': {'ciede2000': 1.0, 'flip': 0.0, 'lpips': 0.0},
              'similarity.metric_scale': {'ciede2000': 6.0, 'flip': 0.12, 'lpips': 0.15}}


def _hooks(work, n, args, inline=True):
    from training.fast.test_rl_train import Hooks

    class RewardHooks(Hooks):
        """The shared test hooks, with a comparison image per pair and the reward in the pool spec."""

        def load(self):
            meta, files, records, rows = super().load()
            return meta, files, records, [dict(row, final_sha256='fin%d' % i) for i, row in enumerate(rows)]

        def pool(self, rows, n_records):
            from training.fast.pool import InlinePool, RenderPool
            f = ts.frame()
            spec = ts.pool_spec()
            if getattr(args, 'reward_spec', None):
                spec['reward'] = args.reward_spec
            pool = InlinePool(spec, renderer=f['renderer'], schema=f['schema']) if self.inline \
                else RenderPool(2, spec)
            for i in range(n_records):
                path = self.work / ('src%d.npy' % i)
                np.save(path, self.sources[i])
                pool.register('p%d' % i, path)
            return pool

    return RewardHooks(work, n, full=True, inline=inline)


def _run(work, n=3, inline=True, **options):
    from training.fast import rl_train
    from training.fast.test_rl_train import _full_args
    finals = work / 'finals'
    finals.mkdir(exist_ok=True)
    for i in range(n):
        # the "person's edit": the photo, a little brighter and warmer
        np.save(finals / ('fin%d.npy' % i), np.clip(ts.source_image(48, 64, seed=i) * 1.15 + [.03, 0., -.03], 0, 1)
                .astype(np.float32))
    overrides = work / 'overrides.json'
    overrides.write_text(json.dumps(CIEDE_ONLY))
    base = dict(updates=2, groups=n, repairs=False, reward='similarity', reward_finals=finals,
                reward_overrides=overrides, reward_settings=None, reward_log=None, reward_control_seed=None,
                reward_labels=None, reward_scorers=None, reward_image_dir=None, reward_keep_images=False)
    base.update(options)
    args = _full_args(work, **base)
    return rl_train.run(args, _hooks(work, n, args, inline)), args


def _log(work, update, folder='run/reward_log'):
    with gzip.open(work / folder / ('reward_%06d.jsonl.gz' % update), 'rt') as handle:
        return [json.loads(line) for line in handle]


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class SimilarityReward(unittest.TestCase):
    def test_a_run_pays_similarity_and_logs_every_result(self):
        from training.fast.reward import Settings, rescore
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            report, _ = _run(work)
            self.assertEqual(report['reward']['mode'], 'similarity_only')
            self.assertEqual(report['reward']['distances'], ['ciede2000'])
            self.assertEqual(report['reward']['pairs'], 3)
            settings = Settings.load(work / 'run/REWARD_SETTINGS.json')
            self.assertEqual(settings.sha256, report['reward']['settings_sha256'])
            self.assertEqual(settings.get('similarity.metric_scale')['ciede2000'], 6.0)
            self.assertEqual(len(report['updates']), 2)
            for update, entry in enumerate(report['updates']):
                lines = _log(work, update)
                summary = entry['reward']
                self.assertEqual(summary['log'], 'reward_%06d.jsonl.gz' % update)
                self.assertEqual(len(lines) + summary['held'], 12)
                paid = []
                for line in lines:
                    raw, scored = line['raw'], line['scored']
                    if raw['status'] == 'complete':
                        d = raw['distances']['ciede2000']
                        self.assertGreater(d, 0.0)
                        self.assertAlmostEqual(scored['U'], 2 + math.exp(-d / 6.0))
                        self.assertIsNone(raw['distances']['flip'])
                        self.assertGreater(raw['untouched_distances']['ciede2000'], 0.0)
                        self.assertEqual(raw['extra']['worker']['final_file'], 'fin%d.npy' % raw['extra']['record_index'])
                        # the renderer emits a 512-pixel long edge whatever the source's size; the
                        # comparison image (48 x 64 here) is resized to the render
                        self.assertEqual(raw['extra']['worker']['render_shape'], [384, 512])
                        self.assertEqual(raw['extra']['worker']['final_stored_shape'], [48, 64])
                    else:
                        self.assertIn(raw['status'], ('invalid', 'stopped'))
                        self.assertEqual(scored['U'], 0.0)
                    self.assertEqual(raw['extra']['paid_utility'], scored['U'])
                    self.assertEqual(raw['label']['source'], 'no-visit')      # this harness has no visit files
                    paid.append(scored['U'])
                if summary['held'] == 0:
                    self.assertAlmostEqual(entry['mean_utility'], sum(paid) / len(paid))
                again = list(rescore.rescore_records(lines, settings, 'similarity_only'))
                self.assertEqual(rescore.summary(again)['changed'], 0)
            statuses = {line['raw']['status'] for update in range(2) for line in _log(work, update)}
            self.assertIn('complete', statuses)

    def test_the_control_run_pays_each_photo_another_photos_rewards(self):
        from training.fast.reward.pool_reward import control_order
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            report, _ = _run(work, updates=1, reward_control_seed=4, reward_log=work / 'control_log')
            self.assertEqual(report['reward']['control_seed'], 4)
            lines = _log(work, 0, folder='control_log')
            self.assertTrue(report['updates'][0]['reward']['control'])
            order = control_order(4, 0, 3)
            own = {(line['raw']['extra']['group'], line['raw']['extra']['root']): line['scored']['U'] for line in lines}
            self.assertEqual(len(own), 12)
            for (group, root), _ in own.items():
                line = next(l for l in lines if (l['raw']['extra']['group'], l['raw']['extra']['root']) == (group, root))
                self.assertEqual(line['raw']['extra']['reward_from_group'], order[group])
                self.assertEqual(line['raw']['extra']['paid_utility'], own[(order[group], root)])
            self.assertAlmostEqual(report['updates'][0]['mean_utility'], sum(own.values()) / 12)

    def test_worker_processes_measure_and_return_the_raw_parts(self):
        """The real pool: two spawned worker processes, each with its own renderer and its own
        measuring object; the spec, the task and the result all cross the process boundary."""
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            report, _ = _run(work, updates=1, inline=False)
            lines = _log(work, 0)
            valid = [line for line in lines if line['raw']['status'] == 'complete']
            self.assertTrue(valid)
            for line in valid:
                self.assertGreater(line['raw']['distances']['ciede2000'], 0.0)
                self.assertAlmostEqual(line['scored']['U'], 2 + math.exp(-line['raw']['distances']['ciede2000'] / 6.0))
            self.assertEqual(report['updates'][0]['reward']['valid_unresolved'], 0)

    def test_the_control_run_refuses_repairs(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                _run(Path(folder), updates=1, repairs=True, reward_control_seed=4)

    def test_a_pair_without_its_comparison_image_stops_the_run_before_it_starts(self):
        from training.fast.reward.pool_reward import RewardSetupError
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / 'finals').mkdir()
            from training.fast import rl_train
            from training.fast.test_rl_train import _full_args
            args = _full_args(work, updates=1, groups=3, repairs=False, reward='similarity',
                              reward_finals=work / 'finals', reward_overrides=None, reward_settings=None,
                              reward_log=None, reward_control_seed=None)
            (work / 'overrides.json').write_text(json.dumps(CIEDE_ONLY))
            args.reward_overrides = work / 'overrides.json'
            with self.assertRaises(RewardSetupError):
                rl_train.run(args, _hooks(work, 3, args))

    def test_the_default_reward_is_unchanged(self):
        from training.fast import rl_train
        from training.fast.test_rl_train import _full_args
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            args = _full_args(work, updates=1, groups=3, repairs=False)
            report = rl_train.run(args, _hooks(work, 3, args))
            self.assertEqual(report['reward'], {'mode': 'valid'})
            self.assertIsNone(report['updates'][0]['reward'])
            self.assertFalse((work / 'run/reward_log').exists())
            self.assertIn(report['updates'][0]['mean_utility'], [k / 12 for k in range(13)])



def _full_run(work, n=3, scorers='fake', **options):
    """--reward full on the tiny model: every pair asks for "brighter" (its final is brighter)."""
    from training.fast.reward.test_pool_reward import FakeScorers
    rows = []
    for i in range(n):
        rows.append({'pair_id': str(i),
                     'edit_facts': [{'id': 'N1', 'scope': {'type': 'whole'}, 'attribute': 'lightness', 'direction': 1,
                                     'tier': 'strong', 'weight': 3}],
                     'notes': [{'n': 1, 'facts': ['N1']}],
                     'visit': {'role': 'specific', 'wording_style': 'plain', 'source': 'luna', 'slot': 'D',
                               'request': 'brighter please', 'measured_facts': ['N1']}})
    labels = work / 'labels.jsonl'
    labels.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    fake = FakeScorers() if scorers == 'fake' else scorers
    report, args = _run(work, n, reward='full', reward_labels=labels, reward_scorers=fake,
                        reward_image_dir=work / 'images', reward_keep_images=False, **options)
    return report, fake


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class FullReward(unittest.TestCase):
    def test_a_full_run_pays_checks_judge_and_quality(self):
        from training.fast.reward import Settings, rescore
        from training.fast.reward.formula import score_parts
        from training.fast.reward.parts import parts_from_record
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            report, scorers = _full_run(work, updates=1)
            self.assertEqual(report['reward']['mode'], 'full')
            self.assertEqual(report['reward']['roles'], {'specific': 3})
            settings = Settings.load(work / 'run/REWARD_SETTINGS.json')
            lines = _log(work, 0)
            valid = [line for line in lines if line['raw']['status'] == 'complete']
            self.assertTrue(valid)
            for line in valid:
                raw = line['raw']
                self.assertIsNotNone(raw['measurements']['N1'])
                self.assertEqual(raw['judge_grade'], 4.5)
                self.assertEqual(set(raw['quality_result']), {'aesthetic_appeal', 'para_look'})
                self.assertIsNotNone(raw['quality_untouched'])
                self.assertEqual(line['scored']['mode'], 'full')
                self.assertEqual(len(line['scored']['checks']), 1)
                self.assertAlmostEqual(line['scored']['U'], score_parts(parts_from_record(line), settings, 'full').utility)
            summary = report['updates'][0]['reward']
            self.assertGreaterEqual(summary['model_batches'], 1)
            self.assertLessEqual(summary['model_batches'], 2)              # one per wave, not one per draw
            self.assertEqual(sum(scorers.judge_calls), len(valid))
            self.assertEqual(list((work / 'images').glob('u*.npy')), [])     # renders deleted after the update
            again = list(rescore.rescore_records(lines, settings, 'full'))
            self.assertEqual(rescore.summary(again)['changed'], 0)

    @staticmethod
    def _paid(work, updates):
        """Every result of a run's reward logs: who it is, the edit's size, and everything it was paid for."""
        rows = []
        for update in range(updates):
            for line in _log(work, update):
                raw, extra = line['raw'], line['raw']['extra']
                rows.append((extra['update'], extra['group'], extra['root'], raw['status'], extra['decisions'],
                             line['scored']['U'], raw['judge_grade'], raw['quality_result'], raw['quality_untouched'],
                             raw['distances'], raw['measurements']))
        return rows

    def test_worker_inputs_and_streaming_pay_what_the_pilot_path_pays(self):
        """The same seed three ways: as the pilot rungs ran, with the scorers' inputs prepared in the pool
        (--reward-worker-inputs), and with the model passes queued as well (--reward-stream). The fake
        scorers answer from the pixels alone, so every result must be paid the same to the last bit."""
        from training.fast.reward.test_pool_reward import StreamScorers
        paid, reports = {}, {}
        for name, options in (('pilot', {}), ('inputs', dict(reward_worker_inputs=1)),
                              ('stream', dict(reward_worker_inputs=1, reward_stream=1, pool_balance=1, timeline=1,
                                              timing_every=2)),
                              ('eager', dict(reward_worker_inputs=1, reward_stream=1, reward_stream_eager=3,
                                             reward_stream_batch=2))):
            with tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                scorers = StreamScorers()
                reports[name], _ = _full_run(work, updates=2, scorers=scorers, **options)
                paid[name] = self._paid(work, 2)
                if name == 'pilot':
                    self.assertTrue(scorers.quality_calls and not scorers.started)       # scored on the caller
                else:
                    self.assertTrue(scorers.started and not scorers.quality_calls)       # scored from the hand-over
                    self.assertFalse(any((work / 'images').glob('u*')))                  # renders and inputs deleted
                self.assertTrue((work / 'run/RL_TIMING.json').exists())
        self.assertTrue(paid['pilot'] and any(row[3] == 'complete' for row in paid['pilot']))
        self.assertEqual(paid['inputs'], paid['pilot'])
        self.assertEqual(paid['stream'], paid['pilot'])
        self.assertEqual(paid['eager'], paid['pilot'])
        self.assertEqual((reports['stream']['reward']['worker_inputs'], reports['stream']['reward']['stream']),
                         (True, True))
        for name in ('inputs', 'stream', 'eager'):
            for a, b in zip(reports[name]['updates'], reports['pilot']['updates']):
                self.assertEqual(a['terminals'], b['terminals'])
                self.assertEqual(a['mean_utility'], b['mean_utility'])
                self.assertAlmostEqual(a['loss'], b['loss'], places=9)
        entry = reports['stream']['updates'][0]
        self.assertIsNotNone(entry['reward']['model_wait_seconds'])
        timeline = entry['timeline']
        self.assertEqual(len(timeline['rollout_end']), 12)
        self.assertTrue(timeline['model_batches'] and all(read is not None for _, _, read in timeline['model_batches']))
        self.assertEqual(sum(n for _, n, _ in timeline['model_batches']),
                         sum(row[3] == 'complete' and row[0] == 0 for row in paid['stream']))
        self.assertTrue(any(task[0] == 'final_reward' for task in timeline['pool_tasks']))
        self.assertNotIn('timeline', reports['pilot']['updates'][0])

    def test_worker_processes_prepare_the_inputs(self):
        """Two real worker processes, dealt the photos (--pool-balance), prepare the inputs and the stream reads them."""
        from training.fast.reward.test_pool_reward import StreamScorers
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            scorers = StreamScorers()
            report, _ = _full_run(work, updates=2, scorers=scorers, inline=False, reward_worker_inputs=1,
                                  reward_stream=1, pool_balance=1, timeline=1)
            lines = _log(work, 0)
            valid = [line for line in lines if line['raw']['status'] == 'complete']
            self.assertTrue(valid)
            for line in valid:
                worker = line['raw']['extra']['worker']
                self.assertTrue(worker['inputs']['quality'].endswith('.q.npy'))
                self.assertIn('inputs', worker['metric_seconds'])
                self.assertIsNotNone(line['raw']['quality_result'])
                self.assertEqual(line['raw']['judge_grade'], 4.5)
            self.assertTrue(report['pool_balance'])
            pids = {task[2] for task in report['updates'][0]['timeline']['pool_tasks']}
            self.assertEqual(len(pids), 2)                           # three photos over both workers
            self.assertIsNotNone(report['updates'][0]['reward']['worker_input_seconds_per_result'])

    def test_a_full_run_without_scorers_refuses_to_start(self):
        from training.fast.reward.pool_reward import RewardSetupError
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RewardSetupError) as caught:
                _full_run(Path(folder), updates=1, scorers=None)
            self.assertIn('quality for specific', str(caught.exception))

if __name__ == '__main__':
    unittest.main()
