"""CPU tests of the similarity reward's pool half and trainer half. Tiny synthetic images only.

No renderer and no model: the pool worker's measuring object and the trainer's
scoring object are driven directly. The run through rl_train itself is in
training/fast/test_rl_reward.py.

Run: python -m unittest training.fast.reward.test_pool_reward
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from . import pool_reward, rescore
from .adapters import Ciede2000, p3_to_srgb
from .formula import SIMILARITY_ONLY
from .labels import Change, Label
from .settings import DEFAULT_PATH, Settings
from .test_support import DEFAULT as S

CIEDE_ONLY = {'similarity.metric_weight': {'ciede2000': 1.0, 'flip': 0.0, 'lpips': 0.0}}
FAKE_P3 = b'not a real profile, but it says Display P3 as a real one does'


def picture(height=24, width=32, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    base = np.stack([.2 + .5 * x / width, .15 + .6 * y / height, .4 + .1 * x / width], -1)
    return np.clip(base + .03 * rng.standard_normal(base.shape).astype(np.float32), 0, 1).astype(np.float32)


def save_png(path, pixels, icc=None):
    from PIL import Image
    Image.fromarray(np.clip(np.round(pixels * 255), 0, 255).astype(np.uint8)).save(path, 'PNG', icc_profile=icc)


def as_stored(path):
    return pool_reward.read_pixels(Path(path))[0]


class Folder(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.work = Path(self._folder.name)
        self.finals = self.work / 'finals'
        self.finals.mkdir()
        self.overrides = self.work / 'overrides.json'
        self.overrides.write_text(json.dumps(CIEDE_ONLY))

    def tearDown(self):
        self._folder.cleanup()

    def worker(self, **spec):
        return pool_reward.WorkerReward(dict({'finals': str(self.finals), 'overrides': str(self.overrides)}, **spec))

    def source(self, pixels, name='src.npy'):
        path = self.work / name
        np.save(path, pixels)
        return path


class SettingsAndOverrides(Folder):
    def test_an_overrides_file_sets_the_measured_scales(self):
        self.overrides.write_text(json.dumps({'_note': 'measured tonight on 1,000 RL validation pairs',
                                              'similarity.metric_scale': {'ciede2000': 3.6, 'flip': 0.11, 'lpips': 0.14}}))
        settings = pool_reward.load_settings(None, self.overrides)
        self.assertEqual(settings.get('similarity.metric_scale')['ciede2000'], 3.6)
        self.assertEqual(settings.get('similarity.metric_weight'), S.get('similarity.metric_weight'))
        self.assertNotEqual(settings.sha256, S.sha256)
        self.assertEqual(json.loads(DEFAULT_PATH.read_text())['values']['similarity']['metric_scale']['value']['ciede2000'],
                         4.0)                      # the settings file itself is untouched

    def test_no_overrides_file_is_the_settings_file(self):
        self.assertEqual(pool_reward.load_settings().sha256, S.sha256)

    def test_an_unknown_or_malformed_override_is_refused(self):
        self.overrides.write_text(json.dumps({'similarity.metric_scales': {'ciede2000': 3.6}}))
        with self.assertRaises(ValueError):
            pool_reward.load_settings(None, self.overrides)
        self.overrides.write_text(json.dumps({'similarity.metric_scale': {'ciede2000': -1, 'flip': 0.1, 'lpips': 0.1}}))
        with self.assertRaises(ValueError):
            pool_reward.load_settings(None, self.overrides)

    def test_only_distances_with_weight_are_requested(self):
        self.assertEqual(pool_reward.requested_metrics(S), ('ciede2000', 'flip', 'lpips'))
        self.assertEqual(pool_reward.requested_metrics(S.replace(CIEDE_ONLY)), ('ciede2000',))


class RefusesToStart(Folder):
    """A requested distance that cannot be measured stops the run before it starts; it is never dropped."""

    def run_reward(self, **kwargs):
        return pool_reward.TrainerReward(finals=self.finals, log_dir=self.work / 'log', **kwargs)

    def test_a_missing_package_for_a_requested_distance_is_refused(self):
        with mock.patch.object(pool_reward, 'missing_packages', return_value={'flip': ['flip_evaluator']}):
            with self.assertRaises(pool_reward.RewardSetupError) as caught:
                self.run_reward()
        self.assertIn('flip', str(caught.exception))
        self.assertIn('never dropped silently', str(caught.exception))

    def test_the_worker_refuses_too(self):
        with mock.patch.object(pool_reward, 'missing_packages', return_value={'lpips': ['lpips']}):
            with self.assertRaises(pool_reward.RewardSetupError):
                pool_reward.WorkerReward({'finals': str(self.finals)})

    def test_what_each_distance_needs(self):
        with mock.patch('importlib.util.find_spec', side_effect=lambda name: None if name == 'lpips' else object()):
            self.assertEqual(pool_reward.missing_packages(('ciede2000', 'flip', 'lpips')), {'lpips': ['lpips']})
        self.assertEqual(pool_reward.missing_packages(('ciede2000',)), {})     # CIEDE2000 needs nothing extra

    def test_ciede_alone_starts_with_nothing_extra_installed(self):
        run = self.run_reward(overrides_path=self.overrides)
        self.assertEqual(run.describe()['distances'], ['ciede2000'])
        self.assertEqual(run.spec['overrides'], str(self.overrides))

    def test_a_missing_finals_folder_is_refused(self):
        with self.assertRaises(pool_reward.RewardSetupError):
            pool_reward.TrainerReward(finals=self.work / 'nowhere', log_dir=self.work / 'log',
                                      overrides_path=self.overrides)

    def test_every_pair_of_the_run_needs_its_comparison_image(self):
        run = self.run_reward(overrides_path=self.overrides)
        rows = [{'pair_id': 'a', 'final_sha256': 'fa'}, {'pair_id': 'b', 'final_sha256': 'fb'},
                {'pair_id': 'c', 'final_sha256': 'fc'}, {'pair_id': 'd'}]
        np.save(self.finals / 'fa.npy', picture())
        save_png(self.finals / 'fb.png', picture())
        self.assertEqual(run.preflight(rows, [0, 1])['pairs'], 2)
        with self.assertRaises(pool_reward.RewardSetupError) as caught:
            run.preflight(rows, [0, 1, 2])
        self.assertIn('1 of 3 pairs have no comparison image', str(caught.exception))
        with self.assertRaises(pool_reward.RewardSetupError):
            run.preflight(rows, [0, 3])            # a row with no final_sha256

    def test_the_settings_the_run_scores_with_are_written_out(self):
        run = self.run_reward(overrides_path=self.overrides)
        written = Settings.load(run.write_settings(self.work / 'REWARD_SETTINGS.json'))
        self.assertEqual(written.sha256, run.settings.sha256)
        self.assertEqual(written.get('similarity.metric_weight')['flip'], 0.0)


class Colour(unittest.TestCase):
    def test_the_profile_is_read_from_its_own_text(self):
        self.assertIsNone(pool_reward.profile_name(None))
        self.assertEqual(pool_reward.profile_name(b'....Display P3....'), 'Display P3')
        self.assertEqual(pool_reward.profile_name('sRGB IEC61966-2.1'.encode('utf-16-be')), 'sRGB')
        self.assertEqual(pool_reward.profile_name(b'Adobe RGB (1998)'), 'other')

    def test_display_p3_to_srgb_leaves_greys_and_moves_colours(self):
        grey = np.full((2, 2, 3), 0.42)
        np.testing.assert_allclose(p3_to_srgb(grey), grey, atol=1e-3)   # the project's matrices are rounded
        red_p3 = np.array([[[0.8, 0.2, 0.2]]])
        self.assertGreater(p3_to_srgb(red_p3)[0, 0, 0], 0.8)        # a P3 red is a stronger red in sRGB

    def test_it_matches_the_projects_own_conversion(self):
        # open_items/icc_srgb.open_rgb is what the project's colour-managed reads use (8-bit).
        path = Path(__file__).resolve().parents[3] / 'engine/open_items/icc_srgb.py'
        if not path.exists():
            self.skipTest('open_items/icc_srgb.py is not in this checkout')
        import importlib.util
        spec = importlib.util.spec_from_file_location('icc_srgb_for_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        pixels = np.round(picture(seed=3) * 255) / 255
        linear = np.where(pixels > 0.04045, ((pixels + 0.055) / 1.055) ** 2.4, pixels / 12.92) @ module.P3_TO_SRGB.T
        linear = np.clip(linear, 0, 1)
        theirs = np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, 12.92 * linear)
        np.testing.assert_allclose(p3_to_srgb(pixels), theirs, atol=1e-6)

    def test_an_unsupported_profile_is_refused(self):
        with self.assertRaises(ValueError):
            pool_reward.to_srgb(picture(), 'other')


class Worker(Folder):
    def test_a_render_equal_to_the_final_is_zero_away(self):
        final, before = picture(seed=1), picture(seed=2)
        np.save(self.finals / 'fin.npy', final)
        out = self.worker().measure('p0', before, self.source(before), 'fin', final)
        self.assertIsNone(out['unresolved'])
        self.assertEqual(out['distances'], {'ciede2000': 0.0, 'flip': None, 'lpips': None})
        self.assertAlmostEqual(out['untouched_distances']['ciede2000'], Ciede2000()(before, final), places=5)
        self.assertEqual(out['render_shape'], [24, 32])
        self.assertGreater(out['seconds'], 0.0)
        self.assertIn('ciede2000', out['metric_seconds'])

    def test_only_requested_distances_are_measured(self):
        np.save(self.finals / 'fin.npy', picture())
        out = self.worker().measure('p0', picture(), self.source(picture()), 'fin', picture(seed=5))
        self.assertIsNone(out['distances']['flip'])
        self.assertGreater(out['distances']['ciede2000'], 0.0)

    def test_a_larger_final_is_resized_to_the_render_as_the_preview_work_did(self):
        import cv2
        big = picture(48, 64, seed=4)
        np.save(self.finals / 'fin.npy', big)
        render = picture(seed=6)
        out = self.worker().measure('p0', render, self.source(render), 'fin', render)
        small = cv2.resize(big, (32, 24), interpolation=cv2.INTER_AREA)
        self.assertAlmostEqual(out['distances']['ciede2000'], Ciede2000()(render, small), places=5)
        self.assertEqual(out['final_stored_shape'], [48, 64])

    def test_each_image_is_brought_to_srgb_by_its_own_profile(self):
        # A Display P3 final against an sRGB source: only the final is converted.
        stored = np.round(picture(seed=7) * 255) / 255
        save_png(self.finals / 'fin.png', stored, icc=FAKE_P3)
        render = picture(seed=8)
        out = self.worker().measure('p0', render, self.source(render), 'fin', render)
        self.assertEqual((out['source_profile'], out['final_profile']), (None, 'Display P3'))
        expected = Ciede2000()(render, np.asarray(p3_to_srgb(as_stored(self.finals / 'fin.png')), np.float32))
        self.assertAlmostEqual(out['distances']['ciede2000'], expected, places=4)
        self.assertNotAlmostEqual(out['distances']['ciede2000'], Ciede2000()(render, stored), places=2)

    def test_a_p3_source_and_a_p3_final_compare_as_the_same_picture(self):
        # The corpus case: source and final both Display P3, the render in the source's encoding.
        stored = np.round(picture(seed=9) * 255) / 255
        save_png(self.finals / 'fin.png', stored, icc=FAKE_P3)
        save_png(self.work / 'src.png', stored, icc=FAKE_P3)
        out = self.worker().measure('p0', stored, self.work / 'src.png', 'fin', stored.astype(np.float32))
        self.assertEqual((out['source_profile'], out['final_profile']), ('Display P3', 'Display P3'))
        self.assertAlmostEqual(out['distances']['ciede2000'], 0.0, places=4)
        self.assertAlmostEqual(out['untouched_distances']['ciede2000'], 0.0, places=4)

    def test_a_stored_final_is_checked_against_its_name(self):
        import cv2
        ok, encoded = cv2.imencode('.jpg', np.round(picture(seed=10)[:, :, ::-1] * 255).astype(np.uint8))
        raw = encoded.tobytes()
        sha = hashlib.sha256(raw).hexdigest()
        (self.finals / (sha + '.jpg')).write_bytes(raw)
        (self.finals / 'renamed.jpg').write_bytes(raw)
        worker = self.worker()
        render = picture(seed=10)
        self.assertTrue(worker.measure('p0', render, self.source(render), sha, render)['final_bytes_verified'])
        self.assertFalse(worker.measure('p1', render, self.source(render), 'renamed', render)['final_bytes_verified'])

    def test_a_bad_comparison_image_is_unresolved_not_a_crash(self):
        render = picture()
        worker = self.worker()
        missing = worker.measure('p0', render, self.source(render), 'absent', render)
        self.assertIn('no comparison image', missing['unresolved'])
        self.assertIsNone(missing['distances'])
        np.save(self.finals / 'tall.npy', picture(32, 24))
        self.assertIn('turned differently', worker.measure('p1', render, self.source(render), 'tall', render)['unresolved'])
        save_png(self.finals / 'odd.png', picture(), icc=b'Adobe RGB (1998)')
        self.assertIn('unsupported colour profile',
                      worker.measure('p2', render, self.source(render), 'odd', render)['unresolved'])

    def test_a_photos_final_is_loaded_once(self):
        final = picture(seed=1)
        np.save(self.finals / 'fin.npy', final)
        worker = self.worker(cache=2)
        first = worker.measure('p0', final, self.source(final), 'fin', final)
        (self.finals / 'fin.npy').unlink()
        again = worker.measure('p0', final, self.source(final), 'fin', picture(seed=2))
        self.assertIsNone(again['unresolved'])
        self.assertEqual(again['untouched_distances'], first['untouched_distances'])
        for key in ('p1', 'p2'):
            worker.measure(key, final, self.source(final), 'gone', final)
        self.assertNotIn('p0', worker.pairs)        # the cache is bounded

    def test_prepare_final_writes_a_smaller_copy_that_keeps_the_profile(self):
        from PIL import Image
        save_png(self.work / 'stored.png', picture(60, 80, seed=3), icc=FAKE_P3)
        (self.work / 'stored.jpg').write_bytes((self.work / 'stored.png').read_bytes())   # PIL reads by content
        out = pool_reward.prepare_final(self.work / 'stored.jpg', self.finals / 'fin.png', 40)
        with Image.open(out) as image:
            self.assertEqual(image.size, (40, 30))
            self.assertEqual(pool_reward.profile_name(image.info.get('icc_profile')), 'Display P3')
        self.assertEqual(pool_reward.file_profile(out), 'Display P3')


class PoolTask(Folder):
    """pool.py's 'final_reward' task hands the worker's render to the measuring object."""

    def test_the_task_measures_the_final_render(self):
        from training.fast import pool
        final, before = picture(seed=1), picture(seed=2)
        np.save(self.finals / 'fin.npy', final)
        source_path = self.source(before)
        seen = {}

        def fake_final(context, program, measure=None):
            seen['program'] = program
            return {'reason': None, 'utility': 1., 'rendered': True, 'reward': measure(final)}

        state = {'contexts': {'p0': 'prepared'}, 'sources': {}, 'spec': {'cache_sources': 4},
                 'reward': self.worker()}
        with mock.patch.dict(pool._W, state, clear=True), mock.patch.object(pool, '_final', fake_final):
            value, _ = pool._run_task('final_reward', 'p0', str(source_path), None,
                                      {'program': [{'op': 'x'}], 'final_sha256': 'fin'})
        self.assertEqual(seen['program'], [{'op': 'x'}])
        self.assertEqual(value['reward']['distances']['ciede2000'], 0.0)
        self.assertGreater(value['reward']['untouched_distances']['ciede2000'], 0.0)

    def test_the_task_without_the_reward_is_an_error(self):
        from training.fast import pool
        with mock.patch.dict(pool._W, {'contexts': {'p0': 'prepared'}, 'sources': {}, 'spec': {}}, clear=True):
            with self.assertRaises(RuntimeError):
                pool._run_task('final_reward', 'p0', 'x.npy', None, {'program': [], 'final_sha256': 'fin'})

    def test_init_reward_follows_the_spec(self):
        from training.fast import pool
        with mock.patch.dict(pool._W, {}, clear=True):
            pool._init_reward({})
            self.assertNotIn('reward', pool._W)
            pool._init_reward({'reward': {'finals': str(self.finals), 'overrides': str(self.overrides)}})
            self.assertIsInstance(pool._W['reward'], pool_reward.WorkerReward)


def measured(d, d_untouched=8.0):
    """A pool result for a valid render: CIEDE2000 d from its final (scale 4, so D = d / 4)."""
    return {'reason': None, 'reward': {'distances': {'ciede2000': d, 'flip': None, 'lpips': None},
                                       'untouched_distances': {'ciede2000': d_untouched, 'flip': None, 'lpips': None},
                                       'unresolved': None, 'seconds': 0.05, 'final_file': 'f.png'}}


class Trainer(Folder):
    """Three photos, four draws each. Photo g's draws sit g + 1 CIEDE2000 units from their final."""

    def roots(self, overrides=None):
        table = {}
        for g in range(3):
            for r in range(4):
                table[4 * g + r] = {'terminal': 'complete', 'invalid_reason': None, 'final': measured(g + 1 + r / 10),
                                    'label': Label('pair-%d' % g, 'specific', 'make it warmer', wording_style='plain'),
                                    'extra': {'record_index': 10 + g}}
        table.update(overrides or {})
        return table

    def run_reward(self, control_seed=None):
        return pool_reward.TrainerReward(finals=self.finals, log_dir=self.work / 'log', overrides_path=self.overrides,
                                         control_seed=control_seed)

    def update(self, table, control_seed=None, update=0):
        return self.run_reward(control_seed).begin_update(update, 3, lambda j: table.get(j))

    def test_a_valid_result_is_paid_two_plus_similarity(self):
        reward = self.update(self.roots())
        self.assertAlmostEqual(reward.utility(0), 2 + math.exp(-1 / 4))
        self.assertAlmostEqual(reward.utility(9), 2 + math.exp(-(3 + 0.1) / 4))
        self.assertEqual(reward.groups_read(1), (1,))
        self.assertFalse(reward.control)

    def test_an_invalid_or_stopped_result_scores_zero_as_before(self):
        table = self.roots({1: {'terminal': 'invalid', 'invalid_reason': 'complete_native_validation: x',
                                'final': {'reason': 'complete_native_validation: x'},
                                'label': Label('pair-0', 'specific', 'r'), 'extra': {}},
                            2: {'terminal': 'stopped', 'invalid_reason': None, 'final': None,
                                'label': Label('pair-0', 'specific', 'r'), 'extra': {}}})
        reward = self.update(table)
        self.assertEqual((reward.utility(1), reward.utility(2)), (0.0, 0.0))

    def test_a_held_rollout_is_paid_zero_and_left_out_of_the_log(self):
        table = self.roots({5: {'terminal': 'held', 'invalid_reason': 'x', 'final': None,
                                'label': Label('pair-1', 'specific', 'r'), 'extra': {}}})
        reward = self.update(table)
        self.assertEqual(reward.utility(5), 0.0)
        summary = reward.finish(12)
        self.assertEqual((summary['results'], summary['held']), (11, 1))

    def test_a_comparison_image_that_could_not_be_read_pays_no_similarity(self):
        bad = {'reason': None, 'reward': {'distances': None, 'untouched_distances': None,
                                          'unresolved': 'ValueError: no comparison image', 'seconds': 0.0}}
        table = self.roots({4 + r: dict(self.roots()[4 + r], final=bad) for r in range(4)})
        reward = self.update(table)
        self.assertEqual([reward.utility(4 + r) for r in range(4)], [2.0] * 4)   # the four tie: nothing is learned
        summary = reward.finish(12)
        self.assertEqual(summary['valid_unresolved'], 4)

    def test_a_valid_result_without_its_measurement_is_an_error(self):
        table = self.roots({0: dict(self.roots()[0], final={'reason': None})})
        with self.assertRaises(RuntimeError):
            self.update(table).utility(0)

    def test_every_result_goes_to_the_updates_log_with_its_raw_parts(self):
        reward = self.update(self.roots(), update=7)
        summary = reward.finish(12)
        self.assertEqual(summary['log'], 'reward_000007.jsonl.gz')
        with gzip.open(self.work / 'log' / summary['log'], 'rt') as handle:
            lines = [json.loads(line) for line in handle]
        self.assertEqual(len(lines), 12)
        first = lines[0]
        self.assertEqual(first['raw']['distances'], {'ciede2000': 1.0, 'flip': None, 'lpips': None})
        self.assertEqual(first['raw']['untouched_distances']['ciede2000'], 8.0)
        self.assertEqual(first['raw']['label']['pair_id'], 'pair-0')
        self.assertEqual(first['raw']['extra']['record_index'], 10)
        self.assertEqual((first['raw']['extra']['update'], first['raw']['extra']['group'], first['raw']['extra']['root']),
                         (7, 0, 0))
        self.assertEqual(first['raw']['extra']['worker']['final_file'], 'f.png')
        self.assertEqual(first['scored']['mode'], SIMILARITY_ONLY)
        self.assertAlmostEqual(first['raw']['extra']['paid_utility'], first['scored']['U'])
        self.assertAlmostEqual(summary['mean_D'], sum((g + 1 + r / 10) / 4 for g in range(3) for r in range(4)) / 12)
        self.assertEqual(summary['closer_than_untouched'], 1.0)
        self.assertAlmostEqual(summary['mean_D_untouched'], 2.0)
        self.assertAlmostEqual(summary['worker_seconds_per_result'], 0.05)

    def test_the_log_rescoring_tool_reproduces_and_rescales(self):
        reward = self.update(self.roots())
        summary = reward.finish(12)
        log = self.work / 'log' / summary['log']
        same = list(rescore.rescore_records(rescore.read_log(log), reward.run.settings, SIMILARITY_ONLY))
        self.assertEqual(rescore.summary(same)['changed'], 0)
        halved = reward.run.settings.replace({'similarity.metric_scale': {'ciede2000': 2.0, 'flip': 0.12, 'lpips': 0.15}})
        again = list(rescore.rescore_records(rescore.read_log(log), halved, SIMILARITY_ONLY))
        self.assertAlmostEqual(again[0]['scored']['U'], 2 + math.exp(-1 / 2))

    def test_control_order_is_a_seeded_shuffle_in_which_no_photo_keeps_its_own(self):
        for groups in (2, 3, 32):
            order = pool_reward.control_order(11, 5, groups)
            self.assertEqual(sorted(order), list(range(groups)))
            self.assertTrue(all(order[g] != g for g in range(groups)))
        self.assertEqual(pool_reward.control_order(11, 5, 32), pool_reward.control_order(11, 5, 32))
        self.assertNotEqual(pool_reward.control_order(11, 5, 32), pool_reward.control_order(11, 6, 32))
        self.assertNotEqual(pool_reward.control_order(11, 5, 32), pool_reward.control_order(12, 5, 32))
        self.assertEqual(pool_reward.control_order(11, 5, 1), [0])

    def test_the_control_run_pays_each_photo_another_photos_four_rewards(self):
        plain, control = self.update(self.roots()), self.update(self.roots(), control_seed=3)
        self.assertTrue(control.control)
        for g in range(3):
            source = control.source[g]
            self.assertNotEqual(source, g)
            self.assertEqual(control.groups_read(g), (g, source))
            self.assertEqual([control.utility(4 * g + r) for r in range(4)],
                             [plain.utility(4 * source + r) for r in range(4)])
        own = sorted(plain.utility(i) for i in range(12))
        self.assertEqual(sorted(control.utility(i) for i in range(12)), own)       # the same rewards, moved
        summary = control.finish(12)
        self.assertAlmostEqual(summary['mean_paid'], summary['mean_reward'])
        with gzip.open(self.work / 'log' / summary['log'], 'rt') as handle:
            line = json.loads(handle.readline())
        self.assertTrue(line['raw']['extra']['control'])
        self.assertEqual(line['raw']['extra']['reward_from_group'], control.source[0])
        self.assertAlmostEqual(line['scored']['U'], plain.utility(0))              # the log keeps its own reward
        self.assertAlmostEqual(line['raw']['extra']['paid_utility'], control.utility(0))

    def test_the_control_run_waits_for_the_photo_it_reads(self):
        table = self.roots()
        control = self.update(table, control_seed=3)
        source = control.source[0]
        late = {j: table.pop(j) for j in range(4 * source, 4 * source + 4)}
        self.assertTrue(math.isnan(control.utility(0)))        # asked too early: not a number, and not kept
        table.update(late)
        self.assertFalse(math.isnan(control.utility(0)))

    def test_a_repair_attempt_is_scored_by_its_own_render_and_logged(self):
        reward = self.update(self.roots())
        info = dict(self.roots()[0], final=measured(0.5))
        self.assertAlmostEqual(reward.repair_utility(0, info), 2 + math.exp(-0.5 / 4))
        self.assertEqual(reward.repair_utility(1, dict(info, terminal='invalid', final={'reason': 'x'})), 0.0)
        self.assertEqual(reward.finish(12)['results'], 14)

    def test_the_label_of_a_result(self):
        visit = {'role': 'general', 'wording_style': 'plain', 'request': 'a bit warmer', 'source': 'luna', 'slot': 'A'}
        made = pool_reward.label_for('p', visit, None)
        self.assertEqual((made.role, made.wording_style, made.request, made.changes), ('general', 'plain', 'a bit warmer', ()))
        unknown = pool_reward.label_for('p', None, 'placeholder request')
        self.assertEqual((unknown.role, unknown.source, unknown.request), ('specific', 'no-visit', 'placeholder request'))


# ---------------------------------------------------------------------------- full mode

class FakeScorers:
    """Model scorers for tests: quality = mean pixel value, judge = 4.5 unless the request says otherwise."""

    def __init__(self, judge_grade=4.5):
        self.quality_calls, self.judge_calls, self.judge_grade = [], [], judge_grade

    def quality(self, images):
        self.quality_calls.append(len(images))
        return [{'aesthetic_appeal': float(image.pixels().mean()), 'para_look': float(image.srgb().mean())}
                for image in images]

    def judge(self, untouched, results, requests):
        self.judge_calls.append(len(results))
        assert len(untouched) == len(results) == len(requests)
        return [self.judge_grade for _ in results]


class FakeTicket:
    """A model batch whose answer the test releases (``hold=True``) or that is ready at once."""

    def __init__(self, value, hold=False):
        self.value, self.released, self.waited, self.wait_seconds = value, not hold, False, 0.0

    def ready(self):
        return self.released

    def result(self):
        self.waited = self.waited or not self.released          # read before the card had answered
        self.released = True
        return self.value


class FakeWorkerInputs:
    """What a render worker prepares for StreamScorers: the two numbers its quality reads, in a file."""

    def __init__(self, config):
        self.config, self.untouched_calls, self.result_calls = config, 0, 0

    def _write(self, pixels, profile, stem, suffix='.q.npy'):
        path = Path(str(stem) + suffix)
        np.save(path, np.array([pixels.mean(), pool_reward.to_srgb(pixels, profile).mean()], np.float32))
        return str(path)

    def untouched(self, pixels, profile, stem):
        self.untouched_calls += 1
        return {'quality': self._write(pixels, profile, stem), 'stored': pool_reward.as_stored(pixels)}

    def result(self, pixels, profile, stem, untouched):
        self.result_calls += 1
        assert untouched['stored'].dtype == np.uint8
        return {'quality': self._write(pixels, profile, stem), 'judge': self._write(pixels, profile, stem, '.j.npy'),
                'judge_grid': [[1, 2, 2], [1, 2, 2]]}


def fake_worker_inputs(config):
    return FakeWorkerInputs(config)


class StreamScorers(FakeScorers):
    """FakeScorers that can also take inputs prepared in the worker, and answer later."""

    def __init__(self, judge_grade=4.5, hold=False):
        super().__init__(judge_grade)
        self.hold, self.tickets, self.started = hold, [], []

    def worker_inputs(self):
        return {'factory': 'training.fast.reward.test_pool_reward:fake_worker_inputs', 'config': {'marker': 7}}

    def quality_start(self, inputs):
        self.started.append(('quality', len(inputs)))
        values = [np.load(path) for path in inputs]
        ticket = FakeTicket([{'aesthetic_appeal': float(v[0]), 'para_look': float(v[1])} for v in values], self.hold)
        self.tickets.append(ticket)
        return ticket

    def judge_start(self, inputs, requests):
        self.started.append(('judge', len(inputs)))
        assert len(inputs) == len(requests) and all(item['judge_grid'] for item in inputs)
        ticket = FakeTicket([self.judge_grade for _ in inputs], self.hold)
        self.tickets.append(ticket)
        return ticket

    def release(self, count=None):
        for ticket in self.tickets if count is None else self.tickets[:count]:
            ticket.released = True


def label_row(pair_id='pair-0', role='specific', style='plain', request='make it brighter'):
    return {'pair_id': pair_id,
            'edit_facts': [{'id': 'N1', 'scope': {'type': 'whole'}, 'attribute': 'lightness', 'direction': 1,
                            'tier': 'strong', 'weight': 3},
                           {'id': 'N2', 'scope': {'type': 'whole'}, 'attribute': 'warmth', 'direction': 1,
                            'tier': 'slight', 'weight': 1}],
            'notes': [{'n': 1, 'facts': ['N1']}, {'n': 2, 'facts': ['N2']}],
            'visit': {'role': role, 'wording_style': style, 'source': 'luna', 'slot': 'D', 'request': request,
                      'measured_facts': ['N1'] if style in ('plain', 'vision') else []}}


class FullWorker(Folder):
    def test_the_worker_measures_the_checks_and_hands_over_the_images(self):
        before = picture(seed=1)
        np.save(self.finals / 'fin.npy', np.clip(before * 1.2, 0, 1))
        images = self.work / 'images'
        worker = self.worker(mode='full', image_dir=str(images))
        changes = [{'id': 'N1', 'attribute': 'lightness', 'direction': 1, 'tier': 'strong', 'scope': {'type': 'whole'},
                    'asked': True, 'check': True}]
        out = worker.measure('p0', before, self.source(before), 'fin', np.clip(before * 1.2, 0, 1), changes, 'u000001_r0003')
        self.assertGreater(out['measurements']['N1'], 1.5)
        self.assertEqual(set(out['whole_change']), {'dL', 'cast', 'chroma', 'contrast'})
        self.assertTrue(out['image'].endswith('u000001_r0003.npy'))
        render = pool_reward.read_image(out['image'])
        np.testing.assert_allclose(render, np.clip(before * 1.2, 0, 1), atol=1 / 255)
        self.assertEqual(Path(out['untouched_image']).name, 'p0_untouched_24x32.npy')
        self.assertIsNone(out['image_profile'])
        self.assertIn('checks', out['metric_seconds'])
        again = worker.measure('p0', before, self.source(before), 'fin', before, changes, 'u000001_r0004')
        self.assertEqual(again['untouched_image'], out['untouched_image'])          # written once per photo
        self.assertAlmostEqual(again['measurements']['N1'], 0.0, places=4)

    def test_the_worker_measures_the_persons_own_change_once_per_photo(self):
        from .facts import FactMeter
        before = picture(seed=1)
        final = np.clip(before * 1.3, 0, 1)
        np.save(self.finals / 'fin.npy', final)
        worker = self.worker(mode='full', image_dir=str(self.work / 'images'))
        changes = [{'id': 'N1', 'attribute': 'lightness', 'direction': 1, 'tier': 'strong', 'scope': {'type': 'whole'},
                    'asked': True, 'check': True}]
        out = worker.measure('p0', before, self.source(before), 'fin', before, changes, 'x')
        meter = FactMeter()
        expected = meter.values(meter.measure(before, final, 'srgb', 'srgb'), [Change.from_json(changes[0])])['N1']
        self.assertAlmostEqual(out['own_measurements']['N1'], expected, places=6)
        self.assertGreater(out['own_measurements']['N1'], 1.5)
        self.assertIsNone(out['own_unresolved'])
        (self.finals / 'fin.npy').unlink()
        again = worker.measure('p0', before, self.source(before), 'fin', before, changes, 'y')
        self.assertEqual(again['own_measurements'], out['own_measurements'])        # cached with the photo
        missing = worker.measure('p1', before, self.source(before), 'absent', before, changes, 'z')
        self.assertEqual(missing['own_measurements'], {})
        self.assertIn('no comparison image', missing['own_unresolved'])

    def test_the_full_worker_needs_an_image_folder(self):
        with self.assertRaises(pool_reward.RewardSetupError):
            self.worker(mode='full')

    def test_a_bad_final_does_not_stop_the_checks(self):
        before = picture(seed=1)
        worker = self.worker(mode='full', image_dir=str(self.work / 'images'))
        changes = [{'id': 'N1', 'attribute': 'lightness', 'direction': 1, 'tier': 'strong', 'scope': {'type': 'whole'},
                    'asked': True, 'check': True}]
        out = worker.measure('p0', before, self.source(before), 'absent', np.clip(before * 1.2, 0, 1), changes, 'x')
        self.assertIn('no comparison image', out['unresolved'])
        self.assertGreater(out['measurements']['N1'], 1.5)


class FullTrainer(Folder):
    def setUp(self):
        super().setUp()
        self.labels = self.work / 'labels.jsonl'
        rows = [label_row('pair-%d' % g) for g in range(3)]
        self.labels.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.images = self.work / 'images'
        self.images.mkdir()
        self.scorers = FakeScorers()

    def run_reward(self, scorers='default', control_seed=None, overrides=None, **kwargs):
        path = self.overrides
        if overrides:
            path = self.work / 'more.json'
            path.write_text(json.dumps(dict(CIEDE_ONLY, **overrides)))
        return pool_reward.TrainerReward(finals=self.finals, log_dir=self.work / 'log', overrides_path=path,
                                         mode='full', labels_path=self.labels, image_dir=self.images,
                                         scorers=self.scorers if scorers == 'default' else scorers,
                                         control_seed=control_seed, **kwargs)

    def write(self, name, pixels):
        return str(pool_reward.write_image(self.images / (name + '.npy'), pixels))

    def roots(self, run, brighter=(1.2, 1.2, 1.0, 0.8), update=0):
        """Three photos, four draws: draw r of every photo is the photo times brighter[r]. With a run on
        worker inputs each result also carries what a worker would have prepared."""
        table = {}
        preparer = FakeWorkerInputs({}) if run.worker_inputs else None
        for g in range(3):
            before = picture(seed=g)
            untouched = self.write('p%d_untouched' % g, before)
            handed = None
            if preparer is not None:
                handed = preparer.untouched(pool_reward.read_image(untouched), None, self.images / ('p%d_untouched' % g))
            for r, factor in enumerate(brighter):
                image = np.clip(before * factor, 0, 1)
                meter = run_meter()
                m = meter.measure(before, image, 'srgb', 'srgb')
                values = meter.values(m, [run.label('pair-%d' % g).changes[0]])
                name = 'u%06d_r%04d' % (update, 4 * g + r)
                table[4 * g + r] = {
                    'terminal': 'complete', 'invalid_reason': None, 'label': run.label('pair-%d' % g),
                    'extra': {'record_index': g},
                    'final': {'reason': None, 'reward': {
                        'distances': {'ciede2000': 4.0 * abs(factor - 1.2) * 5, 'flip': None, 'lpips': None},
                        'untouched_distances': {'ciede2000': 4.0, 'flip': None, 'lpips': None},
                        'measurements': values, 'whole_change': meter.whole_change(m), 'unresolved': None,
                        'image': self.write(name, image), 'untouched_image': untouched,
                        'image_profile': None, 'seconds': 0.1}}}
                if preparer is not None:
                    reward = table[4 * g + r]['final']['reward']
                    reward['untouched_inputs'] = {'quality': handed['quality']}
                    reward['inputs'] = preparer.result(pool_reward.read_image(reward['image']), None,
                                                       self.images / name, handed)
        return table

    def test_full_mode_needs_its_label_file_and_image_folder(self):
        with self.assertRaises(pool_reward.RewardSetupError):
            pool_reward.TrainerReward(finals=self.finals, log_dir=self.work / 'log', overrides_path=self.overrides,
                                      mode='full', image_dir=self.images, scorers=self.scorers)
        with self.assertRaises(pool_reward.RewardSetupError):
            pool_reward.TrainerReward(finals=self.finals, log_dir=self.work / 'log', overrides_path=self.overrides,
                                      mode='full', labels_path=self.labels, scorers=self.scorers)

    def test_it_refuses_to_start_without_a_scorer_the_settings_give_weight_to(self):
        for scorers, missing in ((None, 'quality for specific'), (type('Q', (), {'quality': lambda self, x: []})(),
                                                                   'judge for specific')):
            run = self.run_reward(scorers=scorers)
            with self.assertRaises(pool_reward.RewardSetupError) as caught:
                run.preflight_full(['pair-0', 'pair-1'])
            self.assertIn(missing, str(caught.exception))
        # with the judge's weight at 0 and no quality weight anywhere, nothing is needed
        nothing = {'judge.weight.specific': 0.0}
        for role in ('specific', 'general', 'open'):
            nothing['weights.%s.quality' % role] = {'at_pinning_0': 0.0, 'at_pinning_1': 0.0}
        nothing['weights.open.similarity'] = {'at_pinning_0': 1.0, 'at_pinning_1': 1.0}
        self.assertEqual(self.run_reward(scorers=None, overrides=nothing).preflight_full(['pair-0'])['scorers_needed'], {})

    def test_every_pair_needs_a_label_and_the_same_request(self):
        run = self.run_reward()
        with self.assertRaises(pool_reward.RewardSetupError):
            run.preflight_full(['pair-0', 'pair-9'])
        with self.assertRaises(pool_reward.RewardSetupError):
            run.preflight_full(['pair-0'], {'pair-0': 'make it darker'})
        report = run.preflight_full(['pair-0', 'pair-1'], {'pair-0': 'make it brighter'})
        self.assertEqual(report['roles'], {'specific': 2})
        self.assertEqual(report['measured_checks'], 2)
        self.assertEqual(report['scorers_needed'], {'judge': ['specific'], 'quality': ['specific']})

    def test_the_changes_a_worker_measures(self):
        run = self.run_reward()
        self.assertEqual([c['id'] for c in run.changes('pair-0')], ['N1'])
        self.assertEqual(run.label('pair-0').changes[0].note, 1)

    def test_an_update_is_scored_with_one_batch_of_model_calls(self):
        run = self.run_reward()
        table = self.roots(run)
        update = run.begin_update(0, 3, lambda j: table.get(j))
        paid = [update.utility(i) for i in range(12)]
        self.assertEqual(self.scorers.judge_calls, [12])
        self.assertEqual(self.scorers.quality_calls, [12 + 3])          # the renders and the three untouched photos
        from .formula import score_parts
        for i in (0, 3):
            parts, result = update._scored[i]
            self.assertEqual(parts.judge_grade, 4.5)
            self.assertIsNotNone(parts.quality_result)
            self.assertIsNotNone(parts.quality_untouched)
            self.assertAlmostEqual(paid[i], score_parts(parts, run.settings, 'full').utility)
        self.assertEqual(update._scored[0][1].band, 2)     # brighter: the check passes
        self.assertEqual(update._scored[3][1].band, 1)     # darker: it fails
        self.assertGreater(paid[0], paid[2])               # closer and brighter beats unchanged
        summary = update.finish(12)
        self.assertEqual((summary['model_batches'], summary['checks']), (1, 12))
        self.assertAlmostEqual(summary['checks_passed'], 6 / 12)
        self.assertFalse(any(self.images.glob('u000000_r*.npy')))      # the renders are deleted after the update
        self.assertEqual(len(list(self.images.glob('p*_untouched.npy'))), 3)

    def test_the_untouched_photos_quality_is_scored_once_per_run(self):
        run = self.run_reward()
        for update in range(2):
            table = self.roots(run)
            reward = run.begin_update(update, 3, lambda j: table.get(j))
            [reward.utility(i) for i in range(12)]
        self.assertEqual(self.scorers.quality_calls, [15, 12])

    def test_results_that_are_not_in_yet_wait_for_their_own_batch(self):
        run = self.run_reward()
        table = self.roots(run)
        late = {j: table.pop(j) for j in range(8, 12)}
        update = run.begin_update(0, 3, lambda j: table.get(j))
        [update.utility(i) for i in range(8)]
        table.update(late)
        [update.utility(i) for i in range(8, 12)]
        self.assertEqual(self.scorers.judge_calls, [8, 4])

    def test_the_images_can_be_kept(self):
        run = self.run_reward(keep_images=True)
        table = self.roots(run)
        update = run.begin_update(0, 3, lambda j: table.get(j))
        update.finish(12)
        self.assertEqual(len(list(self.images.glob('u000000_r*.npy'))), 12)

    def test_the_control_run_moves_full_rewards_too(self):
        plain_run, control_run = self.run_reward(), self.run_reward(control_seed=5)
        table = self.roots(plain_run)
        plain = plain_run.begin_update(0, 3, lambda j: table.get(j))
        table2 = self.roots(control_run)
        control = control_run.begin_update(0, 3, lambda j: table2.get(j))
        for g in range(3):
            self.assertEqual([control.utility(4 * g + r) for r in range(4)],
                             [plain.utility(4 * control.source[g] + r) for r in range(4)])

    def test_score_models_without_a_judge(self):
        run = self.run_reward(scorers=type('Q', (), {'quality': FakeScorers().quality})())
        table = self.roots(run)
        item = {'image': table[0]['final']['reward']['image'], 'untouched_image': table[0]['final']['reward']['untouched_image'],
                'profile': None, 'request': 'x'}
        out = run.score_models([item])[0]
        self.assertIsNone(out['judge_grade'])
        self.assertIsNotNone(out['quality_result'])

    def test_a_scorer_factory_is_loaded_by_name(self):
        scorers = pool_reward.load_scorers('training.fast.reward.test_pool_reward:make_fake_scorers', {'device': 'cpu'})
        self.assertIsInstance(scorers, FakeScorers)
        with self.assertRaises(pool_reward.RewardSetupError):
            pool_reward.load_scorers('no-function-here', {})

    def test_the_label_file_is_checked(self):
        self.labels.write_text(json.dumps(label_row()) + '\n' + json.dumps(label_row()) + '\n')
        with self.assertRaises(pool_reward.RewardSetupError):
            self.run_reward()
        self.labels.write_text(json.dumps({'pair_id': 'x'}) + '\n')
        with self.assertRaises(pool_reward.RewardSetupError):
            self.run_reward()


CHANGES = [{'id': 'N1', 'attribute': 'lightness', 'direction': 1, 'tier': 'strong', 'scope': {'type': 'whole'},
            'asked': True, 'check': True}]
FAKE_INPUTS = {'factory': 'training.fast.reward.test_pool_reward:fake_worker_inputs', 'config': {'marker': 7}}


class WorkerPreparesInputs(Folder):
    """--reward-worker-inputs: the worker hands the scorers' inputs over beside the image."""

    def setUp(self):
        super().setUp()
        self.before = picture(seed=1)
        np.save(self.finals / 'fin.npy', np.clip(self.before * 1.2, 0, 1))
        self.images = self.work / 'images'

    def measure(self, worker, name, factor=1.2, key='p0'):
        return worker.measure(key, self.before, self.source(self.before), 'fin', np.clip(self.before * factor, 0, 1),
                              CHANGES, name)

    def test_without_the_option_nothing_is_prepared(self):
        out = self.measure(self.worker(mode='full', image_dir=str(self.images)), 'a')
        self.assertNotIn('inputs', out)
        self.assertNotIn('inputs', out['metric_seconds'])

    def test_the_preparer_is_given_the_pixels_a_scorer_reads_from_the_files(self):
        worker = self.worker(mode='full', image_dir=str(self.images), inputs=FAKE_INPUTS)
        self.assertEqual(worker.inputs.config, {'marker': 7})
        out = self.measure(worker, 'u000001_r0003')
        self.assertEqual(Path(out['inputs']['quality']).name, 'u000001_r0003.q.npy')
        self.assertEqual(Path(out['untouched_inputs']['quality']).name, 'p0_untouched_24x32.q.npy')
        self.assertNotIn('stored', out['untouched_inputs'])                    # arrays stay in the worker
        self.assertIn('inputs', out['metric_seconds'])
        for handed, image in ((out['inputs']['quality'], out['image']),
                              (out['untouched_inputs']['quality'], out['untouched_image'])):
            read = pool_reward.ScoreImage(image, out['image_profile'])
            np.testing.assert_array_equal(np.load(handed),
                                          np.array([read.pixels().mean(), read.srgb().mean()], np.float32))

    def test_the_untouched_photo_is_prepared_once_and_again_after_its_files_are_dropped(self):
        worker = self.worker(mode='full', image_dir=str(self.images), inputs=FAKE_INPUTS)
        first = self.measure(worker, 'a')
        self.measure(worker, 'b', factor=1.0)
        self.assertEqual((worker.inputs.untouched_calls, worker.inputs.result_calls), (1, 2))
        Path(first['untouched_inputs']['quality']).unlink()
        Path(first['untouched_image']).unlink()
        again = self.measure(worker, 'c')
        self.assertEqual(worker.inputs.untouched_calls, 2)
        self.assertTrue(Path(again['untouched_image']).exists() and Path(again['untouched_inputs']['quality']).exists())

    def test_the_persons_own_change_is_the_same_with_the_final_read_once(self):
        """The final is decoded once per photo now (it was decoded a second time for the person's own
        change): the measurement must be the one a second decode gives."""
        from .facts import FactMeter, space_of
        final = np.clip(self.before * 1.3, 0, 1)
        save_png(self.finals / 'big.png', np.kron(final, np.ones((2, 2, 1), np.float32)))
        worker = self.worker(mode='full', image_dir=str(self.images))
        out = worker.measure('p9', self.before, self.source(self.before), 'big', self.before, CHANGES, 'x')
        meter = FactMeter()
        stored, _ = pool_reward.read_pixels(self.finals / 'big.png')
        expected = meter.values(meter.measure(self.before, meter.shrink_to(stored, self.before.shape[:2]),
                                              space_of(None), space_of(None)), [Change.from_json(CHANGES[0])])
        self.assertEqual(out['own_measurements'], dict(expected))
        self.assertIsNone(worker.pairs['p9']['final_stored'])                   # the full-size pixels are not kept
        plain = self.worker()                                                    # similarity only: never kept
        plain.measure('p9', self.before, self.source(self.before), 'big', self.before)
        self.assertIsNone(plain.pairs['p9']['final_stored'])


class Streamed(FullTrainer):
    """--reward-worker-inputs and --reward-stream in the trainer half."""

    def stream_run(self, stream=True, hold=False, **kwargs):
        self.scorers = StreamScorers(hold=hold)
        return self.run_reward(worker_inputs=True, stream=stream, **kwargs)

    def paid_by_the_pilot_path(self):
        self.scorers = FakeScorers()
        run = self.run_reward()
        table = self.roots(run)
        update = run.begin_update(0, 3, lambda j: table.get(j))
        return [update.utility(i) for i in range(12)]

    def test_prepared_inputs_pay_what_the_pilot_path_pays(self):
        expected = self.paid_by_the_pilot_path()
        for stream in (False, True):
            run = self.stream_run(stream=stream)
            table = self.roots(run)
            update = run.begin_update(0, 3, lambda j: table.get(j))
            self.assertEqual([update.utility(i) for i in range(12)], expected)
            self.assertEqual(self.scorers.started, [('quality', 15), ('judge', 12)])
            self.assertEqual((self.scorers.quality_calls, self.scorers.judge_calls), ([], []))   # nothing on the caller
            summary = update.finish(12)
            self.assertEqual(summary['model_batches'], 1)
            self.assertEqual(summary['model_wait_seconds'], 0.0 if stream else None)

    def test_the_options_need_each_other_and_scorers_that_can(self):
        with self.assertRaises(pool_reward.RewardSetupError):
            self.run_reward(stream=True)                                     # streaming needs the workers' inputs
        with self.assertRaises(pool_reward.RewardSetupError):
            self.run_reward(worker_inputs=True)                              # FakeScorers cannot say how
        with self.assertRaises(pool_reward.RewardSetupError):
            pool_reward.TrainerReward(finals=self.finals, log_dir=self.work / 'log', overrides_path=self.overrides,
                                      worker_inputs=True)                    # not the full reward
        run = self.stream_run()
        self.assertEqual(run.spec['inputs'], FAKE_INPUTS)
        self.assertEqual((run.describe()['worker_inputs'], run.describe()['stream']), (True, True))

    def test_a_result_without_its_inputs_is_an_error(self):
        run = self.stream_run()
        table = self.roots(run)
        del table[0]['final']['reward']['inputs']
        update = run.begin_update(0, 3, lambda j: table.get(j))
        with self.assertRaises(RuntimeError):
            update.utility(0)

    def test_pump_queues_when_a_reward_is_needed_and_never_waits(self):
        run = self.stream_run(hold=True)
        table = self.roots(run)
        late = {j: table.pop(j) for j in range(8, 12)}
        update = run.begin_update(0, 3, lambda j: table.get(j))
        self.assertFalse(update.pump(12))                                    # nobody needs a reward yet
        self.assertEqual(self.scorers.started, [])
        self.assertTrue(update.pump(12, need=[0, 1, 2, 3]))                  # photo 0's are needed: all 8 in go
        self.assertEqual(self.scorers.started, [('quality', 8 + 2), ('judge', 8)])
        self.assertEqual(update.batches_under_way(), 1)
        self.assertFalse(update.models_in([0, 1, 2, 3]))                     # queued, not answered
        self.assertFalse(update.batch_ready())
        self.assertFalse(update.pump(12, need=[4, 5, 6, 7]))                 # already under way: no second batch
        self.assertEqual(len(self.scorers.started), 2)
        self.assertFalse(any(ticket.waited for ticket in self.scorers.tickets))
        table.update(late)
        self.assertTrue(update.pump(12, need=[8]))                           # the late photo: its own batch
        self.assertEqual(self.scorers.started[2:], [('quality', 4 + 1), ('judge', 4)])
        self.scorers.release()
        self.assertTrue(update.batch_ready())
        self.assertTrue(update.pump(12))                                     # the card has answered: read
        self.assertTrue(update.models_in(range(12)))
        self.assertEqual(update.batches_under_way(), 0)
        self.assertFalse(any(ticket.waited for ticket in self.scorers.tickets))
        self.assertEqual([update.utility(i) for i in range(12)], self.paid_by_the_pilot_path())

    def test_a_batch_can_be_held_back_until_enough_results_are_in(self):
        run = self.stream_run(hold=True, stream_batch=8)
        self.assertEqual(run.describe()['stream_batch'], 8)
        table = self.roots(run)
        late = {j: table.pop(j) for j in range(6, 12)}
        update = run.begin_update(0, 3, lambda j: table.get(j))
        self.assertFalse(update.pump(12, need=[0, 1, 2, 3]))                 # 6 in: fewer than 8, more to come
        self.assertEqual(self.scorers.started, [])
        table.update({j: late.pop(j) for j in (6, 7)})
        self.assertTrue(update.pump(12, need=[0, 1, 2, 3]))                  # 8 in
        self.assertEqual(self.scorers.started, [('quality', 8 + 2), ('judge', 8)])
        table.update(late)
        self.assertTrue(update.pump(12, need=[8]))                           # the last 4: nothing left to wait for
        self.assertEqual(self.scorers.started[2:], [('quality', 4 + 1), ('judge', 4)])
        self.scorers.release()
        self.assertEqual([update.utility(i) for i in range(12)], self.paid_by_the_pilot_path())

    def test_a_reward_read_early_waits_for_the_card(self):
        run = self.stream_run(hold=True)
        table = self.roots(run)
        update = run.begin_update(0, 3, lambda j: table.get(j))
        self.assertIsInstance(update.utility(5), float)                      # no pump before: queued and waited for
        self.assertTrue(all(ticket.waited for ticket in self.scorers.tickets))
        self.assertTrue(update.models_in(range(12)))

    def test_batches_are_read_in_the_order_they_were_queued(self):
        """Photo 0's untouched Cwupid parts are scored by the first batch; the second batch holds two more
        of its draws and must not be read before the first."""
        run = self.stream_run(hold=True)
        scorers = self.scorers
        table = self.roots(run)
        later = {j: table.pop(j) for j in (2, 3)}
        update = run.begin_update(0, 3, lambda j: table.get(j))
        update.pump(12, need=[0])
        table.update(later)
        update.pump(12, need=[2])
        self.assertEqual(scorers.started[2], ('quality', 2))                 # no untouched photo scored twice
        for ticket in scorers.tickets[2:]:
            ticket.released = True                                           # the second batch answers first
        self.assertFalse(update.pump(12))                                    # it waits its turn
        self.assertEqual(update.batches_under_way(), 2)
        scorers.release()
        update.pump(12)
        self.assertEqual([update.utility(i) for i in range(12)], self.paid_by_the_pilot_path())
        second = pool_reward.ModelTicket(run, [dict(update._model_item(table[0]))], [], scorers.tickets[0], None)
        run._untouched_pending[table[0]['final']['reward']['untouched_image']] = True
        with self.assertRaises(RuntimeError):
            second.result()                                                  # the guard itself

    def test_a_scan_queues_a_batch_once_enough_results_are_in(self):
        run = self.stream_run()
        table = self.roots(run)
        update = run.begin_update(0, 3, lambda j: table.get(j))
        self.assertFalse(update.pump(12, eager=13))
        self.assertTrue(update.pump(12, eager=12))
        self.assertEqual(self.scorers.started, [('quality', 15), ('judge', 12)])

    def test_eager_batches_start_before_any_unit_is_complete(self):
        """Results trickle in two at a time; with eager=4 a batch goes every four, whatever units they are of."""
        run = self.stream_run(hold=True)
        scorers = self.scorers
        table = self.roots(run)
        hidden = {j: table.pop(j) for j in list(table)}
        asked = []

        def root(j):
            asked.append(j)
            return table.get(j)
        update = run.begin_update(0, 3, root)
        order = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]              # one draw of each photo at a time
        queued = []
        for step in range(0, 12, 2):
            for j in order[step:step + 2]:
                table[j] = hidden.pop(j)
            queued.append(update.pump(12, eager=4))
        self.assertEqual(queued, [False, True, False, True, False, True])
        self.assertEqual([n for kind, n in scorers.started if kind == 'judge'], [4, 4, 4])
        self.assertFalse(any(ticket.waited for ticket in scorers.tickets))
        scorers.release()
        update.pump(12)
        self.assertEqual([update.utility(i) for i in range(12)], self.paid_by_the_pilot_path())
        del asked[:]
        update.pump(12, eager=4)                                     # every result is in: the trainer is not asked again
        self.assertEqual(asked, [])

    def test_the_inputs_go_with_the_renders_and_old_untouched_photos_are_dropped(self):
        run = self.stream_run(untouched_keep_updates=2)
        for number in range(3):
            table = self.roots(run, update=number)
            if number:                                   # updates 1 and 2 visit photo 0 only
                table = {j: info for j, info in table.items() if j < 4}
            update = run.begin_update(number, 3, lambda j: table.get(j))
            [update.utility(i) for i in range(12)]
            update.finish(12)
            self.assertFalse(any(self.images.glob('u00000%d_r000[0-3]*' % number)))   # renders and their inputs: gone
            kept = sorted(path.name for path in self.images.glob('p*_untouched*'))
            if number < 2:
                self.assertEqual(len(kept), 6)           # three photos, image and prepared input each
            else:
                self.assertEqual(kept, ['p0_untouched.npy', 'p0_untouched.q.npy'])
        self.assertEqual(len(run.untouched_quality), 1)
        self.assertEqual(self.scorers.started[0], ('quality', 15))
        self.assertEqual(self.scorers.started[2], ('quality', 4))            # photo 0's untouched parts: once

    def test_untouched_photos_can_be_kept_as_before(self):
        self.scorers = FakeScorers()
        run = self.run_reward(untouched_keep_updates=None)
        for number in range(6):
            table = self.roots(run, update=number) if number == 0 else {}
            update = run.begin_update(number, 3, lambda j: table.get(j))
            [update.utility(i) for i in range(12)]
            update.finish(12)
        self.assertEqual(len(list(self.images.glob('p*_untouched.npy'))), 3)


def make_fake_scorers(context):
    return FakeScorers()


def run_meter():
    from .facts import FactMeter
    return FactMeter()


if __name__ == '__main__':
    unittest.main()
