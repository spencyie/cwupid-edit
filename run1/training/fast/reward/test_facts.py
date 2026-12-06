"""CPU tests of the measured checks on pixels, with the vendored measuring code.

Synthetic images only, plus one check on real stored pairs when they are on this
machine (read only): the 48 pairs of the 25 Nov preview run.

Run: python -m unittest training.fast.reward.test_facts
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from . import facts
from .formula import run_check
from .labels import Change
from .test_support import DEFAULT as S

PREVIEW = Path('/path/to/2026-11-22/exe/work/preview-run-20261125')
VALIDATION = Path('/path/to/2026-11-22/exe/work/validation-requests')


def picture(height=60, width=80, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    base = np.stack([.25 + .5 * x / width, .2 + .55 * y / height, .45 - .2 * x / width], -1)
    return np.clip(base + .02 * rng.standard_normal(base.shape).astype(np.float32), 0, 1).astype(np.float32)


def change(id, attribute, direction, tier='strong', scope=None):
    return Change(id=id, attribute=attribute, direction=direction, tier=tier, scope=scope or {'type': 'whole'},
                  asked=True, check=True)


class Vendor(unittest.TestCase):
    def test_the_copies_match_their_recorded_source(self):
        source = json.loads((facts.VENDOR / 'SOURCE.json').read_text())
        self.assertEqual(source['commit'], '6cecf4fd60f318399147c5cd47c34fb6154f9900')
        self.assertEqual(set(source['sha256']), {'measure.py', 'measured_sheet.py', 'fact_sheet.py', 'measure_final_box.py'})
        for name, digest in source['sha256'].items():
            self.assertEqual(hashlib.sha256((facts.VENDOR / name).read_bytes()).hexdigest(), digest, name)
        modules = facts.load_vendor()
        self.assertEqual(Path(modules['measure'].__file__).resolve(), (facts.VENDOR / 'measure.py').resolve())

    def test_an_edited_copy_refuses_to_load(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / 'luna_reward_20261110'
            shutil.copytree(facts.VENDOR, copy)
            with (copy / 'measure.py').open('a') as handle:
                handle.write('\n# edited\n')
            with mock.patch.object(facts, 'VENDOR', copy), mock.patch.dict(facts._MODULES, {}, clear=True):
                with self.assertRaises(facts.VendorError):
                    facts.load_vendor()

    def test_unknown_colour_profiles_are_refused(self):
        self.assertEqual(facts.space_of('Display P3'), 'display_p3')
        self.assertEqual(facts.space_of(None), 'srgb')
        with self.assertRaises(ValueError):
            facts.space_of('other')


class Meter(unittest.TestCase):
    def setUp(self):
        self.meter = facts.FactMeter()
        self.before = picture()

    def test_a_brighter_result_reads_positive_for_brighter_and_negative_for_darker(self):
        brighter = np.clip(self.before * 1.25, 0, 1)
        m = self.meter.measure(self.before, brighter, 'srgb', 'srgb')
        values = self.meter.values(m, [change('up', 'lightness', 1), change('down', 'lightness', -1)])
        self.assertGreater(values['up'], 1.5)
        self.assertAlmostEqual(values['down'], -values['up'])

    def test_the_untouched_photo_measures_zero(self):
        m = self.meter.measure(self.before, self.before, 'display_p3', 'display_p3')
        values = self.meter.values(m, [change('a', 'lightness', 1), change('b', 'warmth', -1),
                                       change('c', 'contrast', 1)])
        for value in values.values():
            self.assertAlmostEqual(value, 0.0, places=4)
        self.assertEqual(self.meter.whole_change(m), {'dL': 0.0, 'cast': 0.0, 'chroma': 0.0, 'contrast': 0.0})

    def test_zones_and_bands_are_read_and_regions_are_not(self):
        shadows_up = self.before.copy()
        dark = self.before.mean(-1) < np.percentile(self.before.mean(-1), 25)
        shadows_up[dark] = np.clip(shadows_up[dark] + 0.1, 0, 1)
        m = self.meter.measure(self.before, shadows_up, 'srgb', 'srgb')
        values = self.meter.values(m, [change('z', 'lightness', 1, scope={'type': 'zone', 'ref': 'shadows'}),
                                       change('r', 'lightness', 1, scope={'type': 'region', 'ref': 'mask_1'})])
        self.assertGreater(values['z'], 1.5)
        self.assertIsNone(values['r'])

    def test_the_colour_space_of_each_image_is_used(self):
        same = self.meter.measure(self.before, self.before, 'display_p3', 'srgb')
        self.assertGreater(abs(same['whole']['db']) + abs(same['whole']['da']), 0.1)   # the same numbers, two spaces

    def test_measure_files_is_the_12_nov_procedure(self):
        import cv2
        encode = lambda image: cv2.imencode('.jpg', np.round(image[:, :, ::-1] * 255).astype(np.uint8),
                                            [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        big = picture(600, 800, seed=2)
        record = self.meter.measure_files(encode(big), encode(np.clip(big * 0.8, 0, 1)))
        self.assertTrue(record['ok'])
        self.assertEqual(record['before_space'], 'srgb')                     # no profile: read as sRGB
        self.assertEqual(record['main']['shape'], [384, 512])                 # shrunk to 512 on the long edge
        values = self.meter.values(record['main'], [change('down', 'lightness', -1)])
        self.assertGreater(values['down'], 4.0)

    def test_a_check_passes_on_the_edit_and_fails_on_doing_nothing(self):
        darker = np.clip(self.before * 0.8, 0, 1)
        wanted = change('d', 'lightness', -1)
        passed = run_check(wanted, self.meter.values(self.meter.measure(self.before, darker, 'srgb', 'srgb'), [wanted])['d'], S)
        nothing = run_check(wanted, self.meter.values(self.meter.measure(self.before, self.before, 'srgb', 'srgb'),
                                                      [wanted])['d'], S)
        self.assertTrue(passed.passed)
        self.assertEqual(nothing.satisfaction, 0.0)

    def test_shrink_to(self):
        self.assertEqual(self.meter.shrink_to(picture(120, 160), (60, 80)).shape, (60, 80, 3))


@unittest.skipUnless(PREVIEW.exists() and VALIDATION.exists(), 'the preview run\'s stored pairs are not on this machine')
class RealPairs(unittest.TestCase):
    """The 48 pairs of the 25 Nov preview run (SFT validation pairs; their measured changes were made on
    our render of the person's settings, so the render, not the Lightroom final, is their own edit)."""

    def test_own_edits_pass_most_of_their_own_critical_checks(self):
        from .pool_reward import profile_name, read_pixels
        from PIL import Image
        index = json.loads((PREVIEW / 'inputs/INDEX.json').read_text())
        wanted = {row['pair_id'] for row in index}
        rows = {}
        for path in sorted((VALIDATION / 'shards').glob('*/prepared.jsonl.gz')):
            for line in gzip.open(path, 'rt'):
                row = json.loads(line)
                if row['pair_id'] in wanted:
                    rows[row['pair_id']] = row
        self.assertEqual(len(rows), 48)
        meter = facts.FactMeter()

        def space(path):
            with Image.open(path) as image:
                return facts.space_of(profile_name(image.info.get('icc_profile')))
        critical = passed = 0
        for row in rows.values():
            before_path, after_path = Path(row['images']['before']['path']), Path(row['images']['after']['path'])
            m = meter.measure(read_pixels(before_path)[0], read_pixels(after_path)[0], space(before_path), space(after_path))
            changes = [change(f['id'], f['attribute'], int(f['direction']), f.get('tier'), f['scope'])
                       for f in row['edit_facts'] if S.kind_of(f['attribute']) and f['scope']['type'] != 'region']
            values = meter.values(m, changes)
            for item in changes:
                result = run_check(item, values[item.id], S)
                if result.critical:
                    critical += 1
                    passed += result.passed
        self.assertGreater(critical, 150)
        self.assertGreaterEqual(passed / critical, 0.9)        # 167 of 175 (95%) on 25 Nov


if __name__ == '__main__':
    unittest.main()
