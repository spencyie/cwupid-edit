"""CPU tests of the thin adapters. Tiny arrays only; no model is loaded.

LPIPS and FLIP run only where their packages are installed. They were not
installed on the machine this was written on, so those two tests were skipped
there; see the README.
"""
from __future__ import annotations

import importlib.util
import unittest

from .adapters import CallableJudge, CombinedMetrics, CwupidQuality, PairMeasureMeter
from .test_support import DEFAULT as S, change


def has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def flat(value, size=16):
    import numpy
    return numpy.full((size, size, 3), value, dtype=numpy.float64)


# Test pairs of Sharma, Wu and Dalal (2005), "The CIEDE2000 color-difference formula": Lab, Lab, expected.
SHARMA = (((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
          ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
          ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
          ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
          ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
          ((50.0, 2.5, 0.0), (50.0, 0.0, -2.5), 4.3065),
          ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
          ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082))


class Ciede(unittest.TestCase):
    """The numpy CIEDE2000: nothing beyond numpy is needed for the default distance."""

    def test_the_published_test_pairs(self):
        from .adapters import delta_e_2000
        for first, second, expected in SHARMA:
            self.assertAlmostEqual(float(delta_e_2000(first, second)), expected, places=4, msg=(first, second))
            self.assertAlmostEqual(float(delta_e_2000(second, first)), expected, places=4)

    def test_identical_images_are_zero_apart_and_a_brighter_one_is_not(self):
        from .adapters import Ciede2000
        metric = Ciede2000()
        self.assertEqual(metric(flat(0.5), flat(0.5)), 0.0)
        small, large = metric(flat(0.52), flat(0.5)), metric(flat(0.7), flat(0.5))
        self.assertGreater(small, 0.0)
        self.assertGreater(large, small)
        self.assertAlmostEqual(metric(flat(0.7), flat(0.5)), metric(flat(0.5), flat(0.7)), places=6)

    @unittest.skipUnless(has('skimage'), 'scikit-image is not installed')
    def test_it_agrees_with_scikit_image_on_a_picture(self):
        import numpy
        from skimage.color import deltaE_ciede2000, rgb2lab
        from .adapters import Ciede2000
        rng = numpy.random.default_rng(0)
        a, b = rng.uniform(0, 1, (40, 50, 3)), rng.uniform(0, 1, (40, 50, 3))
        theirs = float(deltaE_ciede2000(rgb2lab(a), rgb2lab(b)).mean())
        self.assertAlmostEqual(Ciede2000()(a, b), theirs, places=2)
        near = numpy.clip(a + 0.02, 0, 1)
        self.assertAlmostEqual(Ciede2000()(near, a), float(deltaE_ciede2000(rgb2lab(near), rgb2lab(a)).mean()), places=2)

    def test_it_plugs_into_the_combined_metrics(self):
        from .adapters import Ciede2000
        got = CombinedMetrics(ciede2000=Ciede2000()).distances(flat(0.6), flat(0.5))
        self.assertGreater(got['ciede2000'], 0.0)
        self.assertIsNone(got['flip'])
        self.assertIsNone(got['lpips'])


class Blends(unittest.TestCase):
    def test_cielab_round_trip_and_blend_ends(self):
        import numpy
        from .adapters import blend_lab, lab_to_srgb, srgb_to_lab
        rng = numpy.random.default_rng(1)
        a, b = rng.uniform(0, 1, (20, 30, 3)), rng.uniform(0, 1, (20, 30, 3))
        numpy.testing.assert_allclose(lab_to_srgb(srgb_to_lab(a)), a, atol=1e-9)
        numpy.testing.assert_allclose(blend_lab(a, b, 0.0), a, atol=1e-6)
        numpy.testing.assert_allclose(blend_lab(a, b, 1.0), b, atol=1e-6)
        half = srgb_to_lab(blend_lab(a, b, 0.5))
        inside = (blend_lab(a, b, 0.5) > 0.01).all(-1) & (blend_lab(a, b, 0.5) < 0.99).all(-1)
        numpy.testing.assert_allclose(half[inside], ((srgb_to_lab(a) + srgb_to_lab(b)) / 2)[inside], atol=1e-3)
        over = blend_lab(a, b, 1.5)
        self.assertGreaterEqual(float(over.min()), 0.0)
        self.assertLessEqual(float(over.max()), 1.0)


@unittest.skipUnless(has('lpips') and has('torch'), 'the lpips package is not installed')
class LpipsMetric(unittest.TestCase):
    def test_identical_images_are_zero_apart(self):
        from .adapters import Lpips
        metric = Lpips()
        self.assertAlmostEqual(metric(flat(0.5, 64), flat(0.5, 64)), 0.0, places=5)
        self.assertGreater(metric(flat(0.9, 64), flat(0.1, 64)), 0.0)


@unittest.skipUnless(has('flip_evaluator') and has('numpy'), 'the flip_evaluator package is not installed')
class FlipMetric(unittest.TestCase):
    def test_identical_images_are_zero_apart(self):
        from .adapters import Flip
        metric = Flip()
        self.assertAlmostEqual(metric(flat(0.5, 64), flat(0.5, 64)), 0.0, places=5)
        self.assertGreater(metric(flat(0.9, 64), flat(0.1, 64)), 0.0)


class Combined(unittest.TestCase):
    def test_each_metric_is_one_function(self):
        metrics = CombinedMetrics(ciede2000=lambda a, b: 3, flip=lambda a, b: 0.1, lpips=lambda a, b: 0.2)
        self.assertEqual(metrics.distances('result', 'final'), {'ciede2000': 3.0, 'flip': 0.1, 'lpips': 0.2})


class Meter(unittest.TestCase):
    """PairMeasureMeter against stand-ins shaped like the labeling code's measure_pair and measure_fact."""

    MEASUREMENT = {'whole': {'dL': -6.0, 'da': 1.0, 'db': -3.5, 'chroma_rel': 0.2, 'contrast_rel': -0.1},
                   'zones': {'shadows': {'in': {'dL': 4.0}}}}

    @staticmethod
    def measure_fact(scope, attribute, measurement):
        if scope['type'] == 'whole':
            key = {'lightness': 'dL', 'warmth': 'db', 'contrast': 'contrast_rel'}.get(attribute)
            value = measurement['whole'].get(key)
        else:
            value = (measurement['zones'].get(scope['ref']) or {}).get('in', {}).get('dL')
        return {'measurable': value is not None, 'value': value}

    def meter(self):
        self.calls = []

        def measure_pair(before, after, space):
            self.calls.append((before, after, space))
            return self.MEASUREMENT
        return PairMeasureMeter(measure_pair, self.measure_fact, space='display_p3')

    def test_a_change_is_signed_by_the_way_the_request_asks(self):
        changes = (change('darker', 'lightness', direction=-1), change('brighter', 'lightness', direction=1),
                   change('cooler', 'warmth', direction=-1),
                   change('shadows', 'lightness', direction=1, scope={'type': 'zone', 'ref': 'shadows'}),
                   change('nowhere', 'lightness', direction=1, scope={'type': 'zone', 'ref': 'highlights'}))
        got = self.meter().measure('before', 'after', changes)
        self.assertEqual(got, {'darker': 6.0, 'brighter': -6.0, 'cooler': 3.5, 'shadows': 4.0, 'nowhere': None})
        self.assertEqual(self.calls, [('before', 'after', 'display_p3')])

    def test_the_whole_picture_change_is_given_by_scale(self):
        got = self.meter().whole_change('before', 'after')
        self.assertEqual(got, {'dL': 6.0, 'cast': 3.5, 'chroma': 0.2, 'contrast': 0.1})
        self.assertEqual(set(got), set(S.get('nothing_named_rules.min_visible_change.kinds')))


class Cwupid(unittest.TestCase):
    RAW = {'ava': 5.5, 'para_aesthetic': 3.4, 'tad66k': 0.55, 'para_colour': 3.0, 'para_light': 3.2,
           'para_quality': 3.6}
    STANDARDIZE = {'aesthetic_appeal': {'ava': (5.0, 0.5), 'para_aesthetic': (3.0, 0.4), 'tad66k': (0.5, 0.05)},
                   'para_look': {'para_aesthetic': (0.0, 0.4), 'para_colour': (0.0, 0.5), 'para_light': (0.0, 0.4),
                                 'para_quality': (0.0, 0.3)}}

    def test_each_part_is_the_plain_mean_of_its_standardized_outputs(self):
        scorer = CwupidQuality(lambda image: self.RAW, self.STANDARDIZE, S)
        got = scorer.parts('image')
        self.assertAlmostEqual(got['aesthetic_appeal'], (1.0 + 1.0 + 1.0) / 3)
        self.assertAlmostEqual(got['para_look'], (8.5 + 6.0 + 8.0 + 12.0) / 4)
        self.assertEqual(set(got), set(S.get('quality.part_weight')))

    def test_portraitcraft_is_not_an_output(self):
        # reward.quality_no_portraitcraft (DECIDED 18 Nov).
        outputs = {name for names in S.get('quality.part_outputs').values() for name in names}
        self.assertFalse(any('portrait' in name for name in outputs))

    def test_a_missing_output_leaves_its_part_unmeasured(self):
        raw = dict(self.RAW, tad66k=None)
        got = CwupidQuality(lambda image: raw, self.STANDARDIZE, S).parts('image')
        self.assertIsNone(got['aesthetic_appeal'])
        self.assertIsNotNone(got['para_look'])

    def test_missing_constants_are_refused_when_it_is_built(self):
        with self.assertRaises(ValueError):
            CwupidQuality(lambda image: self.RAW, {'aesthetic_appeal': self.STANDARDIZE['aesthetic_appeal']}, S)


class JudgeAdapter(unittest.TestCase):
    def test_it_passes_the_three_inputs_through(self):
        seen = []
        judge = CallableJudge(lambda untouched, result, request: seen.append((untouched, result, request)) or 4)
        self.assertEqual(judge.grade('untouched', 'result', 'make it warmer'), 4.0)
        self.assertEqual(seen, [('untouched', 'result', 'make it warmer')])
        self.assertIsNone(CallableJudge(lambda *a: None).grade('u', 'r', 'x'))


if __name__ == '__main__':
    unittest.main()
