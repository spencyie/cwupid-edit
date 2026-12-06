"""The stand-in quality model: every edit's quality gain is 0, so the reward's Q is quality.unchanged_value."""
from __future__ import annotations

import unittest

from editor import paths

paths.setup()

from training.fast.reward.settings import Settings  # noqa: E402
from training.fast.scorers.public import Done, PublicScorers, UnchangedQuality  # noqa: E402


class FakeJudge:
    def grade_many(self, triples, batch):
        return [3.0 for _ in triples]


class PublicScorerTest(unittest.TestCase):
    def setUp(self):
        self.settings = Settings.load()
        self.quality = UnchangedQuality(self.settings.get('quality.part_weight'))
        self.scorers = PublicScorers(self.quality, FakeJudge(), batch=4)

    def test_same_scores_for_every_image(self):
        parts = self.scorers.quality(['a', 'b', 'c'])
        self.assertEqual(parts[0], parts[1])
        self.assertEqual(set(parts[0]), set(self.settings.get('quality.part_weight')))

    def test_quality_gain_is_zero_and_q_is_unchanged_value(self):
        from training.fast.reward import formula
        parts = self.scorers.quality(['untouched', 'edited'])
        gain = formula.quality_gain(parts[1], parts[0], self.settings)
        self.assertEqual(gain, 0.0)
        self.assertEqual(formula.quality_value(gain, self.settings), self.settings.get('quality.unchanged_value'))

    def test_worker_path_answers_at_once(self):
        ticket = self.scorers.quality_start([None, None])
        self.assertIsInstance(ticket, Done)
        self.assertTrue(ticket.ready())
        self.assertEqual(len(ticket.result()), 2)
        self.assertIsNone(self.scorers.worker_inputs())


if __name__ == '__main__':
    unittest.main()
