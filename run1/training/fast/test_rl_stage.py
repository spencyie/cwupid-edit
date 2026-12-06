"""The stage tool lays out the pass the trainer lays out (training.fast.rl_stage). No renderer, no model.

Run: python -B -m unittest training.fast.test_rl_stage
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from training.fast import rl, rl_stage, rl_train, visits
from training.fast.test_rl_subset import manifest_rows, write_manifest
from training.fast.test_rl_visits import write_visits

N = 22


class Stages(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.work = Path(self._folder.name)
        self.manifest = write_manifest(self.work / 'pool.jsonl.gz', manifest_rows(N))       # 22 pairs of 11 photos
        self.visits = write_visits(self.work / 'rl-1', 'rl', [1], n=N)

    def tearDown(self):
        self._folder.cleanup()

    def trainer_plan(self, seed, groups):
        """What rl_train builds: its own manifest reader, the visit loader, the binding, the plan."""
        rows = rl_train.manifest_rows([self.manifest], identity=True)
        binding = visits.bind_rows(rows, visits.load_visits(self.visits, pool='rl'))
        plan = rl.NoRepeatPlan(len(rows), groups, shuffle_seed=seed, members=binding['eligible'],
                               photo_of=[row['before_sha256'] for row in rows])
        return rows, plan

    def test_the_stages_are_the_trainers_updates(self):
        summary = rl_stage.write_plan(self.manifest, self.visits, self.work / 'stages', shuffle_seed=7, groups=3,
                                      stage_updates=3)
        rows, plan = self.trainer_plan(7, 3)
        self.assertEqual((summary['pairs'], summary['updates_in_the_pass'], summary['no_repeat_photo']), (N, len(plan), True))
        self.assertEqual(summary['photo_repeats']['updates_with_a_repeated_photo'], 0)
        self.assertEqual(sum(stage['pairs'] for stage in summary['stages']), N)
        self.assertEqual([stage['stage'] for stage in summary['stages']], list(range(1, len(summary['stages']) + 1)))
        covered = []
        for stage in summary['stages']:
            updates = range(stage['first_update'], stage['max_updates'])
            self.assertEqual(stage['updates'], len(updates))
            pairs = [i for u in updates for i in plan.ids(u)]
            self.assertEqual(stage['pairs'], len(pairs))
            wanted = {rows[i]['before_sha256'] for i in pairs}
            listed = json.loads((self.work / 'stages' / stage['photos_file']).read_text())
            self.assertEqual(set(listed), wanted)                              # exactly the stage's photos
            for sha, obj in listed.items():
                self.assertEqual(obj['key'], 'objects/%s.jpg' % sha)
            self.assertEqual(stage['photo_bytes'], sum(obj['bytes'] for obj in listed.values()))
            self.assertEqual(sum(stage['kinds'].values()), len(pairs))
            covered += pairs
        self.assertEqual(sorted(covered), list(range(N)))
        self.assertEqual(summary['stages'][0]['photos_not_in_an_earlier_stage'], summary['stages'][0]['photos'])
        self.assertEqual(json.loads((self.work / 'stages/STAGES.json').read_text()), summary)

    def test_only_the_asked_stages_get_a_photos_file(self):
        summary = rl_stage.write_plan(self.manifest, self.visits, self.work / 'two', shuffle_seed=7, groups=3,
                                      stage_updates=3, stages=range(2, 3))
        self.assertEqual([stage.get('photos_file') for stage in summary['stages']][:3], [None, 'stage-02.photos.json', None])
        self.assertEqual(sorted(p.name for p in (self.work / 'two').iterdir()), ['STAGES.json', 'stage-02.photos.json'])
        with self.assertRaises(ValueError):
            rl_stage.write_plan(self.manifest, self.visits, self.work / 'x', shuffle_seed=7, groups=3, stage_updates=3,
                                stages=[99])
        self.assertEqual(rl_stage.stage_ranges(7, 3), [(1, 0, 3), (2, 3, 6), (3, 6, 7)])
        self.assertEqual(list(rl_stage._stages('2:4')), [2, 3, 4])


if __name__ == '__main__':
    unittest.main()
