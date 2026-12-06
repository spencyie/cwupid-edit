"""Run the compliance judge's own tests in a separate process.

The judge (run1/training/fast/judge/vendor/) and the reward (run1/training/fast/reward/vendor/luna_reward_20261110/)
each carry a vendored copy of the same measuring code, from different commits, imported under the same top-level module
names. The reward refuses to run if a module of that name resolves to another copy. In run 1 the judge and the RL
trainer never ran in one process, so neither copy is changed here; their tests run apart instead.
"""
from __future__ import annotations

import subprocess
import sys
import unittest

from editor import paths


class JudgeSuite(unittest.TestCase):
    def test_judge_tests_pass_in_their_own_process(self):
        result = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                                 '--override-ini', 'addopts=', 'run1/training/fast/judge'],
                                cwd=paths.REPO, env=paths.subprocess_env(), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-2000:])


if __name__ == '__main__':
    unittest.main()
