"""The command line runs without any download, and says plainly what is missing."""
from __future__ import annotations

import subprocess
import sys
import unittest

from editor import cli, paths, weights


class CliTest(unittest.TestCase):
    def test_status_runs_without_downloads(self):
        self.assertEqual(cli.main(['status']), 0)

    def test_edit_without_weights_stops_with_the_release_message(self):
        if not weights.missing_editor():
            self.skipTest('weights are present')
        with self.assertRaises(SystemExit) as stop:
            weights.require_all()
        self.assertIn('not released yet', str(stop.exception))

    def test_training_modules_import(self):
        for module, _ in cli.MODULES.values():
            code = subprocess.run([sys.executable, '-c', 'import importlib; importlib.import_module(%r)' % module],
                                  env=paths.subprocess_env(), cwd=paths.REPO, capture_output=True, text=True)
            self.assertEqual(code.returncode, 0, module + ': ' + code.stderr[-500:])


if __name__ == '__main__':
    unittest.main()
