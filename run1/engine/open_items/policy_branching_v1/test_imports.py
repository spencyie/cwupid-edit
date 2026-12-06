"""Fresh processes prevent suite import order from hiding package cycles."""
import subprocess
import sys
import unittest


class ImportOrderTests(unittest.TestCase):
    def test_every_public_entry_point_imports_in_a_fresh_process(self):
        for first in ('import policy_branching_v1', 'import policy_decoder_v1', 'import policy_curve_events_v1.controller'):
            with self.subTest(first=first):
                code = first+'\nfrom policy_decoder_v1 import *\nfrom policy_branching_v1 import BranchPlan, IntegerChain\nassert StageSession.__module__ == "policy_decoder_v1.session"\nassert QueryKey.__module__ == "policy_decoder_v1.core"\n'
                result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
