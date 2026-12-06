"""Actual installed hybrid-cache behavior on a tiny random architecture."""
import unittest
from .cache_probe import run_probe


class HybridCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_probe()

    def test_cache_contains_recurrent_and_attention_state(self):
        self.assertEqual(self.report['cache_classes'], ['LinearAttentionLayer', 'DynamicLayer'])
        self.assertIn('conv_states', self.report['cache_fields'][0])
        self.assertIn('recurrent_states', self.report['cache_fields'][0])
        self.assertIn('keys', self.report['cache_fields'][1])

    def test_discarding_whole_cache_preserves_fresh_outputs(self):
        self.assertEqual(self.report['fresh_repeat_max_error'], 0.)
        self.assertGreater(self.report['stale_max_difference'], .001)
        self.assertEqual(self.report['fresh_length'], 3)
        self.assertEqual(self.report['stale_length'], 7)

    def test_attention_only_reset_does_not_clear_recurrent_state(self):
        self.assertEqual(self.report['partial_attention_only_reset_length_before'], 0)
        self.assertGreater(self.report['partial_reset_max_difference'], .001)

    def test_editor_backbone_has_own_hidden_states_and_no_cache(self):
        self.assertTrue(self.report['backbone_no_cache_returned'])
        self.assertEqual(self.report['backbone_hidden_state_count'], 3)
        self.assertLess(self.report['backbone_fresh_max_error'], 1e-6)

    def test_greedy_generation_allocates_distinct_whole_hybrid_caches(self):
        self.assertTrue(self.report['greedy_repeated_tokens_equal'])
        self.assertTrue(self.report['generation_cache_objects_distinct'])
        self.assertEqual(self.report['generation_cache_classes'], ['LinearAttentionLayer', 'DynamicLayer'])


if __name__ == '__main__':
    unittest.main()
