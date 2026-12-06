import hashlib
import os
from pathlib import Path
import unittest
from .topology import audit_meta_topology


class MetaTopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ.get('POLICY_QWEN35_PIN', Path(__file__).parents[5]/
            'integration_validation_20261029/qwen35_context/pin'))
        if not (root/'pin_receipt.json').exists(): raise unittest.SkipTest('actual model metadata pin required')
        cls.report = audit_meta_topology(root, hashlib.sha256((root/'pin_receipt.json').read_bytes()).hexdigest())

    def test_all_248_language_targets_injected_by_actual_peft(self):
        self.assertEqual(self.report['target_count'], 248)
        self.assertEqual(self.report['targets'], self.report['injected_targets'])
        self.assertTrue(any('.linear_attn.in_proj_qkv' in n for n in self.report['targets']))
        self.assertTrue(any('.self_attn.q_proj' in n for n in self.report['targets']))

    def test_vision_and_projector_have_no_lora(self):
        self.assertEqual(self.report['vision_projector_lora_layers'], [])
        self.assertEqual(self.report['non_language_trainable_parameters'], 0)

    def test_no_actual_weight_tensor_storage_or_forward(self):
        self.assertEqual(self.report['non_meta_tensors'], 0)
        self.assertTrue(self.report['all_parameter_and_buffer_devices_meta'])
        self.assertEqual(self.report['logical_adapter_parameters']['assessor'],
            2*self.report['logical_adapter_parameters']['editor'])


if __name__ == '__main__': unittest.main()
