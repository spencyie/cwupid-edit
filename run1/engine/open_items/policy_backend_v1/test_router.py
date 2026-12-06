"""Actual PEFT isolation on tiny random Qwen3.5; no optimizer or weights download."""
from concurrent.futures import ThreadPoolExecutor
import copy
import threading
import unittest
from unittest.mock import patch

import torch
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import Qwen3_5ForCausalLM
from policy_context_v2.cache_probe import tiny_config
from . import AdapterRouter, BackendHeld, checkpoint_sha256

ALLOWANCE = 2**20  # Unit-fixture host-read budget, not a campaign model allowance.


def fixture():
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(37)
        base = Qwen3_5ForCausalLM(tiny_config()).eval()
        reference = copy.deepcopy(base)
        targets = [n for n, m in reference.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith('model.layers.')]
        options = dict(r=2, lora_alpha=2, lora_dropout=0., target_modules=targets, task_type=TaskType.CAUSAL_LM)
        actor = get_peft_model(base, LoraConfig(**options), adapter_name='editor')
        actor.add_adapter('assessor', LoraConfig(**options))
        # Fixed interventions, not learned weights or owner/production labels.
        with torch.no_grad():
            for layer in actor.modules():
                if isinstance(layer, LoraLayer):
                    for role, scale in [('editor', .07), ('assessor', -.04)]:
                        layer.lora_A[role].weight.uniform_(-.2, .2)
                        layer.lora_B[role].weight.fill_(scale)
    return actor, reference


def expected(actor, reference):
    return {role: checkpoint_sha256(model, max_tensor_bytes=ALLOWANCE)
        for role, model in [('actor', actor), ('reference', reference)]}


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.actor, self.reference = fixture()
        self.router = AdapterRouter(self.actor, self.reference,
            adapter_names={'editor': 'editor', 'assessor': 'assessor'},
            expected_checkpoint_sha256=expected(self.actor, self.reference), max_tensor_bytes=ALLOWANCE)
        self.addCleanup(self.router.close)
        self.ids = torch.tensor([[1, 2, 3, 4]])

    def run_role(self, role, operation=None):
        operation = operation or (lambda model: model.model(input_ids=self.ids, past_key_values=None,
            use_cache=False, output_hidden_states=True, return_dict=True).last_hidden_state.clone())
        return self.router.run(role, operation, component_identity_sha256=self.router.component_identity(role))

    def test_roles_select_distinct_actual_outputs_and_park_disabled(self):
        first = self.run_role('editor'); assessment = self.run_role('assessor'); repeated = self.run_role('editor')
        reference = self.run_role('reference')
        torch.testing.assert_close(first['output'], repeated['output'], rtol=0, atol=0)
        self.assertGreater(float((first['output']-assessment['output']).abs().max()), 1e-4)
        self.assertGreater(float((reference['output']-first['output']).abs().max()), 1e-4)
        self.assertEqual(assessment['receipt']['active_adapter'], 'assessor')
        self.assertTrue(reference['receipt']['independent_reference'])
        self.assertTrue(all(m.disable_adapters for m in self.router._layers.values()))
        self.assertFalse(any(p.requires_grad for p in self.actor.parameters()))
        self.assertFalse(first['output'].requires_grad)

    def test_default_peft_activation_would_enable_gradients(self):
        actor, _ = fixture(); actor.requires_grad_(False); actor.set_adapter('assessor')
        self.assertGreater(sum(p.numel() for p in actor.parameters() if p.requires_grad), 0)
        def check(model):
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertTrue(torch.is_inference_mode_enabled())
            return model.model(input_ids=self.ids, use_cache=False).last_hidden_state
        self.run_role('assessor', check)

    def test_reference_really_runs_own_model_and_preserves_its_weights(self):
        before = checkpoint_sha256(self.reference, max_tensor_bytes=ALLOWANCE)
        calls = []
        hook = self.reference.model.register_forward_pre_hook(lambda module, args: calls.append(id(module)))
        self.addCleanup(hook.remove)
        self.run_role('editor'); self.assertEqual(calls, [])
        self.run_role('reference'); self.assertEqual(calls, [id(self.reference.model)])
        self.assertEqual(before, checkpoint_sha256(self.reference, max_tensor_bytes=ALLOWANCE))
        self.assertEqual(set(self.router.identity['adapter_names']), {'editor', 'assessor'})

    def test_concurrent_roles_are_serialized_without_adapter_mix(self):
        roles = ['editor', 'assessor', 'reference']*4
        baseline = {r: self.run_role(r)['output'] for r in set(roles)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(self.run_role, roles))
        for role, result in zip(roles, results):
            torch.testing.assert_close(result['output'], baseline[role], rtol=0, atol=0)

    def test_component_mismatch_never_invokes_operation(self):
        calls = []
        with self.assertRaises(ValueError):
            self.router.run('assessor', lambda m: calls.append(m), component_identity_sha256=self.router.component_identity('editor'))
        self.assertEqual(calls, []); self.run_role('editor')

    def test_mid_operation_adapter_switch_refused_at_forward(self):
        def change(model):
            self.actor.set_adapter('editor', inference_mode=True)
            return model.model(input_ids=self.ids, use_cache=False)
        with self.assertRaises(BackendHeld): self.run_role('assessor', change)
        with self.assertRaises(BackendHeld): self.run_role('editor')

    def test_reference_cannot_call_actor_and_actor_cannot_call_reference(self):
        with self.assertRaises(BackendHeld):
            self.run_role('reference', lambda model: self.actor.get_base_model().model(input_ids=self.ids))

    def test_actor_cannot_borrow_reference_hidden_forward(self):
        with self.assertRaises(BackendHeld):
            self.run_role('editor', lambda model: self.reference.model(input_ids=self.ids))

    def test_weight_mutation_before_forward_holds(self):
        with torch.no_grad(): next(self.actor.parameters()).add_(.1)
        with self.assertRaises(BackendHeld): self.run_role('editor')

    def test_weight_mutation_during_operation_does_not_return_result(self):
        def mutate(model):
            result = model.model(input_ids=self.ids, use_cache=False)
            with torch.no_grad(): next(model.parameters()).add_(.1)
            return result
        with self.assertRaises(BackendHeld): self.run_role('editor', mutate)
        with self.assertRaises(BackendHeld): self.run_role('reference')

    def test_config_or_train_mode_mutation_holds(self):
        self.reference.train()
        with self.assertRaises(BackendHeld): self.run_role('reference')

    def test_callback_error_holds_without_retry(self):
        calls = []
        def fail(model):
            calls.append(1); raise RuntimeError('fixture failure')
        with self.assertRaises(RuntimeError): self.run_role('editor', fail)
        with self.assertRaises(BackendHeld): self.run_role('editor', fail)
        self.assertEqual(calls, [1])

    def test_nested_operation_refused_without_deadlock(self):
        with self.assertRaises(BackendHeld): self.run_role('editor', lambda model: self.run_role('assessor'))

    def test_foreign_tensor_alias_and_checkpoint_drift_refused(self):
        actor, reference = fixture()
        pin = expected(actor, reference)
        reference.model.embed_tokens.weight = actor.get_base_model().model.embed_tokens.weight
        with self.assertRaises(ValueError):
            AdapterRouter(actor, reference, adapter_names={'editor': 'editor', 'assessor': 'assessor'},
                expected_checkpoint_sha256=pin, max_tensor_bytes=ALLOWANCE)
        actor, reference = fixture(); pin = expected(actor, reference); pin['actor'] = '0'*64
        with self.assertRaises(ValueError):
            AdapterRouter(actor, reference, adapter_names={'editor': 'editor', 'assessor': 'assessor'},
                expected_checkpoint_sha256=pin, max_tensor_bytes=ALLOWANCE)

    def test_fingerprint_is_bounded_and_refuses_meta(self):
        with self.assertRaises(ValueError): checkpoint_sha256(self.reference, max_tensor_bytes=1)
        with torch.device('meta'): meta = Qwen3_5ForCausalLM(tiny_config())
        with self.assertRaises(ValueError): checkpoint_sha256(meta, max_tensor_bytes=ALLOWANCE)

    def test_editor_assessor_adapter_storage_cannot_alias(self):
        actor, reference = fixture()
        layer = next(m for m in actor.modules() if isinstance(m, LoraLayer))
        layer.lora_A['assessor'].weight = layer.lora_A['editor'].weight
        with self.assertRaisesRegex(ValueError, 'share storage'):
            AdapterRouter(actor, reference, adapter_names={'editor': 'editor', 'assessor': 'assessor'},
                expected_checkpoint_sha256=expected(actor, reference), max_tensor_bytes=ALLOWANCE)

    def test_each_layer_needs_both_adapters(self):
        actor, reference = fixture()
        layer = next(m for m in actor.modules() if isinstance(m, LoraLayer))
        del layer.lora_B['assessor']
        with self.assertRaisesRegex(ValueError, 'both independent'):
            AdapterRouter(actor, reference, adapter_names={'editor': 'editor', 'assessor': 'assessor'},
                expected_checkpoint_sha256=expected(actor, reference), max_tensor_bytes=ALLOWANCE)

    def test_unqualified_extra_adapter_and_merged_weights_refused(self):
        actor, reference = fixture()
        actor.add_adapter('extra', copy.deepcopy(actor.peft_config['editor']))
        with self.assertRaises(ValueError):
            AdapterRouter(actor, reference, adapter_names={'editor': 'editor', 'assessor': 'assessor'},
                expected_checkpoint_sha256=expected(actor, reference), max_tensor_bytes=ALLOWANCE)
        actor, reference = fixture(); actor.merge_adapter(adapter_names=['editor'])
        with self.assertRaises(ValueError):
            AdapterRouter(actor, reference, adapter_names={'editor': 'editor', 'assessor': 'assessor'},
                expected_checkpoint_sha256=expected(actor, reference), max_tensor_bytes=ALLOWANCE)

    def test_foreign_thread_cannot_enter_active_lease(self):
        def foreign(model):
            def attempt():
                with torch.inference_mode(): return model.model(input_ids=self.ids, use_cache=False)
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(attempt).result(timeout=5)
        with self.assertRaises(BackendHeld): self.run_role('editor', foreign)
        with self.assertRaises(BackendHeld): self.run_role('assessor')

    def test_parking_failure_holds_and_does_not_publish_output(self):
        with patch.object(self.actor.base_model, 'disable_adapter_layers', side_effect=OSError('fixture park failure')):
            with self.assertRaises(BackendHeld): self.run_role('editor')
        with self.assertRaises(BackendHeld): self.run_role('assessor')

    def test_configuration_mutation_holds(self):
        self.actor.get_base_model().config.rope_parameters['rope_theta'] += 1
        with self.assertRaises(BackendHeld): self.run_role('editor')

    def test_closed_backend_does_not_accept_new_calls(self):
        self.router.close()
        with self.assertRaises(BackendHeld): self.run_role('editor')


if __name__ == '__main__': unittest.main()
