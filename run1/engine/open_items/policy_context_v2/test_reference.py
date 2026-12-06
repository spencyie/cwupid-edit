"""Same public editor conditioning, separate single-use frozen-reference inputs."""
import unittest
import torch
from action_units_v2 import digest
from . import test_context as fixtures


class ReferenceContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): fixtures.ContextTests.setUpClass.__func__(cls)

    def setUp(self): fixtures.ContextTests.setUp(self)

    def episode(self): return fixtures.ContextTests.episode(self)

    def program(self): return fixtures.ContextTests.program(self)

    def test_reference_has_own_single_use_tensors_and_same_exact_conditioning(self):
        episode = self.episode(); ticket = episode.reserve_attempt(); reference_id = digest('synthetic frozen reference policy')
        actor = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        reference = self.budget.prepare(episode, self.request, role='reference', ticket=ticket, reference_identity_sha256=reference_id)
        self.assertEqual(actor.receipt['conditioning_sha256'], reference.receipt['conditioning_sha256'])
        self.assertEqual(actor.receipt['messages_sha256'], reference.receipt['messages_sha256'])
        self.assertEqual(reference.receipt['role'], 'reference'); self.assertEqual(reference.receipt['public_prompt_role'], 'editor')
        self.assertEqual(reference.receipt['component_identity_sha256'], reference_id)
        self.assertEqual(reference.receipt['conditioning_policy_identity_sha256'], digest('synthetic editor'))
        first = actor.backbone_inputs(episode, component_identity_sha256=digest('synthetic editor'))
        second = reference.reference_backbone_inputs(episode, component_identity_sha256=reference_id)
        for name in first:
            if isinstance(first[name], torch.Tensor):
                self.assertTrue(torch.equal(first[name], second[name])); self.assertNotEqual(first[name].data_ptr(), second[name].data_ptr())
            else: self.assertEqual(first[name], second[name])
        self.assertIsNone(second['past_key_values']); self.assertFalse(second['use_cache'])
        self.assertTrue(second['output_hidden_states']); self.assertEqual(reference.receipt['reserved_generation_tokens'], 0)
        with self.assertRaises(ValueError): reference.reference_backbone_inputs(episode, component_identity_sha256=reference_id)

    def test_reference_identity_cannot_relabel_editor_or_assessor(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        for reference_id in (None, digest('synthetic editor'), digest('synthetic assessor')):
            with self.assertRaises(ValueError): self.budget.prepare(episode, self.request, role='reference', ticket=ticket,
                reference_identity_sha256=reference_id)
        with self.assertRaises(ValueError): self.budget.prepare(episode, self.request, role='editor', ticket=ticket,
            reference_identity_sha256=digest('synthetic frozen reference'))
        packet = self.budget.prepare(episode, self.request, role='reference', ticket=ticket,
            reference_identity_sha256=digest('synthetic frozen reference'))
        with self.assertRaises(ValueError): packet.backbone_inputs(episode, component_identity_sha256=digest('synthetic frozen reference'))

    def test_advanced_episode_or_mutated_reference_tensor_refuses_handoff(self):
        episode = self.episode(); ticket = episode.reserve_attempt(); reference_id = digest('synthetic frozen reference')
        packet = self.budget.prepare(episode, self.request, role='reference', ticket=ticket, reference_identity_sha256=reference_id)
        packet._batch['input_ids'][0, 0] += 1
        with self.assertRaises(ValueError): packet.reference_backbone_inputs(episode, component_identity_sha256=reference_id)
        packet = self.budget.prepare(episode, self.request, role='reference', ticket=ticket, reference_identity_sha256=reference_id)
        episode.execute_reserved(ticket, fixtures.ContextTests.program(self))
        with self.assertRaises(ValueError): packet.reference_backbone_inputs(episode, component_identity_sha256=reference_id)

    def test_repair_reference_preserves_actual_preview_and_own_assessment(self):
        episode = self.episode(); initial = fixtures.ContextTests.initial(self, episode)
        assessment = fixtures.ContextTests.assessment(self, episode, initial)
        ticket = episode.reserve_attempt(repair_trigger=assessment); reference_id = digest('synthetic frozen reference')
        actor = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        reference = self.budget.prepare(episode, self.request, role='reference', ticket=ticket, reference_identity_sha256=reference_id)
        self.assertEqual(actor.receipt['phase'], 'replacement'); self.assertEqual(len(reference.receipt['observations']), 2)
        self.assertEqual(actor.receipt['observed_output_sha256'], initial['output_sha256'])
        self.assertEqual(actor.receipt['conditioning_sha256'], reference.receipt['conditioning_sha256'])
        self.assertEqual(actor.receipt['tensor_bindings'], reference.receipt['tensor_bindings'])
        self.assertEqual(actor.receipt['visible_body_sha256'], reference.receipt['visible_body_sha256'])
