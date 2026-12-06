"""Actual pinned processor, synthetic rendered observations, no model weights."""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from action_units_v2 import digest
from policy_tools_v4 import ToolsSession, payload
from policy_replace_v1 import DurableReplacementEpisode
from policy_replace_v1 import test_episode as fixtures
from . import Qwen35Context, ContextOverflow


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        fixtures.EpisodeTests.setUpClass.__func__(cls)
        cls.pin = Path(os.environ.get('POLICY_QWEN35_PIN', Path(__file__).parents[5]/
            'integration_validation_20261029/qwen35_context/pin'))
        if not (cls.pin/'pin_receipt.json').exists():
            raise unittest.SkipTest('pinned Qwen3.5 tokenizer/processor metadata absent')
        cls.pin_sha = hashlib.sha256((cls.pin/'pin_receipt.json').read_bytes()).hexdigest()
        cls.options = {'role_prompts': {'editor': 'Synthetic fixture: condition the structured edit decoder.',
            'assessor': 'Synthetic fixture: assess the actual edit against the request. Do not assign reward.'},
            'context_limit': 24576, 'min_pixels': 65536, 'max_pixels': 262144, 'assessor_generation_tokens': 512}
        cls.budget = Qwen35Context(cls.pin, cls.pin_sha, **cls.options)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='qwen35-context-fixture-')
        self.addCleanup(self.temp.cleanup)
        self.request = {'text': 'Lighten the synthetic image; preserve ciel_été_空.', 'requirements': ['lighting', 'protection']}

    def episode(self, **overrides):
        settings = dict(policy_identity_sha256=digest('synthetic editor'), request_sha256=digest(self.request),
            requirement_ids=['lighting', 'protection'], assessor_identity_sha256=digest('synthetic assessor'),
            comparison_identity_sha256=digest('synthetic independent comparison'))
        settings.update(overrides)
        path = Path(self.temp.name)/('episode'+str(len(list(Path(self.temp.name).glob('*.sqlite'))))+'.sqlite')
        episode = DurableReplacementEpisode.create(path, ToolsSession.diagnostic(self.renderer, fixtures.image()), **settings)
        self.addCleanup(episode.close)
        return episode

    def program(self):
        return payload([{'op': 'mask', 'params': {'name': 'ciel_été_空',
            'spec': {'kind': 'linear', 'zero': [0, 0], 'full': [1, 0]}}},
            {'op': 'exposure', 'params': {'Exposure2012': .12345678901234567, 'target': 'ciel_été_空'}}])

    def initial(self, episode):
        ticket = episode.reserve_attempt()
        return episode.execute_reserved(ticket, self.program())

    def assessment(self, episode, initial):
        value = {'episode_id': episode.snapshot()['episode_id'], 'attempt_id': initial['attempt_id'],
            'output_sha256': initial['output_sha256'], 'assessor_identity_sha256': digest('synthetic assessor'),
            'text': 'Synthetic assessment fixture only: ciel_été_空 remains partially dark.', 'flags': ['partial']}
        return {**value, 'evidence_sha256': digest(value)}

    def capture(self, episode, *, role, ticket=None):
        actual = self.budget._processor.apply_chat_template
        with patch.object(self.budget._processor, 'apply_chat_template', wraps=actual) as call:
            result = self.budget.prepare(episode, self.request, role=role, ticket=ticket)
        messages = call.call_args.args[0]
        body = json.loads(messages[1]['content'][-1]['text'])
        return result, body, call.call_args.kwargs

    def test_editor_uses_actual_batch_without_language_tool_schema(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        packet, body, kwargs = self.capture(episode, role='editor', ticket=ticket)
        receipt = packet.receipt
        batch = packet.consume(episode, role='editor', component_identity_sha256=digest('synthetic editor'))
        self.assertEqual(batch['input_ids'].shape[1], receipt['input_tokens'])
        self.assertIn('pixel_values', receipt['tensor_bindings'])
        self.assertIn('mm_token_type_ids', receipt['tensor_bindings'])
        self.assertEqual(receipt['reserved_generation_tokens'], 0)
        self.assertEqual(len(receipt['observations']), 1)
        self.assertEqual(body['request'], self.request)
        self.assertNotIn('applied_state', body)
        self.assertNotIn('tools', kwargs); self.assertFalse(kwargs['enable_thinking'])
        self.assertFalse(receipt['tool_schema_in_language_prompt'])
        self.assertFalse(receipt['messages_truncated']); self.assertFalse(receipt['observations_dropped'])

    def test_assessor_binds_actual_public_state_and_separate_identity(self):
        episode = self.episode(); initial = self.initial(episode)
        packet, body, _ = self.capture(episode, role='assessor')
        receipt = packet.receipt
        self.assertEqual(receipt['component_identity_sha256'], digest('synthetic assessor'))
        self.assertEqual(receipt['observed_output_sha256'], initial['output_sha256'])
        self.assertEqual(body['applied_state']['calls'], initial['calls'])
        self.assertEqual(body['applied_state']['mask_readback'], initial['receipt']['runtime']['masks'])
        self.assertEqual(set(body['applied_state']), {'attempt_id', 'calls', 'program_sha256', 'output_sha256', 'mask_readback'})
        self.assertEqual(receipt['reserved_generation_tokens'], 512)
        self.assertEqual(len(receipt['observations']), 2)
        with self.assertRaises(ValueError): packet.consume(episode, role='editor', component_identity_sha256=digest('synthetic editor'))
        packet.consume(episode, role='assessor', component_identity_sha256=digest('synthetic assessor'))

    def test_repair_reads_exact_own_assessment_and_full_precision_state(self):
        episode = self.episode(); initial = self.initial(episode)
        assessment = self.assessment(episode, initial)
        ticket = episode.reserve_attempt(repair_trigger=assessment)
        packet, body, _ = self.capture(episode, role='editor', ticket=ticket)
        self.assertEqual(body['own_assessment']['text'], assessment['text'])
        self.assertEqual(body['applied_state']['calls'], initial['calls'])
        self.assertEqual(body['request'], self.request)
        self.assertEqual(packet.receipt['phase'], 'replacement')
        self.assertEqual(len(packet.receipt['observations']), 2)

    def test_repair_refuses_unbound_or_changed_assessment_text(self):
        episode = self.episode(); initial = self.initial(episode)
        assessment = self.assessment(episode, initial); assessment['text'] += ' changed'
        ticket = episode.reserve_attempt(repair_trigger=assessment)
        with self.assertRaises(ValueError): self.budget.prepare(episode, self.request, role='editor', ticket=ticket)

    def test_invalid_initial_uses_real_error_without_inventing_preview(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        initial = episode.execute_reserved(ticket, {'calls': 'wrong'})
        ticket = episode.reserve_attempt()
        packet, body, _ = self.capture(episode, role='editor', ticket=ticket)
        self.assertEqual(body['policy_invalid_initial']['reason'], initial['reason'])
        self.assertNotIn('own_assessment', body)
        self.assertNotIn('applied_state', body)
        self.assertEqual(len(packet.receipt['observations']), 1)

    def test_assessor_requires_real_candidate(self):
        episode = self.episode()
        with self.assertRaises(ValueError): self.budget.prepare(episode, self.request, role='assessor')

    def test_backbone_and_assessment_handoffs_force_separate_fresh_call_controls(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        packet = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        with self.assertRaises(ValueError): packet.assessment_inputs(episode, component_identity_sha256=digest('synthetic editor'))
        controls = packet.backbone_inputs(episode, component_identity_sha256=digest('synthetic editor'))
        self.assertIsNone(controls['past_key_values']); self.assertFalse(controls['use_cache'])
        self.assertTrue(controls['output_hidden_states'])
        episode.execute_reserved(ticket, self.program())
        packet = self.budget.prepare(episode, self.request, role='assessor')
        controls = packet.assessment_inputs(episode, component_identity_sha256=digest('synthetic assessor'))
        self.assertIsNone(controls['past_key_values']); self.assertTrue(controls['use_cache'])
        self.assertEqual(controls['cache_implementation'], 'dynamic')
        self.assertFalse(controls['do_sample']); self.assertEqual(controls['num_return_sequences'], 1)
        self.assertEqual(controls['max_new_tokens'], 512)

    def test_output_and_original_views_align_without_mutating_native_pixels(self):
        episode = self.episode(); before = episode.image('original'); self.initial(episode)
        observed = episode.image('current')
        packet = self.budget.prepare(episode, self.request, role='assessor')
        receipt = packet.receipt
        self.assertEqual(receipt['image_grid_thw'][0], receipt['image_grid_thw'][1])
        self.assertEqual(receipt['observations'][0]['view_shape'], receipt['observations'][1]['view_shape'])
        self.assertEqual(receipt['observations'][0]['renderer_shape'], [40, 60, 3])
        self.assertNotEqual(receipt['observations'][0]['renderer_shape'], receipt['observations'][1]['renderer_shape'])
        np.testing.assert_array_equal(episode.image('original'), before)
        np.testing.assert_array_equal(episode.image('current'), observed)

    def test_pixel_tensor_tampering_is_detected_even_when_input_ids_match(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        packet = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        packet._batch['pixel_values'].flatten()[0] += 1
        with self.assertRaises(ValueError): packet.consume(episode, role='editor', component_identity_sha256=digest('synthetic editor'))

    def test_token_tensor_or_cache_argument_tampering_refused(self):
        for name in ('input_ids', 'past_key_values'):
            episode = self.episode(); ticket = episode.reserve_attempt()
            packet = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
            if name == 'input_ids': packet._batch['input_ids'][0, 0] += 1
            else: packet._batch[name] = torch.zeros(1)
            with self.assertRaises(ValueError): packet.consume(episode, role='editor', component_identity_sha256=digest('synthetic editor'))

    def test_consumed_context_cannot_be_used_twice_or_concurrently(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        packet = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        def consume():
            try:
                packet.consume(episode, role='editor', component_identity_sha256=digest('synthetic editor'))
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(lambda _: consume(), range(2)))
        self.assertEqual(sum(result), 1)

    def test_journal_advance_invalidates_old_prepared_context(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        packet = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        episode.execute_reserved(ticket, payload([]))
        with self.assertRaises(ValueError): packet.consume(episode, role='editor', component_identity_sha256=digest('synthetic editor'))

    def test_request_ticket_and_component_mismatch_refused(self):
        episode = self.episode(); ticket = episode.reserve_attempt()
        with self.assertRaises(ValueError): self.budget.prepare(episode, 'different request', role='editor', ticket=ticket)
        wrong = copy.deepcopy(ticket); wrong['nonce'] = 'different'
        with self.assertRaises(ValueError): self.budget.prepare(episode, self.request, role='editor', ticket=wrong)
        packet = self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        with self.assertRaises(ValueError): packet.consume(episode, role='editor', component_identity_sha256='0'*64)

    def test_overflow_keeps_complete_request_and_observations(self):
        small = Qwen35Context(self.pin, self.pin_sha, **{**self.options, 'context_limit': 64})
        episode = self.episode(); ticket = episode.reserve_attempt(); before = episode.image('original')
        with self.assertRaises(ContextOverflow) as caught: small.prepare(episode, self.request, role='editor', ticket=ticket)
        self.assertFalse(caught.exception.receipt['fits'])
        self.assertFalse(caught.exception.receipt['messages_truncated'])
        self.assertEqual(caught.exception.receipt['request_sha256'], digest(self.request))
        self.assertEqual(len(caught.exception.receipt['observations']), 1)
        np.testing.assert_array_equal(before, episode.image('original'))

    def test_context_overflow_inside_generation_does_not_resample(self):
        small = Qwen35Context(self.pin, self.pin_sha, **{**self.options, 'context_limit': 64})
        episode = self.episode(); forwarded = []
        def generate(ticket):
            small.prepare(episode, self.request, role='editor', ticket=ticket)
            forwarded.append(True)
            return payload([])
        with self.assertRaises(ContextOverflow):
            episode.generate_and_execute(generate, policy_identity_sha256=digest('synthetic editor'))
        self.assertEqual(forwarded, [])
        self.assertEqual(episode.snapshot()['attempts_used'], 1)
        self.assertEqual(episode.snapshot()['status'], 'infrastructure_hold')

    def test_pin_and_runtime_mutations_refused(self):
        with self.assertRaises(ValueError): Qwen35Context(self.pin, '0'*64, **self.options)
        target = Path(self.temp.name)/'pin'; shutil.copytree(self.pin, target)
        path = target/'tokenizer_config.json'; path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaises(ValueError): Qwen35Context(target, self.pin_sha, **self.options)
        episode = self.episode(); ticket = episode.reserve_attempt(); saved = self.budget._prompts['editor']
        try:
            self.budget._prompts['editor'] = 'changed prompt'
            with self.assertRaises(ValueError): self.budget.prepare(episode, self.request, role='editor', ticket=ticket)
        finally:
            self.budget._prompts['editor'] = saved


if __name__ == '__main__':
    unittest.main()
