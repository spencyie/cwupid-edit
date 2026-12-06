"""Durable reservation + actual tiny PEFT forwards; fixed synthetic programs."""
import tempfile
from pathlib import Path
import unittest
import torch
from action_units_v2 import digest
from policy_tools_v4 import ToolsSession, payload
from policy_replace_v1 import DurableReplacementEpisode, EpisodePending
from policy_replace_v1 import test_episode as renderer_fixtures
from policy_context_v2.context import _call_controls
from .test_router import fixture, expected, ALLOWANCE
from . import AdapterRouter, BackendHeld


class EpisodeAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): renderer_fixtures.EpisodeTests.setUpClass.__func__(cls)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='role-episode-fixture-'); self.addCleanup(self.temp.cleanup)
        self.actor, self.reference = fixture()
        self.router = AdapterRouter(self.actor, self.reference,
            adapter_names={'editor': 'editor', 'assessor': 'assessor'},
            expected_checkpoint_sha256=expected(self.actor, self.reference), max_tensor_bytes=ALLOWANCE)
        self.addCleanup(self.router.close)
        # Whole-controller identities explicitly include a separate fixed
        # synthetic decoder/assessment recipe; a backbone ID alone is not it.
        self.editor_id = digest({'backend': self.router.component_identity('editor'), 'recipe': 'fixed synthetic actions'})
        self.assessor_id = digest({'backend': self.router.component_identity('assessor'), 'recipe': 'synthetic assessment envelope'})
        self.episode = DurableReplacementEpisode.create(Path(self.temp.name)/'episode.sqlite',
            ToolsSession.diagnostic(self.renderer, renderer_fixtures.image()), policy_identity_sha256=self.editor_id,
            request_sha256=digest('synthetic bridge request'), requirement_ids=['lighting'],
            assessor_identity_sha256=self.assessor_id, comparison_identity_sha256=digest('independent synthetic comparison'))
        self.addCleanup(self.episode.close)
        self.ids = torch.tensor([[1, 2, 3]])

    def test_reserved_root_assessment_reference_and_complete_repair(self):
        calls = []
        def generate(arguments):
            def once(ticket):
                self.assertEqual(self.episode.snapshot()['status'], 'generation_reserved')
                def operation(model):
                    calls.append(('editor', ticket['ordinal']))
                    model.model(input_ids=self.ids, **_call_controls(2)['editor'])
                    return arguments  # Fixed fixture, not learned action decoding.
                return self.router.run('editor', operation,
                    component_identity_sha256=self.router.component_identity('editor'))['output']
            return once
        initial = self.episode.generate_and_execute(generate(payload([
            {'op': 'exposure', 'params': {'Exposure2012': .2}}])), policy_identity_sha256=self.editor_id)
        self.assertEqual(initial['status'], 'valid')
        assessment = self.router.run('assessor', lambda model: model.generate(input_ids=self.ids,
            **_call_controls(2)['assessor']), component_identity_sha256=self.router.component_identity('assessor'))
        self.assertEqual(assessment['receipt']['active_adapter'], 'assessor')
        reference = self.router.run('reference', lambda model: model.model(input_ids=self.ids,
            **_call_controls(2)['editor']), component_identity_sha256=self.router.component_identity('reference'))
        self.assertTrue(reference['receipt']['independent_reference'])
        trigger = {'episode_id': self.episode.snapshot()['episode_id'], 'attempt_id': initial['attempt_id'],
            'output_sha256': initial['output_sha256'], 'assessor_identity_sha256': self.assessor_id,
            'text': 'Synthetic fixture only: a second program is requested.', 'flags': ['partial']}
        trigger['evidence_sha256'] = digest(trigger)
        repair = self.episode.generate_and_execute(generate(payload([])), policy_identity_sha256=self.editor_id,
            repair_trigger=trigger)
        self.assertEqual(repair['status'], 'valid')
        direct, _ = ToolsSession.diagnostic(self.renderer, renderer_fixtures.image()).step(payload([]))
        torch.testing.assert_close(torch.from_numpy(self.episode.image('current')),
            torch.from_numpy(direct), rtol=0, atol=0)
        self.episode.retain_incumbent('No independent comparison exists in this synthetic fixture.')
        self.assertEqual(calls, [('editor', 1), ('editor', 2)])
        self.assertEqual(len(self.episode.snapshot()['attempts']), 2)

    def test_backend_failure_holds_reserved_slot_without_resampling(self):
        calls = []
        def generate(ticket):
            calls.append(ticket['ordinal'])
            def fail(model):
                model.model(input_ids=self.ids, **_call_controls(2)['editor'])
                raise RuntimeError('synthetic backend operation failed')
            return self.router.run('editor', fail,
                component_identity_sha256=self.router.component_identity('editor'))['output']
        with self.assertRaisesRegex(RuntimeError, 'synthetic backend operation failed'):
            self.episode.generate_and_execute(generate, policy_identity_sha256=self.editor_id)
        self.assertEqual(self.episode.snapshot()['status'], 'infrastructure_hold')
        self.assertEqual(self.episode.snapshot()['attempts_used'], 1)
        self.assertEqual(self.episode.snapshot()['attempts'], [])
        with self.assertRaises(EpisodePending):
            self.episode.generate_and_execute(generate, policy_identity_sha256=self.editor_id)
        self.assertEqual(calls, [1])
        with self.assertRaises(BackendHeld):
            self.router.run('assessor', lambda model: None,
                component_identity_sha256=self.router.component_identity('assessor'))


if __name__ == '__main__': unittest.main()
