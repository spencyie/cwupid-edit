"""Actual process exits, SQLite I/O faults and lossless synthetic RGB recovery."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_tools_v4 import ToolsSession, payload
from . import DurableReplacementEpisode, EpisodeClosed, EpisodePending
from .journal import Journal
from . import test_episode as fixtures
from .test_episode import image


def binding():
    return {'policy_identity_sha256': digest('synthetic generating-policy fixture'),
        'request_sha256': digest('synthetic durable request'), 'requirement_ids': ['quality', 'protection'],
        'assessor_identity_sha256': digest('test assessor'),
        'comparison_identity_sha256': digest('test independent comparison')}


def child_session():
    """Tiny numeric fixture for a genuinely separate process; no stored photos."""
    fixtures.EpisodeTests.setUpClass()
    return ToolsSession.diagnostic(fixtures.EpisodeTests.renderer, image(), source_id='synthetic-durable')


class DurableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.EpisodeTests.setUpClass.__func__(cls)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic-durable-replace-')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'episode.sqlite'

    def session(self, renderer=None):
        return ToolsSession.diagnostic(renderer or self.renderer, image(), source_id='synthetic-durable')

    def create(self, **kwargs):
        episode = DurableReplacementEpisode.create(self.path, self.session(), **{**binding(), **kwargs})
        self.addCleanup(episode.close)
        return episode

    def resume(self, checkpoint, **kwargs):
        episode = DurableReplacementEpisode.resume(self.path, self.session(), checkpoint=checkpoint,
            **{**binding(), **kwargs})
        self.addCleanup(episode.close)
        return episode

    def program(self):
        return payload([{'op': 'mask', 'params': {'name': 'm', 'spec': {'kind': 'linear', 'zero': [0, 0], 'full': [1, 0]}}},
            {'op': 'exposure', 'params': {'Exposure2012': .2, 'target': 'm'}}])

    def trigger(self, episode, initial):
        return {'episode_id': episode.snapshot()['episode_id'], 'attempt_id': initial['attempt_id'],
            'output_sha256': initial['output_sha256'], 'assessor_identity_sha256': binding()['assessor_identity_sha256'],
            'flags': ['partial'], 'evidence_sha256': digest('synthetic test failure assertion; not an owner label')}

    def comparison(self, episode, repair):
        return {'episode_id': episode.snapshot()['episode_id'], 'candidate_attempt_id': repair['attempt_id'],
            'candidate_output_sha256': repair['output_sha256'], 'incumbent_output_sha256': pixel_sha256(episode.image()),
            'comparison_identity_sha256': binding()['comparison_identity_sha256'],
            'evidence_sha256': digest('synthetic test comparison assertion; not a real judgment'),
            'requirements': {'quality': True, 'protection': True}, 'improvement': 'better'}

    def execute_initial(self, episode):
        ticket = episode.reserve_attempt()
        return ticket, episode.execute_reserved(ticket, self.program())

    def child(self, checkpoint, mode):
        checkpoint_path = Path(self.temp.name)/'caller_checkpoint.json'
        checkpoint_path.write_text(json.dumps(checkpoint))
        script = '''
import json, os, sys
from unittest.mock import patch
from policy_replace_v1 import DurableReplacementEpisode
from policy_replace_v1.journal import Journal
from policy_replace_v1.test_durable import binding, child_session
from policy_tools_v4 import ToolsSession, payload
path, checkpoint_path, mode = sys.argv[1:]
checkpoint = json.load(open(checkpoint_path))
episode = DurableReplacementEpisode.resume(path, child_session(), checkpoint=checkpoint, **binding())
ticket = episode.reserve_attempt()
if mode == 'after_reservation': os._exit(73)
if mode == 'during_render':
    with patch.object(ToolsSession, 'step', side_effect=lambda *a, **kw: os._exit(74)):
        episode.execute_reserved(ticket, payload([]))
if mode == 'after_render':
    original = Journal.append
    def crash(store, kind, *a, **kw):
        if kind == 'attempt_completed': os._exit(75)
        return original(store, kind, *a, **kw)
    with patch.object(Journal, 'append', crash):
        episode.execute_reserved(ticket, payload([]))
raise AssertionError('crash injection did not execute')
'''
        return subprocess.run([sys.executable, '-c', script, str(self.path), str(checkpoint_path), mode],
            capture_output=True, text=True, timeout=30)

    def test_reservation_commits_before_generation_and_render(self):
        episode = self.create()
        ticket = episode.reserve_attempt()
        self.assertEqual(episode.snapshot()['attempts_used'], 1)
        self.assertEqual(episode.snapshot()['status'], 'generation_reserved')
        self.assertEqual(episode._episode.snapshot()['attempts_used'], 0)
        original = ToolsSession.step
        def inspect(session, *args, **kwargs):
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(db.execute('SELECT kind FROM events ORDER BY seq DESC LIMIT 1').fetchone()[0], 'reserved')
            return original(session, *args, **kwargs)
        with patch.object(ToolsSession, 'step', inspect):
            result = episode.execute_reserved(ticket, self.program())
        self.assertEqual(result['delivery'], 'executed_once')

    def test_duplicate_delivery_returns_receipt_without_render(self):
        episode = self.create(); ticket, initial = self.execute_initial(episode)
        with patch.object(ToolsSession, 'step', side_effect=AssertionError('duplicate render')):
            duplicate = episode.execute_reserved(ticket, self.program())
        self.assertEqual(duplicate['delivery'], 'saved_receipt')
        self.assertEqual(duplicate['receipt'], initial['receipt'])
        self.assertEqual(episode.snapshot()['attempts_used'], 1)
        with self.assertRaises(ValueError): episode.execute_reserved(ticket, payload([]))

    def test_concurrent_reservations_issue_only_one_ticket(self):
        episode = self.create()
        def reserve():
            try:
                return episode.reserve_attempt()
            except EpisodePending:
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            tickets = list(pool.map(lambda _: reserve(), range(2)))
        self.assertEqual(sum(ticket is not None for ticket in tickets), 1)
        self.assertEqual(episode.snapshot()['attempts_used'], 1)

    def test_concurrent_duplicate_deliveries_render_only_once(self):
        episode = self.create(); ticket = episode.reserve_attempt(); calls = []
        original = ToolsSession.step
        def counted(session, *args, **kwargs):
            calls.append(1)
            return original(session, *args, **kwargs)
        with patch.object(ToolsSession, 'step', counted):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: episode.execute_reserved(ticket, self.program()), range(2)))
        self.assertEqual(len(calls), 1)
        self.assertEqual({result['delivery'] for result in results}, {'executed_once', 'saved_receipt'})

    def test_generation_callback_runs_once_after_reservation(self):
        episode = self.create(); calls = []
        def generate(ticket):
            calls.append(ticket['reservation_id'])
            self.assertEqual(episode.snapshot()['status'], 'generation_reserved')
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(db.execute('SELECT kind FROM events ORDER BY seq DESC LIMIT 1').fetchone()[0], 'reserved')
            return self.program()
        result = episode.generate_and_execute(generate, policy_identity_sha256=binding()['policy_identity_sha256'])
        self.assertEqual(result['status'], 'valid'); self.assertEqual(len(calls), 1)
        with self.assertRaises(ValueError):
            episode.generate_and_execute(generate, policy_identity_sha256=binding()['policy_identity_sha256'])
        self.assertEqual(len(calls), 1)

    def test_generator_exception_holds_charged_attempt_without_retry(self):
        episode = self.create(); checkpoint = episode.checkpoint(); calls = []
        def fail(ticket):
            calls.append(ticket['reservation_id'])
            raise OSError('synthetic generator outage')
        with self.assertRaises(OSError):
            episode.generate_and_execute(fail, policy_identity_sha256=binding()['policy_identity_sha256'])
        self.assertEqual(len(calls), 1); self.assertEqual(episode.snapshot()['attempts_used'], 1)
        episode.close(); recovered = self.resume(checkpoint)
        with self.assertRaises(EpisodePending):
            recovered.generate_and_execute(fail, policy_identity_sha256=binding()['policy_identity_sha256'])
        self.assertEqual(len(calls), 1)

    def test_changed_policy_identity_cannot_generate_or_resume(self):
        episode = self.create(); checkpoint = episode.checkpoint()
        with self.assertRaises(ValueError):
            episode.generate_and_execute(lambda _: self.fail('called mismatched policy'), policy_identity_sha256='0'*64)
        self.assertEqual(episode.snapshot()['attempts_used'], 0)
        episode.close()
        with self.assertRaises(EpisodePending): self.resume(checkpoint, policy_identity_sha256='0'*64)

    def test_generator_invalid_program_does_not_resample(self):
        episode = self.create(); calls = []
        def invalid(ticket):
            calls.append(ticket['reservation_id'])
            return {'calls': 'wrong'}
        result = episode.generate_and_execute(invalid, policy_identity_sha256=binding()['policy_identity_sha256'])
        self.assertEqual(result['status'], 'invalid'); self.assertEqual(len(calls), 1)
        self.assertEqual(episode.snapshot()['attempts_used'], 1)

    def test_resume_completed_initial_without_replay_then_repair(self):
        episode = self.create(); ticket, initial = self.execute_initial(episode)
        source = episode.image('original'); incumbent = episode.image(); checkpoint = episode.checkpoint(); episode.close()
        with patch.object(ToolsSession, 'step', side_effect=AssertionError('resume replayed edit')):
            recovered = self.resume(checkpoint)
            np.testing.assert_array_equal(recovered.image(), incumbent)
            np.testing.assert_array_equal(recovered.image('original'), source)
            self.assertEqual(recovered.execute_reserved(ticket, self.program())['delivery'], 'saved_receipt')
        with self.assertRaises(EpisodePending): recovered.execution(initial['attempt_id'])
        repair_ticket = recovered.reserve_attempt(repair_trigger=self.trigger(recovered, initial))
        repair = recovered.execute_reserved(repair_ticket, payload([]))
        self.assertEqual(repair['calls'], [])
        self.assertEqual(recovered.snapshot()['selected'], initial['attempt_id'])
        np.testing.assert_array_equal(recovered.image(), incumbent)
        with self.assertRaises(EpisodeClosed): recovered.reserve_attempt()

    def test_completed_selection_survives_restart_exactly(self):
        episode = self.create(); _, initial = self.execute_initial(episode)
        ticket = episode.reserve_attempt(repair_trigger=self.trigger(episode, initial))
        repair = episode.execute_reserved(ticket, payload([]))
        state = episode.select_repair(self.comparison(episode, repair)); selected = episode.image()
        checkpoint = episode.checkpoint(); episode.close()
        recovered = self.resume(checkpoint)
        self.assertEqual(recovered.snapshot()['selected'], state['selected'])
        self.assertEqual(recovered.snapshot()['decision'], state['decision'])
        np.testing.assert_array_equal(recovered.image(), selected)
        with self.assertRaises(EpisodeClosed): recovered.reserve_attempt()

    def test_invalid_programs_still_exhaust_budget_after_restart(self):
        episode = self.create(); ticket = episode.reserve_attempt()
        invalid = episode.execute_reserved(ticket, {'calls': 'wrong'})
        self.assertEqual(invalid['status'], 'invalid')
        checkpoint = episode.checkpoint(); episode.close(); recovered = self.resume(checkpoint)
        ticket = recovered.reserve_attempt()
        self.assertEqual(recovered.execute_reserved(ticket, {'calls': 'wrong'})['status'], 'invalid')
        self.assertEqual(recovered.snapshot()['attempts_used'], 2)
        np.testing.assert_array_equal(recovered.image(), image())
        with self.assertRaises(EpisodeClosed): recovered.reserve_attempt()

    def test_process_death_after_reservation_holds_charged_slot(self):
        episode = self.create(); checkpoint = episode.checkpoint(); episode.close()
        result = self.child(checkpoint, 'after_reservation')
        self.assertEqual(result.returncode, 73, result.stderr)
        recovered = self.resume(checkpoint)
        self.assertEqual(recovered.snapshot()['attempts_used'], 1)
        self.assertEqual(recovered.snapshot()['status'], 'infrastructure_hold')
        with self.assertRaises(EpisodePending): recovered.reserve_attempt()
        ticket = recovered.snapshot()['pending_reservation']
        with self.assertRaises(EpisodePending): recovered.execute_reserved(ticket, payload([]))
        np.testing.assert_array_equal(recovered.image(), image())

    def test_process_death_during_render_holds_charged_slot(self):
        episode = self.create(); checkpoint = episode.checkpoint(); episode.close()
        result = self.child(checkpoint, 'during_render')
        self.assertEqual(result.returncode, 74, result.stderr)
        recovered = self.resume(checkpoint)
        self.assertEqual(recovered.snapshot()['attempts_used'], 1)
        self.assertEqual(recovered.snapshot()['status'], 'infrastructure_hold')
        self.assertEqual(recovered.snapshot()['attempts'], [])

    def test_process_death_after_render_does_not_publish_uncommitted_output(self):
        episode = self.create(); checkpoint = episode.checkpoint(); episode.close()
        result = self.child(checkpoint, 'after_render')
        self.assertEqual(result.returncode, 75, result.stderr)
        recovered = self.resume(checkpoint)
        self.assertEqual(recovered.snapshot()['attempts_used'], 1)
        self.assertEqual(recovered.snapshot()['selected'], 'original')
        self.assertEqual(recovered.snapshot()['status'], 'infrastructure_hold')
        np.testing.assert_array_equal(recovered.image(), image())

    def test_completion_write_failure_preserves_durable_incumbent(self):
        episode = self.create(); _, initial = self.execute_initial(episode); incumbent = episode.image()
        ticket = episode.reserve_attempt(repair_trigger=self.trigger(episode, initial))
        original = Journal.append
        def fail(store, kind, *args, **kwargs):
            if kind == 'attempt_completed': raise OSError('synthetic disk full')
            return original(store, kind, *args, **kwargs)
        with patch.object(Journal, 'append', fail):
            with self.assertRaises(EpisodePending): episode.execute_reserved(ticket, payload([]))
        self.assertEqual(episode.snapshot()['attempts_used'], 2)
        np.testing.assert_array_equal(episode.image(), incumbent)
        checkpoint = ticket['checkpoint']; episode.close(); recovered = self.resume(checkpoint)
        self.assertEqual(recovered.snapshot()['status'], 'infrastructure_hold')
        self.assertEqual(recovered.snapshot()['attempts_used'], 2)
        np.testing.assert_array_equal(recovered.image(), incumbent)

    def test_lost_completion_ack_can_read_committed_result_without_retry(self):
        episode = self.create(); ticket = episode.reserve_attempt(); original = Journal.append
        def ack_lost(store, kind, *args, **kwargs):
            result = original(store, kind, *args, **kwargs)
            if kind == 'attempt_completed': raise OSError('synthetic lost acknowledgement after commit')
            return result
        with patch.object(Journal, 'append', ack_lost):
            with self.assertRaises(EpisodePending): episode.execute_reserved(ticket, self.program())
        episode.close(); recovered = self.resume(ticket['checkpoint'])
        self.assertEqual(recovered.snapshot()['status'], 'initial_complete')
        with patch.object(ToolsSession, 'step', side_effect=AssertionError('duplicate render')):
            result = recovered.execute_reserved(ticket, self.program())
        self.assertEqual(result['delivery'], 'saved_receipt')
        self.assertEqual(recovered.snapshot()['attempts_used'], 1)

    def test_selection_write_failure_does_not_publish_private_promotion(self):
        episode = self.create(); _, initial = self.execute_initial(episode); incumbent = episode.image()
        ticket = episode.reserve_attempt(repair_trigger=self.trigger(episode, initial))
        repair = episode.execute_reserved(ticket, payload([])); checkpoint = episode.checkpoint()
        evidence = self.comparison(episode, repair); original = Journal.append
        def fail(store, kind, *args, **kwargs):
            if kind == 'decision': raise OSError('synthetic selection storage fault')
            return original(store, kind, *args, **kwargs)
        with patch.object(Journal, 'append', fail):
            with self.assertRaises(EpisodePending): episode.select_repair(evidence)
        np.testing.assert_array_equal(episode.image(), incumbent)
        episode.close(); recovered = self.resume(checkpoint)
        self.assertEqual(recovered.snapshot()['selected'], initial['attempt_id'])
        self.assertEqual(recovered.select_repair(evidence)['selected'], repair['attempt_id'])

    def test_reservation_write_failure_returns_no_ticket_and_permits_no_generation(self):
        episode = self.create()
        with patch.object(Journal, 'append', side_effect=OSError('synthetic reservation storage fault')):
            with self.assertRaises(EpisodePending): episode.reserve_attempt()
        self.assertEqual(episode.snapshot()['attempts_used'], 0)
        self.assertEqual(episode.snapshot()['status'], 'infrastructure_hold')
        with self.assertRaises(EpisodePending): episode.reserve_attempt()

    def test_no_overwrite_and_only_one_writer_across_processes(self):
        episode = self.create()
        script = '''
from policy_replace_v1.journal import Journal
import sys
try: Journal(sys.argv[1],create=False)
except BlockingIOError: raise SystemExit(79)
raise AssertionError('duplicate writer acquired lock')
'''
        result = subprocess.run([sys.executable, '-c', script, str(self.path)], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 79, result.stderr)
        checkpoint = episode.checkpoint(); episode.close()
        with self.assertRaises(FileExistsError): self.create()
        self.assertEqual(self.resume(checkpoint).snapshot()['attempts_used'], 0)

    def test_checkpoint_detects_valid_prefix_rollback(self):
        episode = self.create(); old = Path(self.temp.name)/'older.sqlite'
        shutil.copyfile(self.path, old)
        self.execute_initial(episode); checkpoint = episode.checkpoint(); episode.close()
        shutil.copyfile(old, self.path)
        with self.assertRaises(EpisodePending): self.resume(checkpoint)

    def test_unknown_checkpoint_and_changed_request_refused(self):
        episode = self.create(); checkpoint = episode.checkpoint(); episode.close()
        wrong = {**checkpoint, 'head_sha256': '0'*64}
        with self.assertRaises(EpisodePending): self.resume(wrong)
        with self.assertRaises(EpisodePending): self.resume(checkpoint, request_sha256=digest('different request'))
        with self.assertRaises(EpisodePending): DurableReplacementEpisode.resume(self.path, self.session(), checkpoint=None, **binding())

    def test_append_only_guards_and_image_corruption_refusal(self):
        episode = self.create(); checkpoint = episode.checkpoint(); episode.close()
        with closing(sqlite3.connect(self.path)) as db, db:
            with self.assertRaises(sqlite3.IntegrityError): db.execute('DELETE FROM events')
            db.execute('DROP TRIGGER no_image_update')  # Explicit simulated storage corruption in a temp fixture.
            key, raw = db.execute('SELECT key,data FROM images LIMIT 1').fetchone()
            damaged = bytes([raw[0]^1])+raw[1:]
            db.execute('UPDATE images SET data=? WHERE key=?', (damaged, key))
        with self.assertRaises(EpisodePending): self.resume(checkpoint)

    def test_event_corruption_refused_without_render(self):
        episode = self.create(); checkpoint = episode.checkpoint(); episode.close()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('DROP TRIGGER no_event_update')
            raw = json.loads(db.execute('SELECT data FROM events WHERE seq=1').fetchone()[0])
            raw['snapshot']['binding']['request_sha256'] = '0'*64
            from action_units_v2 import canonical
            db.execute('UPDATE events SET data=? WHERE seq=1', (canonical(raw),))
        with patch.object(ToolsSession, 'step', side_effect=AssertionError('corruption triggered replay')):
            with self.assertRaises(EpisodePending): self.resume(checkpoint)

    def test_borrowed_invalid_transaction_creates_persistent_hold(self):
        episode = self.create(); _, initial = self.execute_initial(episode)
        execution = episode.execution(initial['attempt_id'])
        with self.assertRaises(ValueError): execution.step({'calls': 'wrong'})
        with self.assertRaises(EpisodePending): episode.retain_incumbent('borrowed invalid attempt')
        checkpoint = episode.checkpoint(); episode.close(); recovered = self.resume(checkpoint)
        self.assertEqual(recovered.snapshot()['status'], 'infrastructure_hold')

    def test_v9_native_local_controls_and_masks_replace_after_restart(self):
        from policy_colour_v9 import ColourNativeRenderer
        renderer = ColourNativeRenderer(self.renderer.F, look_catalog={})
        episode = DurableReplacementEpisode.create(self.path, self.session(renderer), **binding())
        self.addCleanup(episode.close)
        calls = self.program()['calls'] + [{'op': 'local_hue', 'params': {'target': 'm', 'LocalHue': .2, 'CorrectionAmount': 1}}]
        ticket = episode.reserve_attempt(export=True); initial = episode.execute_reserved(ticket, payload(calls))
        checkpoint = episode.checkpoint(); incumbent = episode.image(); episode.close()
        recovered = DurableReplacementEpisode.resume(self.path, self.session(renderer), checkpoint=checkpoint, **binding())
        self.addCleanup(recovered.close)
        ticket = recovered.reserve_attempt(repair_trigger=self.trigger(recovered, initial), export=True)
        repair = recovered.execute_reserved(ticket, payload([]))
        self.assertEqual(repair['calls'], []); self.assertEqual(repair['output_shape'], [40, 60, 3])
        self.assertEqual(repair['receipt']['runtime']['masks'], {})
        np.testing.assert_array_equal(recovered.image(), incumbent)

    def test_resume_requires_same_real_synthetic_shared_admission(self):
        # Exercise actual original-action loader/release checks using only the
        # existing explicitly synthetic source and synthetic gate declarations.
        import os
        import training_executor as shared
        import training_renderer_io
        from policy_training_v3 import adapter
        from policy_training_v3.test_adapter import fixture_source
        from training_executor_integration_v4.check import release_for
        from policy_colour_v9 import ColourNativeRenderer
        from policy_tools_v4 import export_contract
        exclusions_path = Path(os.environ.get('POLICY_TEST_EXCLUSIONS',
            '/path/to/2026-10-22/can/work/native_v6_integration_inputs/training_exclusion_identity.json'))
        if not exclusions_path.exists(): self.skipTest('sealed study exclusion supplement absent')
        exclusions = adapter.checked(exclusions_path, adapter.STUDY_EXCLUSION_SHA256)
        root = Path(self.temp.name)
        selection, pair, stage, seal = fixture_source(root/'source', cohort='train',
            original_actions=[{'op': 'exposure', 'params': {'Exposure2012': 1}}])
        registry = {'schema': 'training-source-registry/1', 'source_selection_sha256': adapter.sources.sha_file(selection),
            'source_receipts_sha256': seal['index_sha256'], 'evaluation_family_ids': [], 'renderer_fit_ids': [],
            'development_ids': exclusions['excluded_ids'], 'excluded_before_image_sha256': exclusions['before_image_sha256'],
            'study_exclusion_supplement': {'path': str(exclusions_path), 'sha256': adapter.STUDY_EXCLUSION_SHA256}}
        sources = adapter.SourceSet(selection, adapter.sources.sha_file(selection), scope_seal=seal, training_registry=registry)
        renderer = ColourNativeRenderer(self.renderer.F, look_catalog={}, source_admission_registry_sha256=digest(registry))
        contract = export_contract(renderer)
        built = shared.build_original_policy_candidate(sources, pair, renderer, root/'candidate', contract=contract)
        release = release_for(root, built, registry)
        def admitted():
            return shared.load_policy_session(sources, pair, renderer, root/'candidate',
                contract=contract, release=release, training_registry=registry)
        execution = admitted()
        episode = DurableReplacementEpisode.create(self.path, execution, **binding())
        self.addCleanup(episode.close)
        ticket = episode.reserve_attempt(); initial = episode.execute_reserved(ticket, payload([]))
        self.assertEqual(episode.execution(initial['attempt_id']).training_example()['tool_call'],
                         execution.training_example()['tool_call'])
        checkpoint = episode.checkpoint(); selected = episode.image(); episode.close()
        original = training_renderer_io.decode_srgb((stage/'before.jpg').read_bytes())
        diagnostic = ToolsSession.diagnostic(renderer, original, source_id=pair)
        with self.assertRaises(EpisodePending):
            DurableReplacementEpisode.resume(self.path, diagnostic, checkpoint=checkpoint, **binding())
        recovered = DurableReplacementEpisode.resume(self.path, admitted(), checkpoint=checkpoint, **binding())
        self.addCleanup(recovered.close)
        self.assertEqual(recovered.snapshot()['binding']['shared_executor_binding'], execution._binding)
        np.testing.assert_array_equal(recovered.image(), selected)


if __name__ == '__main__':
    unittest.main()
