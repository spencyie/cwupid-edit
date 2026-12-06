"""Conditional cursor integrated into the guarded actual neural controller."""
import copy
import unittest
import torch
from action_units_v2 import digest
from policy_decoder_v1 import frozen_reference, DecoderHeld
from policy_decoder_v1 import test_session as guarded_tests
from policy_decoder_v1 import test_raster as raster_tests
from policy_decoder_v1.test_core import memory
from . import BranchPlan, Branch
from .test_plan import ROOT, FIELDS, A, B, decoder, plan


def bank(role='editor'): return memory(role=role, source=raster_tests.RasterTests.source_sha)


def complete(attempt, *, observations=None, replay=False, generator=None):
    branch_plan = plan(); queries = tuple(b.query for b in branch_plan.branches)
    attempt.begin('S', queries, branch_plan=branch_plan)
    def bound(stage, prefix):
        selected = next((p.value for p in prefix if p.query == ROOT), False)
        return guarded_tests.completion_bound(guarded_tests.LIMITS, operation_calls=int(selected), masks=0, fixed_points=0)
    options = {} if replay else ({'teacher_forced': True, 'observations': observations} if observations is not None else {'generator': generator})
    attempt.commit(**options, completion=bound)
    for stage in ('T1', 'T2', 'T3', 'T4', 'G'):
        attempt.begin(stage, ()); attempt.commit(completion=bound)
    attempt.begin('V', (), raster=raster_tests.RasterTests.observe(raster_tests.RasterTests(), []), structural_program_sha256=digest([]))
    attempt.commit(); return attempt.finish()


class ConditionalSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): raster_tests.RasterTests.setUpClass()

    def test_same_pass_targets_are_conditional_and_reference_plan_is_bound(self):
        actor = decoder(); reference = frozen_reference(actor)
        observations = {ROOT.event_path('S'): True, FIELDS.event_path('S'): ('a',), A.event_path('S'): 2}
        result = complete(guarded_tests.session(actor, bank()), observations=observations)
        replay = complete(guarded_tests.session(reference, bank('reference'), result), replay=True)
        self.assertEqual(result['neural_passes'], 1)
        self.assertEqual(result['trace'], replay['trace']); self.assertEqual(result['plan_receipt'], replay['plan_receipt'])
        self.assertEqual(result['scores']['scored_events'], 3)
        self.assertEqual(result['stages'][0]['inactive_paths'], [B.event_path('S')])
        self.assertEqual(result['stages'][0]['query_count'], 4)
        torch.testing.assert_close(result['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], rtol=1e-13, atol=1e-13)
        result['scores']['sft_loss'].backward()
        self.assertIsNone(actor.output_heads[3].weight.grad)  # Unselected count B is never scored/conditioned.
        self.assertGreater(float(actor.output_heads[1].weight.grad.abs().sum()), 0.)
        ConditionalSessionTests.integration_report = {'scope': 'guarded conditional-count fixture; not complete v9 grammar',
            'neural_passes': 1, 'potential_S_queries': 4, 'actual_scored_events': 3,
            'inactive_descendant_head_gradient': None, 'plan_receipt_sha256': result['plan_receipt']['plans_sha256'],
            'trace_sha256': result['trace']['trace_sha256'], 'ratio': float((result['scores']['whole_log_prob'].detach()-replay['scores']['whole_log_prob']).exp()),
            'optimizer_steps': 0}

    def test_absent_root_suppresses_all_descendants_inside_guarded_session(self):
        result = complete(guarded_tests.session(decoder(), bank()), observations={ROOT.event_path('S'): False})
        self.assertEqual(result['scores']['scored_events'], 1); self.assertEqual(result['neural_passes'], 1)
        self.assertEqual(len(result['stages'][0]['inactive_paths']), 3)
        self.assertEqual(len(result['plan_receipt']['plans']), 7)

    def test_reference_cannot_omit_plan_or_change_potential_domain(self):
        actor = decoder(); result = complete(guarded_tests.session(actor, bank()), observations={ROOT.event_path('S'): False})
        reference = frozen_reference(actor)
        with self.assertRaises(ValueError): guarded_tests.session(reference, bank('reference'), result, replay_plans=None)
        attempt = guarded_tests.session(reference, bank('reference'), result)
        changed = BranchPlan('S', tuple(Branch(b.query) for b in plan().branches))
        with self.assertRaises(ValueError): attempt.begin('S', tuple(b.query for b in changed.branches), branch_plan=changed)
        self.assertEqual(attempt.neural_passes, 0); self.assertEqual(attempt.status, 'held')

    def test_inactive_or_missing_teacher_observation_holds_whole_attempt(self):
        for observations in ({ROOT.event_path('S'): False, FIELDS.event_path('S'): ('a',)},
                {ROOT.event_path('S'): True}):
            attempt = guarded_tests.session(decoder(), bank())
            with self.assertRaises(ValueError): complete(attempt, observations=observations)
            self.assertEqual(attempt.status, 'held')
            with self.assertRaises(ValueError): attempt.finish()
            with self.assertRaises(DecoderHeld): attempt.begin('S', (ROOT,))

    def test_plan_receipt_must_match_actual_actor_tape_even_if_rehashed(self):
        actor = decoder(); result = complete(guarded_tests.session(actor, bank()), observations={ROOT.event_path('S'): False})
        bad = {'trace': copy.deepcopy(result['trace']), 'plan_receipt': copy.deepcopy(result['plan_receipt'])}
        bad['plan_receipt']['trace_sha256'] = digest('different literal tape')
        bad['plan_receipt']['plans_sha256'] = digest({k: v for k, v in bad['plan_receipt'].items() if k != 'plans_sha256'})
        with self.assertRaises(ValueError): guarded_tests.session(frozen_reference(actor), bank('reference'), bad)
