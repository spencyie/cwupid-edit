import copy
import itertools
import math
import unittest
import torch
from action_units_v2 import digest
from . import BatchHold, verify_on_policy, rl_batch_loss


def tensor(x, grad=False): return torch.tensor(x, dtype=torch.float64, requires_grad=grad)


def packet(repairs=0):
    result = dict(root_log_prob=tensor([[-.5, -.8, -1.2, -1.]], True),
        root_reference_log_prob=tensor([[-.7, -.8, -1.3, -1.1]]), root_utility=tensor([[0., 1.2, 2.1, 2.8]]),
        beta=.2, expected_groups=1, expected_repairs=repairs,
        group_condition_sha256=[[digest('same source/request/context')]*4],
        attempt_ids=[[digest('attempt'+str(i)) for i in range(4)]],
        repair_log_prob=tensor([-1.4]*repairs, True), repair_reference_log_prob=tensor([-.7]*repairs),
        repair_utility=tensor([1.1]*repairs), incumbent_utility=tensor([1.2]*repairs),
        repair_parents=[(0, 1)]*repairs)
    return result


class LossTests(unittest.TestCase):
    def test_raw_loo_detachment_and_exact_score_gradient(self):
        p = packet(); result = rl_batch_loss(**p)
        q = p['root_utility']-.2*(p['root_log_prob']-p['root_reference_log_prob'])
        expected = q-(q.sum(1, keepdim=True)-q)/3
        torch.testing.assert_close(result['root_advantage'], expected.detach())
        self.assertFalse(result['root_advantage'].requires_grad)
        result['loss'].backward()
        torch.testing.assert_close(p['root_log_prob'].grad, -expected.detach()/4)
        self.assertEqual(result['normalizing_attempt_count'], 4)
        self.assertAlmostEqual(float(result['root_advantage'].sum()), 0., places=14)

    def test_repair_credit_sign_and_common_attempt_normalizer(self):
        p = packet(1); p['repair_log_prob'] = tensor([-5.], True); p['repair_reference_log_prob'] = tensor([-1.])
        result = rl_batch_loss(**p)
        self.assertLess(float(result['raw_repair_improvement'][0]), 0.)
        self.assertGreater(float(result['repair_credit'][0]), 0.)
        self.assertEqual(result['normalizing_attempt_count'], 5)
        result['loss'].backward()
        torch.testing.assert_close(p['repair_log_prob'].grad, -result['repair_credit']/5)
        torch.testing.assert_close(p['root_log_prob'].grad, -result['root_advantage']/5)

    def test_expected_four_sibling_estimator_matches_exact_kl_gradient(self):
        logits = tensor([-.2, .5, -.6, .1], True)
        reference = tensor([.1, .2, .3, .4]); utilities = tensor([0., 1.3, 2.1, 2.8]); beta=.17
        probabilities = logits.softmax(0); logs = logits.log_softmax(0)
        expected_score_loss = logits.sum()*0
        for group in itertools.product(range(4), repeat=4):
            p = packet(); indices = torch.tensor(group)
            p['root_log_prob'] = logs[indices].reshape(1, 4)
            p['root_reference_log_prob'] = reference[indices].log().reshape(1, 4)
            p['root_utility'] = utilities[indices].reshape(1, 4); p['beta'] = beta
            mass = probabilities[indices].prod().detach()
            expected_score_loss = expected_score_loss+mass*rl_batch_loss(**p)['loss']
        score_gradient = torch.autograd.grad(expected_score_loss, logits, retain_graph=True)[0]
        exact = -(probabilities*(utilities-beta*(logs-reference.log()))).sum()
        exact_gradient = torch.autograd.grad(exact, logits)[0]
        torch.testing.assert_close(score_gradient, exact_gradient, rtol=1e-12, atol=1e-12)

    def test_generation_replay_mismatch_holds_whole_packet(self):
        generation = tensor([-.5, -1.]); replay = tensor([-.5, -1.], True)
        self.assertEqual(verify_on_policy(generation, replay, tolerance=1e-12), 0.)
        with self.assertRaises(BatchHold): verify_on_policy(generation, replay+.01, tolerance=1e-6)
        with self.assertRaises(BatchHold): verify_on_policy(generation[:1], replay, tolerance=1e-6)

    def test_missing_or_nan_candidate_is_not_dropped(self):
        p = packet(); p['root_utility'][0, 2] = float('nan')
        with self.assertRaises(BatchHold): rl_batch_loss(**p)
        p = packet(); p['root_log_prob'] = p['root_log_prob'][:, :3]
        with self.assertRaises(BatchHold): rl_batch_loss(**p)

    def test_reference_and_feedback_never_receive_gradients(self):
        for key in ('root_reference_log_prob', 'root_utility', 'repair_reference_log_prob', 'repair_utility', 'incumbent_utility'):
            p = packet(1); p[key] = p[key].clone().requires_grad_(True)
            with self.assertRaises(BatchHold): rl_batch_loss(**p)

    def test_different_source_or_request_cannot_supply_loo_sibling(self):
        p = packet(); p['group_condition_sha256'][0][2] = digest('other request')
        with self.assertRaises(BatchHold): rl_batch_loss(**p)

    def test_duplicate_delivery_and_missing_declared_repairs_refused(self):
        p = packet(); p['attempt_ids'][0][2] = p['attempt_ids'][0][1]
        with self.assertRaises(BatchHold): rl_batch_loss(**p)
        p = packet(1); p['expected_repairs'] = 2
        with self.assertRaises(BatchHold): rl_batch_loss(**p)

    def test_repair_parent_or_incumbent_change_refused(self):
        p = packet(1); p['repair_parents'] = [(0, 3)]
        with self.assertRaises(BatchHold): rl_batch_loss(**p)
        p = packet(2)
        with self.assertRaises(BatchHold): rl_batch_loss(**p)
        p = packet(1); p['repair_parents'] = [(1, 1)]
        with self.assertRaises(BatchHold): rl_batch_loss(**p)

    def test_invalid_stopped_and_unresolved_utilities_are_retained(self):
        p = packet(1); p['repair_utility'] = tensor([0.])
        result = rl_batch_loss(**p)
        self.assertEqual(result['normalizing_attempt_count'], 5)
        self.assertEqual(result['root_attempt_count'], 4)
        self.assertEqual(float(result['repair_credit'][0]), -1.2+.14)

    def test_wrong_utility_band_or_implicit_dtype_change_is_not_admitted(self):
        p = packet(); p['root_utility'][0, 0] = .5
        with self.assertRaises(BatchHold): rl_batch_loss(**p)
        p = packet(); p['root_reference_log_prob'] = p['root_reference_log_prob'].float()
        with self.assertRaises(BatchHold): rl_batch_loss(**p)
