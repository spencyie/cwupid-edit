import copy
import itertools
import json
import math
import unittest
import torch
from action_units_v2 import digest
from . import TraceSession, completion_bound, Bernoulli, Categorical, CensoredNormal

GRAMMAR = digest('synthetic enumerated grammar; not a production schema adapter')
ACTOR = digest('synthetic actor heads')
REFERENCE = digest('independent synthetic reference heads')
LIMITS = {'calls': 3, 'points': 3, 'masks': 2}


def bound(points=0, masks=0, calls=0, **kwargs):
    return completion_bound(LIMITS, operation_calls=calls, masks=masks, fixed_points=points, **kwargs)


def session(replay=None, role=ACTOR):
    return TraceSession(GRAMMAR, role, anchor=torch.tensor(0., dtype=torch.float64, requires_grad=True), replay=replay)


def toy(present, count=None, value=None, *, replay=None, presence_logit=None):
    trace = session(replay, REFERENCE if presence_logit is not None else ACTOR)
    logit = torch.tensor(math.log(.7/.3), dtype=torch.float64, requires_grad=True) if presence_logit is None else presence_logit
    trace.decision('mask/present', 'S', Bernoulli(logit), observed=present if replay is None else None, teacher_forced=replay is None)
    if present:
        trace.decision('mask/count', 'S', Categorical([1, 2, 4], [math.log(.5), math.log(.3), math.log(.2)]), observed=count if replay is None else None, teacher_forced=replay is None)
    trace.checkpoint('S', bound(count if present else 0, int(present), int(present)))
    if present and count <= 3:
        trace.decision('exposure/value', 'V', Categorical([0., .5, 1.], [math.log(.2), math.log(.5), math.log(.3)]),
            observed=value if replay is None else None, teacher_forced=replay is None)
    trace.finish()
    return trace


class TraceTests(unittest.TestCase):
    def test_enumerated_complete_and_stopped_mass_is_one(self):
        traces = [toy(False), toy(True, 4)]+[toy(True, c, v) for c, v in itertools.product((1, 2), (0., .5, 1.))]
        self.assertAlmostEqual(sum(float(t.scores()['whole_log_prob'].detach().exp()) for t in traces), 1., places=14)
        stopped = traces[1]
        self.assertTrue(stopped.scores()['stopped'])
        self.assertAlmostEqual(float(stopped.scores()['whole_log_prob'].detach().exp()), .14)
        self.assertEqual(stopped.scores()['scored_events'], 2)
        with self.assertRaises(ValueError): stopped.decision('hidden retry', 'V', Categorical([1], [0]), generator=torch.Generator())

    def test_same_sampler_replay_ratio_one_with_stopped_prefix(self):
        for args in ((False,), (True, 4), (True, 2, .5)):
            initial = toy(*args); receipt = json.loads(json.dumps(initial.finish()))
            replay = toy(*args, replay=receipt)
            self.assertEqual(receipt, replay.finish())
            self.assertEqual(float((replay.scores()['whole_log_prob']-initial.scores()['whole_log_prob']).detach().exp()), 1.)

    def test_independent_reference_scores_same_events_with_own_parameters(self):
        actor = toy(True, 2, .5); receipt = actor.finish()
        reference_logit = torch.tensor(-.8, dtype=torch.float64, requires_grad=True)
        reference = toy(True, 2, .5, replay=receipt, presence_logit=reference_logit)
        self.assertEqual(reference.finish()['trace_sha256'], receipt['trace_sha256'])
        self.assertNotEqual(float(reference.scores()['whole_log_prob'].detach()), float(actor.scores()['whole_log_prob'].detach()))
        self.assertIsNotNone(torch.autograd.grad(reference.scores()['whole_log_prob'], reference_logit)[0])

    def test_generation_records_sampled_output_not_latent(self):
        t = session(); d = CensoredNormal(0., 1., 100., 0.)
        v = t.decision('exposure/value', 'V', d, generator=torch.Generator().manual_seed(7))
        self.assertEqual(v, 1.); receipt = t.finish()
        self.assertEqual(receipt['steps'][0]['value'], 1.)
        self.assertNotIn('latent', json.dumps(receipt))
        self.assertEqual(float(t.scores()['whole_log_prob'].detach()), float(d.atom_log_mass(1.)))

    def test_forced_defaults_have_no_stage_event_weight(self):
        t = session()
        t.decision('fixed', 'S', Categorical(['default'], [3.]), observed='default', teacher_forced=True)
        t.checkpoint('S', bound())
        t.decision('collapsed', 'V', CensoredNormal(1., 1., 0., 0.), observed=1., teacher_forced=True)
        t.finish(); scores = t.scores()
        self.assertEqual(scores['scored_events'], 0); self.assertEqual(scores['stage_event_counts'], {})
        self.assertEqual(float(scores['sft_loss'].detach()), 0.)

    def test_stage_averaging_pools_all_t_levels_and_differs_from_whole_trace(self):
        t = session(); d = Categorical([0, 1], [0., 1.])
        for stage, values in [('S', [1]), ('T1', [0, 1]), ('T3', [1]), ('G', [0]), ('V', [0, 1, 1, 1])]:
            for i, v in enumerate(values): t.decision(f'{stage}/{i}', stage, d, observed=v, teacher_forced=True)
            if stage != 'V': t.checkpoint(stage, bound())
        t.finish(); scores = t.scores()
        self.assertEqual(scores['stage_event_counts'], {'S': 1, 'T': 3, 'G': 1, 'V': 4})
        expected = -d.log_prob(1)-(d.log_prob(0)+2*d.log_prob(1))/3-d.log_prob(0)-(d.log_prob(0)+3*d.log_prob(1))/4
        torch.testing.assert_close(scores['sft_loss'], expected)
        self.assertNotEqual(float(scores['sft_loss'].detach()), float(-scores['whole_log_prob'].detach()))

    def test_sft_density_range_term_does_not_change_rl_whole_likelihood(self):
        d = CensoredNormal(-5., 5., 0., 0.)
        t = session(); t.decision('value', 'V', d, observed=.12345678901234567, teacher_forced=True)
        receipt = json.loads(json.dumps(t.finish())); scores = t.scores()
        self.assertEqual(receipt['steps'][0]['value'].hex(), (.12345678901234567).hex())
        torch.testing.assert_close(scores['whole_log_prob'], d.log_prob(.12345678901234567))
        torch.testing.assert_close(scores['sft_loss'], -d.log_prob(.12345678901234567, normalized=True))

    def test_missing_extra_or_changed_replay_events_refused(self):
        receipt = toy(True, 2, .5).finish()
        t = session(receipt)
        t.decision('mask/present', 'S', Bernoulli(1.))
        with self.assertRaises(ValueError): t.finish()
        t = session(receipt)
        with self.assertRaises(ValueError): t.decision('changed/path', 'S', Bernoulli(1.))
        bad = copy.deepcopy(receipt); bad['steps'][0]['value'] = False
        with self.assertRaises(ValueError): session(bad)

    def test_replay_stop_rule_and_forced_support_cannot_change(self):
        receipt = toy(True, 4).finish(); t = session(receipt)
        t.decision('mask/present', 'S', Bernoulli(1.))
        t.decision('mask/count', 'S', Categorical([1, 2, 4], [0., 0., 0.]))
        with self.assertRaises(ValueError): t.checkpoint('S', bound(2, 1, 1))
        t = session(receipt)
        with self.assertRaises(ValueError): t.decision('mask/present', 'S', Categorical([True], [0.]))

    def test_reference_cannot_change_bounds_atoms_or_reference_measure(self):
        original = session()
        original.decision('value', 'V', CensoredNormal(-1., 1., 0., 0., defaults=(0.,), atom_logits=[0., 0.]),
            observed=.3, teacher_forced=True)
        receipt = original.finish()
        for changed in (CensoredNormal(-2., 2., 0., 0., defaults=(0.,), atom_logits=[0., 0.]),
                        CensoredNormal(-1., 1., 0., 0.), Categorical([.3, .4], [0., 0.])):
            replay = session(receipt, REFERENCE)
            with self.assertRaises(ValueError): replay.decision('value', 'V', changed)

    def test_open_trace_error_holds_instead_of_hidden_resampling(self):
        trace = session()
        with self.assertRaises(ValueError):
            trace.decision('bad', 'V', Categorical([1, 2], [0., 0.]), observed=3, teacher_forced=True)
        with self.assertRaises(ValueError):
            trace.decision('bad', 'V', Categorical([1, 2], [0., 0.]), generator=torch.Generator())
        with self.assertRaises(ValueError): trace.finish()

    def test_stage_regression_and_missing_checkpoint_refused(self):
        t = session(); d = Bernoulli(0.)
        t.decision('s', 'S', d, observed=False, teacher_forced=True)
        with self.assertRaises(ValueError): t.decision('v', 'V', d, observed=False, teacher_forced=True)
        with self.assertRaises(ValueError): t.finish()
        t = session(); t.decision('s', 'S', d, observed=False, teacher_forced=True)
        t.checkpoint('S', bound()); t.decision('v', 'V', d, observed=False, teacher_forced=True)
        with self.assertRaises(ValueError): t.decision('earlier', 'G', d, observed=False, teacher_forced=True)

    def test_out_of_support_original_is_never_clamped_or_dropped(self):
        t = session()
        with self.assertRaises(ValueError): t.decision('value', 'V', CensoredNormal(0., 1., 0., 0.), observed=1.001, teacher_forced=True)
        self.assertEqual(t._steps, [])
        self.assertEqual(t._status, 'held')
        with self.assertRaises(ValueError): t.decision('value', 'V', CensoredNormal(0., 1., 0., 0.), observed=.5, teacher_forced=True)

    def test_mask_calls_warp_and_unresolved_polygon_minima_count(self):
        p = completion_bound({'calls': 3, 'points': 9, 'masks': 2}, operation_calls=1, masks=2,
            fixed_points=1, unresolved=['leaf', 'polygon'], warp=True)
        self.assertEqual(p['minimum_calls'], 3); self.assertEqual(p['minimum_points'], 9)
        self.assertTrue(p['necessary_count_bounds_fit'])
        p = completion_bound({'calls': 2, 'points': 100, 'masks': 2}, operation_calls=1, masks=2, fixed_points=0)
        self.assertFalse(p['necessary_count_bounds_fit']); self.assertEqual(p['reason'], 'minimum_calls')
        with self.assertRaises(ValueError): completion_bound(LIMITS, operation_calls=0, masks=0, fixed_points=0, warp=True)

    def test_checkpoint_does_not_accept_asserted_fit_or_hidden_count_changes(self):
        t = session(); t.decision('s', 'S', Bernoulli(0.), observed=True, teacher_forced=True)
        packet = bound(4, 1, 1); packet['necessary_count_bounds_fit'] = True
        with self.assertRaises(ValueError): t.checkpoint('S', packet)

    def test_scores_cannot_publish_before_terminal_state(self):
        with self.assertRaises(ValueError): session().scores()
