"""Enumerated conditional mass and actual one-forward neural branch fixtures."""
import copy
import itertools
import unittest
import torch
from action_units_v2 import digest
from policy_probability_v1 import TraceSession, completion_bound
from policy_decoder_v1 import SharedDecoder, HeadSpec, OperationSpec, QueryKey, frozen_reference
from policy_decoder_v1.test_core import config, memory
from policy_layout_v1 import FieldSetDomain
from . import BranchPlan, Branch, Condition

ROOT = QueryKey('presence', 'wb', -1)
FIELDS = QueryKey('fields', 'wb', -1)
A = QueryKey('ca', 'wb', -1)
B = QueryKey('cb', 'wb', -1)


def plan():
    return BranchPlan('S', (
        Branch(ROOT), Branch(FIELDS, (Condition(ROOT.event_path('S'), 'equals', True),)),
        Branch(A, (Condition(FIELDS.event_path('S'), 'contains', 'a'),)),
        Branch(B, (Condition(FIELDS.event_path('S'), 'contains', 'b'),))))


def decoder():
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(309)
        return SharedDecoder(config(operations=(OperationSpec('wb', True, False),),
            heads=(HeadSpec('presence', 'presence', ('S',)),
                HeadSpec('fields', 'categorical', ('S',), values=FieldSetDomain(('a', 'b')).categorical_values(max_categories=3)),
                HeadSpec('ca', 'categorical', ('S',), values=(1, 2)),
                HeadSpec('cb', 'categorical', ('S',), values=(3, 4))))).double()


def neural_outputs(model, bank):
    queries = tuple(b.query for b in plan().branches)
    outputs = model('S', (queries,), bank, prefixes=((),))[0]
    return {q.event_path('S'): model.config.heads[model._heads[q.head]].distribution(raw) for q, raw in zip(queries, outputs)}


def trace(branch_plan, model, outputs, *, observed=None, generator=None, replay=None):
    actor_trace = TraceSession(digest({'fixture': 'conditional same-pass mechanics', 'plan': branch_plan.sha256}),
        digest('actual shared neural head fixture'), anchor=model.query_head.weight.reshape(-1)[0], replay=replay)
    cursor = branch_plan.cursor(); delivered = set()
    while (query := cursor.next()) is not None:
        path = query.event_path('S'); delivered.add(path)
        options = {} if replay is not None else ({'teacher_forced': True, 'observed': observed[path]}
            if observed is not None else {'generator': generator})
        actual = actor_trace.decision(path, 'S', outputs[path], **options)
        cursor.accept(query, actual)
    result = cursor.finish()
    if observed is not None and set(observed) != delivered: raise ValueError('inactive/unrequested observations must not enter the trace')
    actor_trace.checkpoint('S', completion_bound({'calls': 128, 'points': 1024, 'masks': 16},
        operation_calls=int(result['records'][0].value), masks=0, fixed_points=0))
    return actor_trace.finish(), actor_trace.scores(), result


class PlanTests(unittest.TestCase):
    def test_cursor_owns_deeply_immutable_nested_condition_literals(self):
        from dataclasses import FrozenInstanceError
        literal = {'nested': [True, {'value': 1}]}
        p = BranchPlan('S', (Branch(ROOT), Branch(FIELDS, (Condition(ROOT.event_path('S'), 'equals', literal),))))
        cursor = p.cursor()
        p.branches[1].conditions[0].value['nested'][1]['value'] = 2
        with self.assertRaises(ValueError): p.verify()
        with self.assertRaises(FrozenInstanceError): cursor._plan.branches = ()
        with self.assertRaises(FrozenInstanceError): cursor._plan.branches[1].conditions[0].value = b'false'
        with self.assertRaises(FrozenInstanceError): cursor._plan.branches[0].query.head = 'changed'
        self.assertEqual(cursor.next(), ROOT); cursor.accept(ROOT, literal)
        self.assertEqual(cursor.next(), FIELDS); cursor.accept(FIELDS, ('a',))
        self.assertIsNone(cursor.next()); self.assertEqual(len(cursor.finish()['records']), 2)

    def test_replacing_the_cursor_snapshot_holds_without_a_recoverable_retry(self):
        cursor = plan().cursor(); cursor._plan = plan()
        with self.assertRaises(ValueError): cursor.next()
        self.assertEqual(cursor.status, 'held')
        cursor._plan = cursor._sealed_plan
        with self.assertRaises(ValueError): cursor.next()

    def test_compiled_conditions_preserve_nested_membership_and_typed_equality(self):
        for operator, expected, actual, active in (
                ('equals', True, 1, False), ('equals', {'a': [1, False]}, {'a': [1, False]}, True),
                ('one_of', [{'a': [True]}, [1, False]], {'a': [True]}, True),
                ('one_of', [True], 1, False), ('contains', {'k': [1]}, [{'k': [1]}], True)):
            p = BranchPlan('S', (Branch(ROOT), Branch(FIELDS, (Condition(ROOT.event_path('S'), operator, expected),))))
            cursor = p.cursor(); self.assertEqual(cursor.next(), ROOT); cursor.accept(ROOT, actual)
            following = cursor.next(); self.assertEqual(following == FIELDS, active)
            if active: cursor.accept(FIELDS, ('a',)); self.assertIsNone(cursor.next())
            self.assertEqual(len(cursor.finish()['records']), 1+int(active))

    def test_mutable_query_addresses_are_refused_before_execution(self):
        # The decoder already requires typed tuple addresses. Standalone cursors
        # must not retain a mutable list inside an otherwise frozen QueryKey.
        invalid = QueryKey('presence', 'wb', -1, tree_path=[0])
        p = BranchPlan('S', (Branch(invalid),))
        with self.assertRaises(ValueError): p.cursor()

    def test_all_conditional_branches_form_one_normalized_neural_law(self):
        model = decoder(); outputs = neural_outputs(model, memory()); branch_plan = plan()
        observations = [{ROOT.event_path('S'): False}]
        for fields in (('a',), ('b',), ('a', 'b')):
            for va, vb in itertools.product((1, 2) if 'a' in fields else (None,), (3, 4) if 'b' in fields else (None,)):
                record = {ROOT.event_path('S'): True, FIELDS.event_path('S'): fields}
                if va is not None: record[A.event_path('S')] = va
                if vb is not None: record[B.event_path('S')] = vb
                observations.append(record)
        receipts = [trace(branch_plan, model, outputs, observed=record) for record in observations]
        mass = sum(scores['whole_log_prob'].exp() for _, scores, _ in receipts)
        self.assertAlmostEqual(float(mass.detach()), 1., places=13)
        self.assertEqual(len(receipts), 9)
        self.assertEqual(receipts[0][1]['scored_events'], 1)
        self.assertEqual(len(receipts[0][2]['inactive_paths']), 3)
        self.assertEqual(sorted(scores['scored_events'] for _, scores, _ in receipts), [1, 3, 3, 3, 3, 4, 4, 4, 4])
        (-receipts[-1][1]['whole_log_prob']).backward()
        self.assertGreater(float(model.output_heads[1].weight.grad.abs().sum()), 0.)
        PlanTests.mass_report = {'scope': 'tiny random neural conditional-count fixture, not complete v9 grammar',
            'complete_traces_enumerated': len(receipts), 'total_mass': float(mass.detach()),
            'absolute_tolerance': 1e-13, 'absent_root_scored_events': receipts[0][1]['scored_events'],
            'absent_descendants_unscored': len(receipts[0][2]['inactive_paths']), 'optimizer_steps': 0}

    def test_actual_samples_and_frozen_reference_use_one_forward_each(self):
        actor = decoder(); reference = frozen_reference(actor); invocations = []
        hooks = [net.register_forward_hook(lambda net, args, out: invocations.append(id(net))) for net in (actor, reference)]
        try:
            own = neural_outputs(actor, memory()); independent = neural_outputs(reference, memory(role='reference'))
            collected, scores, a = trace(plan(), actor, own, generator=torch.Generator().manual_seed(63))
            replay, reference_scores, r = trace(plan(), reference, independent, replay=collected)
        finally:
            for hook in hooks: hook.remove()
        self.assertEqual(invocations, [id(actor), id(reference)])
        self.assertEqual(collected, replay); self.assertEqual(a['inactive_paths'], r['inactive_paths'])
        torch.testing.assert_close(scores['whole_log_prob'], reference_scores['whole_log_prob'], rtol=1e-13, atol=1e-13)
        self.assertEqual(a['network_calls'], 0); self.assertEqual(a['sampling_calls'], 0)
        self.assertFalse(reference_scores['whole_log_prob'].requires_grad)
        PlanTests.replay_report = {'scope': 'all potential diagnostic head parameters computed before arithmetic decisions',
            'actor_neural_forwards': 1, 'reference_neural_forwards': 1, 'branch_cursor_neural_forwards': 0,
            'scored_events': scores['scored_events'], 'inactive_paths': a['inactive_paths'],
            'plan_sha256': plan().sha256, 'trace_sha256': collected['trace_sha256'],
            'likelihood_ratio': float((scores['whole_log_prob'].detach()-reference_scores['whole_log_prob']).exp()),
            'optimizer_steps': 0}

    def test_future_missing_cyclic_and_duplicate_parents_are_refused(self):
        for branches in ((Branch(ROOT, (Condition(ROOT.event_path('S'), 'equals', True),)),),
                (Branch(ROOT), Branch(ROOT)),
                (Branch(ROOT, (Condition('undeclared', 'equals', True),)),),
                (Branch(ROOT, (Condition(FIELDS.event_path('S'), 'equals', True),)), Branch(FIELDS))):
            with self.assertRaises(ValueError): BranchPlan('S', branches)

    def test_parent_types_do_not_merge_boolean_and_integer_observations(self):
        condition = Condition('prior', 'equals', True).checked()
        self.assertTrue(condition.matches({'prior': True})); self.assertFalse(condition.matches({'prior': 1}))
        self.assertFalse(condition.matches({}))
        with self.assertRaises(ValueError): Condition('prior', 'contains', 'a').matches({'prior': 'a'})
        self.assertTrue(Condition('prior', 'one_of', ('x', 'y')).checked().matches({'prior': 'y'}))
        with self.assertRaises(ValueError): Condition('prior', 'one_of', ()).checked()

    def test_only_declared_prior_actual_values_can_activate_a_branch(self):
        p = BranchPlan('G', (Branch(A, (Condition('actual_prior', 'equals', True),)),), previous_paths=('actual_prior',))
        with self.assertRaises(ValueError): p.cursor(previous_values={'future_value': True})
        cursor = p.cursor(); self.assertIsNone(cursor.next()); self.assertEqual(cursor.finish()['records'], ())
        cursor = p.cursor(previous_values={'actual_prior': True}); self.assertEqual(cursor.next(), A)
        cursor.accept(A, 2); self.assertIsNone(cursor.next()); self.assertEqual(cursor.finish()['records'][0].value, 2)

    def test_wrong_pending_event_missing_accept_and_suffix_drop_hold(self):
        for problem in ('wrong_event', 'missing_accept', 'suffix'):
            cursor = plan().cursor(); first = cursor.next()
            with self.assertRaises(ValueError):
                if problem == 'wrong_event': cursor.accept(FIELDS, True)
                elif problem == 'missing_accept': cursor.next()
                else: cursor.finish()
            self.assertEqual(cursor.status, 'held')
            with self.assertRaises(ValueError): cursor.accept(first, False)

    def test_plan_copy_and_literal_values_are_isolated(self):
        conditions = [True]; original = BranchPlan('S', (Branch(ROOT), Branch(FIELDS,
            (Condition(ROOT.event_path('S'), 'one_of', conditions),))))
        cursor = original.cursor(); conditions.append(False)
        self.assertEqual(cursor.next(), ROOT); cursor.accept(ROOT, True)
        self.assertEqual(cursor.next(), FIELDS); value = ['a']; cursor.accept(FIELDS, value); value.append('b')
        self.assertIsNone(cursor.next()); result = cursor.finish()
        self.assertEqual(result['records'][-1].value, ['a'])
        original.branches = ()
        with self.assertRaises(ValueError): original.verify()

    def test_changed_plan_identity_cannot_replay_old_literal_tape(self):
        model = decoder(); outputs = neural_outputs(model, memory())
        receipt, _, _ = trace(plan(), model, outputs, observed={ROOT.event_path('S'): False})
        changed = BranchPlan('S', (Branch(ROOT),))
        with self.assertRaises(ValueError): trace(changed, model, outputs, replay=receipt)

    def test_inactive_teacher_forced_values_are_not_published(self):
        model = decoder(); outputs = neural_outputs(model, memory())
        with self.assertRaises(ValueError): trace(plan(), model, outputs,
            observed={ROOT.event_path('S'): False, FIELDS.event_path('S'): ('a',)})
