"""CPU tests for the judge's heads, losses, input planning and metrics. No model weights, no photo.

  python -m unittest training.fast.judge.test_judge_model      (needs torch)
"""
from __future__ import annotations

import unittest

import torch

from . import data, metrics
from .model import DEFAULT_WEIGHTS, Heads, losses, ordinal_targets


class HeadsTest(unittest.TestCase):
    def test_cuts_are_ordered_and_grade_is_monotone(self):
        heads = Heads(hidden=16, width=8)
        cuts = heads.cuts()
        self.assertTrue(bool((cuts[1:] > cuts[:-1]).all()))
        self.assertAlmostEqual(float(cuts[0]), -1.5, places=5)
        self.assertAlmostEqual(float(cuts[3]), 1.5, places=3)
        z = torch.linspace(-6, 6, 25)
        grade = 1.0 + torch.sigmoid(z[:, None] - cuts[None, :]).sum(dim=1)
        self.assertTrue(bool((grade[1:] > grade[:-1]).all()))
        self.assertLess(float(grade[0]), 1.1)
        self.assertGreater(float(grade[-1]), 4.9)

    def test_ordinal_targets_from_bounds(self):
        target, mask = ordinal_targets(torch.tensor([4.0, 1.0, 2.0]), torch.tensor([4.0, 2.0, 5.0]))
        self.assertEqual(target[0].tolist(), [1, 1, 1, 0])           # grade 4: above 1, 2, 3; not above 4
        self.assertEqual(mask[0].tolist(), [1, 1, 1, 1])
        self.assertEqual(target[1].tolist(), [0, 0, 0, 0])           # 1 to 2: "above 1" unknown
        self.assertEqual(mask[1].tolist(), [0, 1, 1, 1])
        self.assertEqual(mask[2].tolist(), [1, 0, 0, 0])             # 2 to 5: only "above 1" is known
        self.assertEqual(target[2].tolist(), [1, 0, 0, 0])

    def test_losses_train_a_separable_toy(self):
        torch.manual_seed(0)
        heads = Heads(hidden=8, width=16)
        features = torch.randn(40, 8)
        grades = (features[:, 0] > 0).float() * 4 + 1               # grade 5 or 1 from one feature
        batch = {'lo': grades, 'hi': grades, 'weight': torch.ones(40),
                 'pairs': torch.tensor([(i, j) for i in range(40) for j in range(40) if grades[i] > grades[j]][:200]),
                 'item_target': torch.full((0,), -100, dtype=torch.long),
                 'change_target': torch.zeros(40, 9), 'change_mask': torch.zeros(40, 9),
                 'similar_target': torch.zeros(40), 'similar_mask': torch.zeros(40)}
        optimizer = torch.optim.Adam(heads.parameters(), lr=1e-2)
        first = None
        for _ in range(150):
            out = heads(features, features)
            total, terms, counts = losses(out, batch, DEFAULT_WEIGHTS)
            first = first if first is not None else float(total)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
        self.assertLess(float(total), 0.3 * first)
        out = heads(features)
        self.assertTrue(bool(((out['grade'] >= 3.0) == (grades == 5)).all()))
        self.assertEqual(counts['rank'], 200)

    def test_unlabelled_rows_carry_no_ordinal_loss(self):
        heads = Heads(hidden=8, width=8)
        out = heads(torch.randn(3, 8))
        batch = {'lo': torch.zeros(3), 'hi': torch.zeros(3), 'weight': torch.ones(3), 'pairs': torch.zeros(0, 2, dtype=torch.long),
                 'item_target': torch.zeros(0, dtype=torch.long), 'change_target': torch.zeros(3, 9), 'change_mask': torch.zeros(3, 9),
                 'similar_target': torch.zeros(3), 'similar_mask': torch.zeros(3)}
        total, terms, counts = losses(out, batch, DEFAULT_WEIGHTS)
        self.assertEqual(float(total), 0.0)
        self.assertEqual(counts['ordinal'], 0)


class PromptTest(unittest.TestCase):
    def test_tail_and_item_ends(self):
        example = {'request': 'brighter, warmer', 'clauses': ['brighter', 'warmer']}
        text, ends = data.tail_text(example, True)
        self.assertEqual(text, 'Request: brighter, warmer\nItems:\n1. brighter\n2. warmer')
        self.assertEqual([text[:e].splitlines()[-1] for e in ends], ['1. brighter', '2. warmer'])
        self.assertEqual(data.tail_text(example, False), ('Request: brighter, warmer', []))
        self.assertEqual(data.tail_text(example, True, 'request'), ('Request: ' + data.WITHHELD, []))

    def test_splice(self):
        ids, shift = data.splice([5, 9, 6, 9, 7], 9, [3, 2])
        self.assertEqual(ids, [5, 9, 9, 9, 6, 9, 9, 7])
        self.assertEqual(shift, [0, 1, 4, 5, 7])
        with self.assertRaises(ValueError):
            data.splice([5, 9], 9, [3, 2])

    def test_plan_visits_every_bundle_once_per_pass(self):
        sizes = [10, 12, 30, 8, 5, 20]
        keys = data.plan(len(sizes), sizes, passes=2, micro_examples=32, accumulate=2, seed='s')
        visited = [b for _, members in keys for b in members]
        self.assertEqual(sorted(visited), sorted(list(range(6)) * 2))
        for _, members in keys:
            self.assertTrue(sum(sizes[b] for b in members) <= 32 or len(members) == 1)
        self.assertEqual([u for u, _ in keys], sorted(u for u, _ in keys))
        self.assertEqual(data.plan(len(sizes), sizes, passes=2, micro_examples=32, accumulate=2, seed='s'), keys)

    def test_bundles_and_weights(self):
        examples = [{'pair_id': 'a', 'grade': 5}, {'pair_id': 'b', 'grade': 1}, {'pair_id': 'a', 'grade': 1}, {'pair_id': 'a', 'grade': None}]
        self.assertEqual(data.bundles(examples, 2), [[0, 2], [3], [1]])
        self.assertEqual(data.grade_weights(examples), {5: 2.0, 1: 1.0})


def example(pair, cid, kind, grade, request, groups, **extra):
    out = {'id': '%s|%s|%s' % (pair, cid, kind), 'pair_id': pair, 'cid': cid, 'cand_kind': cid.rstrip('_0123456789'),
           'req_kind': kind, 'role': 'general', 'request': request, 'grade': grade, 'groups': groups}
    out.update(extra)
    return out


class MetricsTest(unittest.TestCase):
    def setUp(self):
        g = {'G3|p|single': 4}
        self.examples = [
            example('p', 'human', 'own', 5, 'brighter', ['G1|p', 'G2|p|human', 'G3|p|single'], interaction=g),
            example('p', 'single', 'own', 1, 'brighter', ['G1|p', 'G3|p|single'], interaction=g),
            example('p', 'human', 'opposite', 1, 'darker', ['G2|p|human', 'G3|p|single'], interaction=g),
            example('p', 'single', 'opposite', 5, 'darker', ['G3|p|single'], interaction=g),
            example('p', 'source', 'own', 1, 'brighter', ['G1|p']),
            example('p', 'human', 'unrelated', 2, 'warmer', ['G2|p|human']),
            example('p', 'timid', 'own', 3, 'brighter', ['G1|p'], clause_outcomes=['under'], clause_attrs=[['lightness']]),
        ]
        for kind, expected in (('human', 'follows'), ('source', 'not'), ('flipped', 'not')):
            self.examples.append(example('p', kind, 'e4', None, 'brighter', ['E4|p'], e4_kind=kind, e4_expected=expected, e4_role='general'))
            self.examples[-1]['id'] = 'p|%s|e4' % kind

    def perfect(self):
        pred = {}
        for e in self.examples:
            grade = e['grade'] if e['grade'] is not None else (5 if e.get('e4_expected') == 'follows' else 1)
            pred[e['id']] = {'id': e['id'], 'z': float(grade), 'grade': float(grade), 'items': [[0.1, 0.6, 0.1, 0.1, 0.1]]}
        return pred

    def test_perfect_judge(self):
        result = metrics.all_metrics(self.examples, self.perfect())
        self.assertEqual(result['T1_e4']['balanced_accuracy'], 1.0)
        self.assertEqual(result['T2_request_swap']['opposite'], {'accuracy': 1.0, 'pairs': 1})
        self.assertEqual(result['T2_request_swap']['unrelated'], {'accuracy': 1.0, 'pairs': 1})
        self.assertEqual(result['T3_ranking']['overall']['accuracy'], 1.0)
        self.assertEqual(result['T4_two_by_two']['all'], {'interaction_accuracy': 1.0, 'all_four_orders_right': 1.0, 'groups': 1})
        self.assertEqual(result['T7_items']['three_way_accuracy'], 1.0)
        self.assertEqual(result['T3_ranking']['rank_correlation'], 1.0)

    def test_blind_judges_are_at_chance_on_two_by_two(self):
        image_only = {e['id']: {'z': 1.0 if e['cid'] == 'human' else -1.0, 'grade': 3.0} for e in self.examples}
        text_only = {e['id']: {'z': float(len(e['request'])), 'grade': 3.0} for e in self.examples}
        for pred in (image_only, text_only):
            self.assertEqual(metrics.two_by_two(self.examples, pred)['all']['interaction_accuracy'], 0.5)

    def test_accept_rule_and_balance(self):
        accept_all = {e['id']: {'z': 0.0, 'grade': 5.0} for e in self.examples}
        result = metrics.e4(self.examples, accept_all)
        self.assertEqual(result['by_kind'], {'human': 1.0, 'source': 0.0, 'flipped': 0.0})
        self.assertAlmostEqual(result['balanced_accuracy'], 0.3333, places=4)
        at_three = {e['id']: {'z': 0.0, 'grade': 3.0} for e in self.examples}
        self.assertEqual(metrics.e4(self.examples, at_three)['by_kind']['human'], 1.0)     # 3.0 accepts

    def test_ties_count_half_and_pairs_counted_once(self):
        flat = {e['id']: {'z': 0.0, 'grade': 3.0} for e in self.examples}
        result = metrics.ranking(self.examples, flat)
        self.assertEqual(result['overall']['accuracy'], 0.5)
        ids = [e['id'] for e in self.examples if e['grade'] is not None]
        self.assertLessEqual(result['overall']['pairs'], len(ids) * (len(ids) - 1) // 2)

    def test_spearman(self):
        self.assertEqual(metrics.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertEqual(metrics.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


if __name__ == '__main__':
    unittest.main()
