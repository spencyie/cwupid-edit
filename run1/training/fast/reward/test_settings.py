"""CPU tests of the settings file: one file, every number in it, each with its register id and status."""
from __future__ import annotations

import ast
import copy
import json
import os
import unittest
from pathlib import Path

from .settings import DEFAULT_PATH, PLAN_VERSION, SETTLED, STATUSES, Settings, SettingsError

HERE = Path(__file__).parent
# The plan's register lives on another branch (codex/topup-sample-standard-plan-20261120). Where that
# checkout is on disk, the settings are checked against it; elsewhere that one test is skipped.
REGISTER = Path(os.environ.get(
    'REWARD_PLAN_REGISTER',
    '/path/to/pt_renderer-topup-sample-standard-plan-20261120/research/'
    'jarvisevo_successor/labels_reward_plan/register.json'))
# The files that hold the reward arithmetic and its inputs. They may contain no number but 0 and 1.
NUMBER_FREE = ('formula.py', 'labels.py', 'parts.py', 'scorer.py')


def document() -> dict:
    return json.loads(DEFAULT_PATH.read_text(encoding='utf-8'))


class DefaultFile(unittest.TestCase):
    def setUp(self):
        self.settings = Settings.load()

    def test_it_loads_and_names_the_plan_version(self):
        self.assertEqual(self.settings.plan_version, PLAN_VERSION)
        self.assertEqual(len(self.settings.sha256), 64)

    def test_every_entry_has_a_status_and_a_register_id_or_a_reason(self):
        self.assertGreater(len(self.settings.entries()), 50)
        for name, entry in self.settings.entries():
            self.assertIn(entry['status'], STATUSES, name)
            if entry['register_id'] is None:
                self.assertIn(entry['status'], ('PLACEHOLDER', 'PROPOSAL'), name)
                self.assertTrue(entry.get('reason'), name)

    def test_the_two_items_decided_on_25_nov_are_in_force(self):
        # reward.band_ramp: a ramp at the band edge. label.pinning_formula_human: the pinning number as proposed.
        ramp = self.settings.entry('bands.mode')
        self.assertEqual((ramp['value'], ramp['register_id'], ramp['status']), ('ramp', 'reward.band_ramp', 'DECIDED'))
        for name, value in (('pinning.not_asked', 0.0), ('pinning.asked', 0.5), ('pinning.asked_with_amount', 1.0)):
            entry = self.settings.entry(name)
            self.assertEqual((entry['value'], entry['register_id'], entry['status']),
                             (value, 'label.pinning_formula_human', 'DECIDED'))
        self.assertEqual(self.settings.get('pinning.tier_weight'), {'strong': 3.0, 'moderate': 2.0, 'slight': 1.0})

    def test_both_candidate_rules_are_off(self):
        for rule in ('closer_than_untouched', 'min_visible_change'):
            entry = self.settings.entry('nothing_named_rules.%s.enabled' % rule)
            self.assertIs(entry['value'], False)
            self.assertEqual(entry['status'], 'PROPOSAL')

    def test_open_entries_are_exactly_the_unsettled_ones(self):
        open_names = {name for name, _ in self.settings.open_entries()}
        for name, entry in self.settings.entries():
            self.assertEqual(name in open_names, entry['status'] not in SETTLED, name)
        self.assertIn('weights.specific.similarity', open_names)      # reward.w.specific, PROPOSAL
        self.assertIn('similarity.metric_scale', open_names)          # reward.metric_scales, PLACEHOLDER
        self.assertNotIn('weights.open.quality', open_names)          # reward.w.open, DECIDED

    def test_replace_makes_a_new_document_and_leaves_this_one_alone(self):
        changed = self.settings.replace({'gate2.loose_midpoint': 4.0})
        self.assertEqual(changed.get('gate2.loose_midpoint'), 4.0)
        self.assertEqual(self.settings.get('gate2.loose_midpoint'), 3.0)
        self.assertNotEqual(changed.sha256, self.settings.sha256)
        self.assertEqual(changed.entry('gate2.loose_midpoint')['status'], 'PLACEHOLDER')
        with self.assertRaises(SettingsError):
            self.settings.replace({'gate2.no_such_setting': 1.0})

    @unittest.skipUnless(REGISTER.exists(), 'the plan register is not on this machine')
    def test_register_ids_and_statuses_match_the_plan_register(self):
        register = json.loads(REGISTER.read_text(encoding='utf-8'))
        self.assertEqual(register['plan_version'], PLAN_VERSION)
        items = {item['id']: item for item in register['items']}
        for name, entry in self.settings.entries():
            register_id = entry['register_id']
            if register_id is None:
                continue
            self.assertIn(register_id, items, name)
            if entry.get('reason'):
                # The rule is in the register; this particular number is not (its reason says so).
                self.assertEqual(entry['status'], 'PLACEHOLDER', name)
            else:
                self.assertEqual(entry['status'], items[register_id]['status'], name)


class Checking(unittest.TestCase):
    def broken(self, change) -> dict:
        doc = copy.deepcopy(document())
        change(doc)
        return doc

    def refuse(self, change):
        with self.assertRaises(SettingsError):
            Settings(self.broken(change))

    def test_another_plan_version_is_refused(self):
        self.refuse(lambda doc: doc.update(plan_version='2026-11-24.76'))

    def test_an_unknown_status_is_refused(self):
        self.refuse(lambda doc: doc['values']['bands']['mode'].update(status='AGREED'))

    def test_a_decided_entry_must_name_its_register_item(self):
        self.refuse(lambda doc: doc['values']['bands']['mode'].update(register_id=None))

    def test_an_entry_outside_the_register_must_give_a_reason(self):
        self.refuse(lambda doc: doc['values']['bands']['u_headroom'].pop('reason'))

    def test_metric_weights_must_add_to_one(self):
        self.refuse(lambda doc: doc['values']['similarity']['metric_weight'].update(
            value={'ciede2000': 0.5, 'flip': 0.5, 'lpips': 0.5}))

    def test_a_scale_must_be_ordered(self):
        self.refuse(lambda doc: doc['values']['checks']['scales']['dL']['t1'].update(value=9.0))

    def test_a_judge_weight_above_the_cap_is_refused(self):
        self.refuse(lambda doc: doc['values']['judge']['weight']['specific'].update(value=0.6))

    def test_a_role_must_keep_some_weight(self):
        def zero(doc):
            for component in doc['values']['weights']['open'].values():
                component['value'] = {'at_pinning_0': 0.0, 'at_pinning_1': 0.0}
        self.refuse(zero)

    def test_the_strict_window_cannot_be_wider_than_the_loose_one(self):
        self.refuse(lambda doc: doc['values']['gate2']['strict_midpoint'].update(value=5.0))

    def test_an_unknown_band_mode_is_refused(self):
        self.refuse(lambda doc: doc['values']['bands']['mode'].update(value='soft'))


class NoNumbersInTheCode(unittest.TestCase):
    """code.reward_now: every weight and threshold lives in one settings file."""

    def test_the_reward_code_holds_no_number_but_zero_and_one(self):
        for filename in NUMBER_FREE:
            tree = ast.parse((HERE / filename).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                        and not isinstance(node.value, bool):
                    self.assertIn(node.value, (0, 1), '%s line %d holds the number %r'
                                  % (filename, node.lineno, node.value))


if __name__ == '__main__':
    unittest.main()
