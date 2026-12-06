"""CPU tests of the label reader, on rows shaped like the labeling run's own files.

The rows below copy the shape of ``rl-labels.jsonl.gz``, of a visit file and of
a pair's ``edit_facts`` (the labeling run of 22 to 25 Nov 2026); the values are
made up.
"""
from __future__ import annotations

import unittest

from .formula import score_parts
from .labels import Label, checked_changes, label_from_export, names_nothing, pinning
from .test_support import DEFAULT as S

# One pair's fact sheet: every visible measured change of the person's edit.
FACTS = [
    {'id': 'N1', 'scope': {'type': 'whole'}, 'attribute': 'contrast', 'direction': 1, 'tier': 'strong', 'weight': 3},
    {'id': 'N2', 'scope': {'type': 'zone', 'ref': 'shadows'}, 'attribute': 'lightness', 'direction': -1,
     'tier': 'moderate', 'weight': 2},
    {'id': 'N3', 'scope': {'type': 'whole'}, 'attribute': 'chroma', 'direction': 1, 'tier': 'moderate', 'weight': 2},
    {'id': 'N4', 'scope': {'type': 'band', 'ref': 'green'}, 'attribute': 'band_hue', 'direction': 1,
     'tier': 'slight', 'weight': 1, 'toward': 'aqua'},
]
PAIR = '73f43252:remix:0f7b1efb:1'


def luna_row(role, style, measured_facts, **extra):
    return dict({'pair_id': PAIR, 'pool': 'rl', 'role': role, 'wording_style': style, 'source': 'luna',
                 'slot': 'A', 'length_class': 'short', 'language': 'en', 'request': 'more punch please',
                 'measured_facts': measured_facts, 'about_original_notes': [1]}, **extra)


class FromTheLabelingFiles(unittest.TestCase):
    def test_critical_representative_is_fixed_by_the_note_before_salience_and_scoring(self):
        from .formula import score_parts
        from .labels import critical_changes
        from .test_support import parts

        def fact(name, tier, scope):
            return {'id': name, 'attribute': 'lightness', 'direction': 1, 'tier': tier, 'scope': {'type': scope}}

        facts = [fact('zone', 'strong', 'zone'), fact('whole', 'slight', 'whole'),
                 fact('a', 'moderate', 'zone'), fact('b', 'moderate', 'zone')]
        visit = luna_row('specific', 'vision', [f['id'] for f in facts])
        notes = [{'n': 1, 'facts': ['whole', 'zone']}, {'n': 2, 'facts': ['b', 'a']}]
        label = label_from_export(visit, facts, notes=notes)
        expected = {'per_fact': {'zone', 'a', 'b'}, 'per_note_largest': {'zone', 'b'},
                    'per_note_whole_first': {'b'}, 'whole_only': set()}
        for rule, wanted in expected.items():
            self.assertEqual({c.id for c in critical_changes(Label.from_json(label.to_json()), S, rule=rule)}, wanted)
        inputs = parts(label, measurements={'whole': 8, 'zone': 0, 'a': 0, 'b': 8})
        default = score_parts(inputs, S)
        strict = score_parts(inputs, S.replace({'checks.critical_rule': 'per_fact'}))
        self.assertEqual([c.id for c in default.checks if c.critical], ['b'])
        self.assertEqual((default.c, strict.c), (1, 0))
        self.assertEqual(default.parts['E'], strict.parts['E'])

    def test_a_general_plain_request_asks_for_the_notes_on_its_list(self):
        made = label_from_export(luna_row('general', 'plain', ['N1']), FACTS)
        self.assertEqual([c.id for c in made.changes], ['N1', 'N2', 'N3', 'N4'])
        self.assertEqual([c.id for c in made.changes if c.asked], ['N1'])
        self.assertEqual([c.id for c in checked_changes(made, S)], ['N1'])
        self.assertFalse(any(c.amount_stated for c in made.changes))
        self.assertAlmostEqual(pinning(made, S), 3 * 0.5 / (3 + 2 + 2 + 1))

    def test_a_specific_request_asks_for_every_clearly_seen_note(self):
        made = label_from_export(luna_row('specific', 'vision', ['N1', 'N2', 'N3']), FACTS)
        self.assertEqual([c.id for c in made.changes if c.check], ['N1', 'N2', 'N3'])
        self.assertAlmostEqual(pinning(made, S), 7 * 0.5 / 8)       # it pins less than the whole edit
        self.assertEqual(made.changes[1].direction, -1)
        self.assertEqual(made.changes[1].scope, {'type': 'zone', 'ref': 'shadows'})

    def test_feeling_and_scene_requests_get_no_measured_check(self):
        for style in ('feeling', 'scene'):
            made = label_from_export(luna_row('general', style, [], about_measured_facts=['N1']), FACTS)
            self.assertTrue(names_nothing(made, S), style)
            self.assertEqual(pinning(made, S), 0.0, style)

    def test_an_open_request_asks_for_nothing(self):
        row = {'pair_id': PAIR, 'role': 'open', 'wording_style': 'bank phrase', 'source': 'phrase_bank_v3',
               'slot': None, 'length_class': 'short', 'language': 'en', 'request': 'make this better'}
        made = label_from_export(row, FACTS)
        self.assertEqual(made.role, 'open')
        self.assertTrue(names_nothing(made, S))
        self.assertEqual(pinning(made, S), 0.0)
        self.assertEqual(len(made.changes), 4)

    def test_an_old_clause_list_states_amounts_where_it_used_an_amount_word(self):
        row = {'pair_id': PAIR, 'role': 'specific', 'wording_style': 'old_rigid', 'source': '14_nov_clause_list',
               'slot': None, 'length_class': 'historical', 'language': 'en',
               'request': 'a lot more contrast, darker shadows, and more colour. nothing else.',
               'requirements': [
                   {'rid': 'R1', 'fact': 'F9', 'attribute': 'contrast', 'direction': 1, 'mode': 'word', 'tier': 'strong'},
                   {'rid': 'R2', 'fact': 'F2', 'attribute': 'lightness', 'direction': -1, 'mode': 'direction',
                    'tier': 'moderate'},
                   {'rid': 'R3', 'fact': 'F4', 'attribute': 'chroma', 'direction': 1, 'mode': 'direction',
                    'tier': 'moderate'}],
               'verified_fact_ids': {'R1': 'N1', 'R2': 'N2', 'R3': 'N3'}}
        made = label_from_export(row, FACTS)
        self.assertEqual({c.id: c.amount_stated for c in made.changes},
                         {'N1': True, 'N2': False, 'N3': False, 'N4': False})
        self.assertAlmostEqual(pinning(made, S), (3 * 1.0 + 2 * 0.5 + 2 * 0.5) / 8)

    def test_luna_rows_carry_no_amount_so_none_is_assumed(self):
        # A gap in the labels, stated in the README: a Luna row does not say whether the request gives an
        # amount. Without the caller's own map every Luna-written request is "asked for, no amount".
        row = luna_row('specific', 'plain', ['N1', 'N2', 'N3'], request='a lot more punch, slightly darker shadows')
        self.assertFalse(any(c.amount_stated for c in label_from_export(row, FACTS).changes))
        told = label_from_export(row, FACTS, amount_stated={'N1': True, 'N4': True})
        self.assertEqual([c.id for c in told.changes if c.amount_stated], ['N1'])   # N4 is not asked for

    def test_a_fact_missing_from_the_fact_sheet_is_an_error(self):
        with self.assertRaises(ValueError):
            label_from_export(luna_row('specific', 'plain', ['N1', 'N9']), FACTS)

    def test_a_black_and_white_conversion_is_counted_but_not_checked(self):
        facts = FACTS + [{'id': 'N5', 'scope': {'type': 'whole'}, 'attribute': 'monochrome', 'direction': 1,
                          'tier': None, 'weight': 3}]
        made = label_from_export(luna_row('specific', 'plain', ['N1', 'N5']), facts)
        self.assertEqual([c.id for c in checked_changes(made, S)], ['N1'])
        self.assertAlmostEqual(pinning(made, S), (3 + 3) * 0.5 / (8 + 3))

    def test_the_five_label_fields_stay_separate(self):
        # axes.separate_fields: role, wording style, source, length class and language.
        made = label_from_export(luna_row('general', 'plain', ['N1']), FACTS)
        self.assertEqual((made.role, made.wording_style, made.source, made.length_class, made.language),
                         ('general', 'plain', 'luna', 'short', 'en'))

    def test_a_label_survives_a_round_trip_through_json(self):
        made = label_from_export(luna_row('specific', 'vision', ['N1', 'N2']), FACTS)
        self.assertEqual(Label.from_json(made.to_json()), made)

    def test_a_built_label_scores(self):
        from .test_support import parts
        made = label_from_export(luna_row('specific', 'plain', ['N1']), FACTS)
        result = score_parts(parts(made, measurements={'N1': 0.3}, grade=4), S)
        self.assertEqual(result.band, 2)
        self.assertEqual(result.checks[0].kind, 'contrast')


if __name__ == '__main__':
    unittest.main()
