"""CPU tests of the reward check of proposal section 4.2 (reward.check_before_update)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from .formula import FULL, SIMILARITY_ONLY, score_parts
from .parts import log_record
from .reward_check import format_report, main, reward_check
from .test_support import DEFAULT as S, change, label, open_label, parts

PASS = 10.0        # a lightness change inside "visible and plausible"


def candidates(the_label, *, own_passes=True, own_gain=0.2, far=2.0):
    """The eight kinds of candidate for one pair, as plain numbers.

    The person's own edit is the comparison image itself (D = 0). A shrunken
    edit sits part of the way between the untouched photo and that edit.
    """
    named = [c.id for c in the_label.changes if c.check]

    def made(candidate, d, size, grade, gain):
        return parts(the_label, candidate=candidate, d=d, d_untouched=far,
                     measurements={cid: size for cid in named}, grade=grade, gain=gain)

    own_size = PASS if own_passes else 0.5
    return [
        made('own_edit', 0.0, own_size, 5, own_gain),
        made('do_nothing', far, 0.0, 1, 0.0),
        made('own_quarter', 0.75 * far, own_size / 4, 2, own_gain / 4),
        made('own_half', 0.5 * far, own_size / 2, 3, own_gain / 2),
        made('most_likely', 0.6, PASS * 0.8, 4, 0.1),
        made('most_likely_quarter', 0.8 * far, PASS * 0.2, 2, 0.02),
        made('most_likely_half', 0.6 * far, PASS * 0.4, 3, 0.05),
        made('draw', 1.4, PASS * 0.5, 3, 0.0),
        made('draw', 2.5, -PASS, 1, -0.1),
    ]


def row(report, role, style):
    return next(r for r in report['rows'] if (r['role'], r['wording_style']) == (role, style))


class Counting(unittest.TestCase):
    def setUp(self):
        specific = [label('specific', 'vision', (change('c1'),), pair_id='s%d' % i) for i in range(3)]
        general = [label('general', 'plain', (change('c1'),), pair_id='g%d' % i) for i in range(2)]
        self.records = []
        for the_label in specific + general:
            self.records += candidates(the_label)
        # One specific pair whose own edit misses its own measured check (a noisy label).
        self.records += candidates(label('specific', 'plain', (change('c1'),), pair_id='s-noisy'), own_passes=False)
        # Open requests: on one the person's own edit looks better to Cwupid, on one it looks worse.
        self.records += candidates(open_label(pair_id='o-better'), own_gain=0.2)
        self.records += candidates(open_label(pair_id='o-worse'), own_gain=-0.2)

    def test_rates_are_reported_by_role_and_wording_style(self):
        report = reward_check(self.records, S)
        keys = [(r['role'], r['wording_style']) for r in report['rows']]
        self.assertEqual(keys, [('general', 'plain'), ('general', 'all'), ('open', 'bank phrase'), ('open', 'all'),
                                ('specific', 'plain'), ('specific', 'vision'), ('specific', 'all'), ('all', 'all')])
        self.assertEqual(row(report, 'specific', 'vision')['pairs'], 3)
        self.assertEqual(row(report, 'all', 'all')['pairs'], 8)

    def test_the_persons_own_edit_ranks_first_where_the_reward_is_sound(self):
        report = reward_check(self.records, S)
        self.assertEqual(row(report, 'specific', 'vision')['own_edit_first'], {'count': 3, 'of': 3, 'rate': 1.0})
        self.assertEqual(row(report, 'general', 'plain')['own_edit_first']['rate'], 1.0)
        self.assertEqual(row(report, 'specific', 'vision')['do_nothing_above_own']['count'], 0)
        self.assertEqual(row(report, 'specific', 'vision')['any_shrunken_above_own']['count'], 0)

    def test_do_nothing_ranking_above_the_own_edit_is_counted(self):
        # The open pair whose own edit Cwupid scores below the untouched photo: do-nothing wins (section 4.8).
        report = reward_check(self.records, S)
        opened = row(report, 'open', 'bank phrase')
        self.assertEqual(opened['own_edit_first'], {'count': 1, 'of': 2, 'rate': 0.5})
        self.assertEqual(opened['do_nothing_above_own'], {'count': 1, 'of': 2, 'rate': 0.5})
        self.assertEqual(opened['any_shrunken_above_own']['count'], 1)
        self.assertEqual(opened['own_quarter_above_own']['count'], 1)
        self.assertNotIn('own_edit_passes_all_critical_checks', opened)     # an open request has no check

    def test_how_often_the_own_edit_passes_its_own_checks(self):
        report = reward_check(self.records, S)
        self.assertEqual(row(report, 'specific', 'vision')['own_edit_passes_all_critical_checks']['rate'], 1.0)
        self.assertEqual(row(report, 'specific', 'plain')['own_edit_passes_all_critical_checks'],
                         {'count': 0, 'of': 1, 'rate': 0.0})
        self.assertEqual(row(report, 'specific', 'all')['own_edit_passes_all_critical_checks'],
                         {'count': 3, 'of': 4, 'rate': 0.75})
        self.assertAlmostEqual(row(report, 'specific', 'all')['share_of_own_checks_passed']['mean'], 0.75)

    def test_an_own_edit_that_fails_its_check_loses_to_the_editor(self):
        noisy = row(reward_check(self.records, S), 'specific', 'plain')
        self.assertEqual(noisy['own_edit_first']['count'], 0)
        self.assertEqual(noisy['most_likely_above_own']['count'], 1)
        self.assertEqual(noisy['any_draw_above_own']['count'], 1)
        self.assertAlmostEqual(noisy['share_of_draws_above_own']['mean'], 0.5)

    def test_the_same_log_can_be_checked_under_other_settings(self):
        rule_a = S.replace({'nothing_named_rules.closer_than_untouched.enabled': True})
        opened = row(reward_check(self.records, rule_a), 'open', 'bank phrase')
        # Under rule (a) do-nothing earns no bonus, so it no longer ranks above the own edit that Cwupid
        # dislikes. A shrunken edit still does: it is closer than the untouched photo, so it keeps the
        # bonus, and Cwupid dislikes it less. Rule (a) removes do-nothing, not "do less".
        self.assertEqual(opened['do_nothing_above_own']['count'], 0)
        self.assertEqual(opened['any_shrunken_above_own']['count'], 1)
        self.assertEqual(opened['own_edit_first']['count'], 1)

    def test_similarity_only_mode_ranks_by_distance_alone(self):
        report = reward_check(self.records, S, SIMILARITY_ONLY)
        self.assertEqual(row(report, 'all', 'all')['own_edit_first'], {'count': 8, 'of': 8, 'rate': 1.0})
        # The checks are still read, in full mode, because they describe the labels.
        self.assertEqual(row(report, 'specific', 'all')['own_edit_passes_all_critical_checks']['count'], 3)

    def test_mean_scores_are_reported_per_kind_of_candidate(self):
        everything = row(reward_check(self.records, S), 'all', 'all')
        self.assertGreater(everything['mean_U_own_edit']['mean'], everything['mean_U_do_nothing']['mean'])
        self.assertEqual(everything['mean_U_draw']['of'], 8)

    def test_a_pair_without_the_own_edit_is_counted_and_skipped(self):
        records = [p for p in self.records if not (p.pair_id == 's0' and p.candidate == 'own_edit')]
        vision = row(reward_check(records, S), 'specific', 'vision')
        self.assertEqual((vision['pairs'], vision['pairs_without_own_edit'], vision['own_edit_first']['of']), (3, 1, 2))

    def test_a_tie_is_not_ranking_first(self):
        the_label = open_label(pair_id='tie')
        same = [parts(the_label, candidate=kind, d=1.0, gain=0.0) for kind in ('own_edit', 'do_nothing')]
        opened = row(reward_check(same, S), 'open', 'bank phrase')
        self.assertEqual(opened['own_edit_first']['count'], 0)
        self.assertEqual(opened['own_edit_first_or_tied']['count'], 1)
        self.assertEqual(opened['do_nothing_tied_with_own']['count'], 1)
        self.assertEqual(opened['do_nothing_above_own']['count'], 0)

    def test_two_requests_on_one_pair_are_two_groups(self):
        first = label('specific', 'plain', (change('c1'),), pair_id='p', slot='D')
        second = label('general', 'plain', (change('c1'),), pair_id='p', slot='A')
        report = reward_check(candidates(first) + candidates(second), S)
        self.assertEqual(row(report, 'all', 'all')['pairs'], 2)

    def test_an_overdone_edit_is_counted_on_its_own(self):
        the_label = label('specific', 'plain', (change('c1'),), pair_id='over')
        records = candidates(the_label)
        # the person's edit overdone: far from the final, but every check still passes and Cwupid likes it
        records.append(parts(the_label, candidate='own_overdone', d=1.5, d_untouched=2.0,
                             measurements={'c1': PASS * 1.5}, grade=5, gain=0.9))
        report = reward_check(records, S)
        mine = row(report, 'specific', 'plain')
        self.assertIn('own_overdone_above_own', mine)
        self.assertEqual(mine['own_edit_first']['of'], 1)
        self.assertEqual(mine['mean_U_own_overdone']['of'], 1)
        for rule in ('plan', 'none', 'own_factor'):
            self.assertEqual(mine['cap_rule_comparison'][rule]['own_overdone_above_own']['of'], 1)
        self.assertEqual(mine['own_overdone_is_blend']['rate'], 0.0)

    def test_bad_input_is_refused(self):
        the_label = label('specific', 'plain', (change('c1'),))
        with self.assertRaises(ValueError):
            reward_check([parts(the_label, candidate='own_edit'), parts(the_label, candidate='own_edit')], S)
        with self.assertRaises(ValueError):
            reward_check([parts(the_label, candidate='mystery')], S)
        with self.assertRaises(ValueError):
            reward_check(self.records, S, 'everything')


class Tool(unittest.TestCase):
    def test_it_runs_from_a_log_file_and_prints_a_table(self):
        records = candidates(label('specific', 'vision', (change('c1'),))) + candidates(open_label(pair_id='o'),
                                                                                         own_gain=-0.2)
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'check.jsonl'
            log.write_text(''.join(json.dumps(log_record(p, score_parts(p, S, FULL))) + '\n' for p in records),
                           encoding='utf-8')
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                code = main(['--log', str(log), '--json', str(Path(folder) / 'report.json')])
            self.assertEqual(code, 0)
            report = json.loads((Path(folder) / 'report.json').read_text(encoding='utf-8'))
        text = printed.getvalue()
        self.assertIn('own first', text)
        self.assertIn('do-nothing above', text)
        self.assertIn('1 of 1 (100%)', text)
        self.assertEqual(row(report, 'open', 'bank phrase')['do_nothing_above_own']['count'], 1)
        self.assertEqual(format_report(report).splitlines()[1].split()[0], 'role')


if __name__ == '__main__':
    unittest.main()
