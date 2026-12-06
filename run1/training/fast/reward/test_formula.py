"""CPU tests of the reward arithmetic (plan section 8.3). No image, no model.

Run: python -m unittest discover -s training/fast/reward -t .
"""
from __future__ import annotations

import math
import unittest

from .formula import (FULL, SIMILARITY_ONLY, check_interval, distance, run_check, gate2_midpoint, judge_quality_gate, judge_score,
                      quality_value, score_parts, similarity_gate, weights_at)
from .labels import Label, pinning
from .settings import SettingsError
from .test_support import DEFAULT, change, distances_at, label, open_label, parts

S = DEFAULT
VISIBLE = S.scale('dL')['visible']
T1, T2, CAP = S.scale('dL')['t1'], S.scale('dL')['t2'], S.scale('dL')['plausible']
PASS = (VISIBLE + CAP) / 2             # a lightness change well inside "visible and plausible"


def specific(*changes, **kwargs) -> Label:
    return label('specific', 'plain', changes or (change('c1'),), **kwargs)


def U(the_parts, settings=S, mode=FULL) -> float:
    return score_parts(the_parts, settings, mode).utility


class Bands(unittest.TestCase):
    """reward.bands (DECIDED 28 Oct) and reward.band_ramp (DECIDED 25 Nov)."""

    def test_invalid_and_stopped_score_zero(self):
        for status in ('invalid', 'stopped'):
            result = score_parts(parts(specific(), status=status), S)
            self.assertEqual(result.utility, 0.0)
            self.assertEqual(result.band, 0)

    def test_failed_critical_check_is_between_one_and_two(self):
        wrong_way = score_parts(parts(specific(), measurements={'c1': -PASS}, grade=5, gain=1.0, d=0.0), S)
        self.assertEqual(wrong_way.c, 0.0)
        self.assertEqual(wrong_way.band, 1)
        self.assertTrue(1.0 <= wrong_way.utility < 2.0)

    def test_all_critical_checks_passed_is_between_two_and_three(self):
        done = score_parts(parts(specific(), measurements={'c1': PASS}, grade=1, gain=-1.0, d=9.0), S)
        self.assertEqual(done.c, 1.0)
        self.assertEqual(done.band, 2)
        self.assertTrue(2.0 <= done.utility < 3.0)

    def test_a_confirmed_failure_scores_below_every_full_pass(self):
        # reward.quality_bounded: quality can never buy back a failed request.
        best_failure = U(parts(specific(), measurements={'c1': 0.0}, grade=5, gain=9.0, d=0.0))
        worst_pass = U(parts(specific(), measurements={'c1': PASS}, grade=1, gain=-9.0, d=50.0))
        self.assertLess(best_failure, worst_pass)

    def test_no_critical_check_means_c_is_one(self):
        self.assertEqual(score_parts(parts(open_label()), S).c, 1.0)

    def test_u_stays_below_one(self):
        own = score_parts(parts(specific(change('c1', amount=True)), measurements={'c1': PASS}, grade=5, gain=9.0,
                                d=0.0), S)
        self.assertLess(own.u, 1.0)
        self.assertLess(own.utility, 3.0)
        self.assertGreater(own.utility, 2.99)

    def test_ramp_one_percent_short_is_not_a_full_band_worse(self):
        just_short = parts(specific(), measurements={'c1': 0.99 * VISIBLE})
        ramp = score_parts(just_short, S)
        fraction = S.get('checks.ramp.visible_edge_fraction')
        self.assertAlmostEqual(ramp.c, 1 - 0.01 / fraction)
        self.assertGreater(ramp.c, 0.9)
        hard = score_parts(just_short, S.replace({'bands.mode': 'hard'}))
        self.assertEqual(hard.c, 0.0)                # the 28 Oct hard step, for comparison
        self.assertGreater(ramp.utility - hard.utility, 0.9)

    def test_ramp_and_hard_agree_inside_the_interval_and_beyond_the_ramp(self):
        hard = S.replace({'bands.mode': 'hard'})
        for value in (PASS, VISIBLE, 0.0, -PASS, 0.4 * VISIBLE):
            p = parts(specific(), measurements={'c1': value})
            self.assertEqual(score_parts(p, S).c, score_parts(p, hard).c, value)

    def test_do_nothing_fails_a_named_change(self):
        result = score_parts(parts(specific(), measurements={'c1': 0.0}), S)
        self.assertEqual(result.c, 0.0)
        self.assertFalse(result.checks[0].passed)

    def test_overshoot_past_the_plausible_cap_ramps_to_a_failure(self):
        fraction = S.get('checks.ramp.plausible_edge_fraction')
        self.assertEqual(score_parts(parts(specific(), measurements={'c1': CAP}), S).c, 1.0)
        halfway = score_parts(parts(specific(), measurements={'c1': CAP * (1 + fraction / 2)}), S)
        self.assertAlmostEqual(halfway.c, 0.5)
        self.assertEqual(score_parts(parts(specific(), measurements={'c1': CAP * (1 + fraction)}), S).c, 0.0)

    def test_a_scale_with_no_cap_has_no_overshoot(self):
        sharp = specific(change('c1', 'sharpness'))
        self.assertIsNone(S.scale('hf')['plausible'])
        self.assertEqual(score_parts(parts(sharp, measurements={'c1': 1e6}), S).c, 1.0)

    def test_an_unmeasured_critical_check_counts_as_failed(self):
        result = score_parts(parts(specific(), measurements={'c1': None}), S)
        self.assertEqual(result.c, S.get('checks.unresolved_satisfaction'))
        self.assertEqual(result.band, 1)
        self.assertIn('check:c1', result.unresolved)

    def test_the_weakest_critical_check_sets_c(self):
        both = specific(change('c1'), change('c2', 'warmth', tier='moderate'))
        result = score_parts(parts(both, measurements={'c1': PASS, 'c2': 0.75 * S.scale('cast')['visible']}), S)
        self.assertAlmostEqual(result.c, 0.5)
        self.assertEqual(result.band, 1)

    def test_a_slight_change_is_not_critical(self):
        slight = specific(change('c1', tier='slight'))
        result = score_parts(parts(slight, measurements={'c1': 0.0}), S)
        self.assertEqual(result.c, 1.0)              # it cannot cost the band
        self.assertEqual(result.parts['E'], 0.0)     # but it is still measured
        self.assertEqual(result.parts['gate1_measured'], 0.0)   # 8.5: with no critical check, the average counts

    def test_measured_effect_is_the_weighted_share_of_named_changes_done(self):
        three = specific(change('c1', tier='strong'), change('c2', 'warmth', tier='moderate'),
                         change('c3', 'contrast', tier='slight'))
        result = score_parts(parts(three, measurements={'c1': PASS, 'c2': 0.0, 'c3': 0.5}), S)
        weights = S.get('checks.salience_weight')
        expected = (weights['strong'] + weights['slight']) / sum(weights.values())
        self.assertAlmostEqual(result.parts['E'], expected)

    def test_an_amount_word_uses_the_size_tier_of_the_label(self):
        moderate = specific(change('c1', tier='moderate', amount=True))
        low, high, margin_low, margin_high = check_interval(moderate.changes[0], S)
        self.assertEqual((low, high), (T1, T2))
        fraction = S.get('checks.ramp.tier_edge_fraction')
        self.assertAlmostEqual(margin_high, fraction * T2)
        for value, expected in ((T1, 1.0), ((T1 + T2) / 2, 1.0), (T2 + margin_high / 2, 0.5),
                                (T2 + margin_high, 0.0), (T1 - margin_low / 2, 0.5), (CAP, 0.0)):
            self.assertAlmostEqual(score_parts(parts(moderate, measurements={'c1': value}), S).c, expected, msg=value)

    def test_without_an_amount_any_visible_plausible_size_passes(self):
        no_amount = specific(change('c1', tier='moderate', amount=False))
        for value in (VISIBLE, T1, T2, (T2 + CAP) / 2, CAP):
            self.assertEqual(score_parts(parts(no_amount, measurements={'c1': value}), S).c, 1.0, value)

    def test_a_kind_of_change_with_no_scale_gets_no_check(self):
        mono = specific(change('c1', 'monochrome', tier=None))
        result = score_parts(parts(mono, measurements={}), S)
        self.assertEqual(result.checks, ())
        self.assertEqual(result.c, 1.0)


class Pinning(unittest.TestCase):
    """label.pinning_formula_human (DECIDED 25 Nov): the share of the edit the message spells out."""

    def test_an_open_request_has_pinning_zero(self):
        self.assertEqual(pinning(open_label(), S), 0.0)

    def test_every_change_named_with_no_amount_is_one_half(self):
        named = specific(change('c1'), change('c2', 'warmth', tier='slight'))
        self.assertAlmostEqual(pinning(named, S), 0.5)

    def test_every_change_named_with_an_amount_is_one(self):
        named = specific(change('c1', amount=True), change('c2', 'warmth', tier='slight', amount=True))
        self.assertAlmostEqual(pinning(named, S), 1.0)

    def test_weighted_three_two_one(self):
        mixed = specific(change('c1', tier='strong'),                               # asked, no amount: 3 x 0.5
                         change('c2', 'warmth', tier='moderate', asked=False),      # not asked:        2 x 0
                         change('c3', 'contrast', tier='slight', amount=True))      # asked, amount:    1 x 1
        self.assertAlmostEqual(pinning(mixed, S), (3 * 0.5 + 0 + 1 * 1.0) / 6)

    def test_a_change_with_no_size_counts_as_the_settings_say(self):
        mono = specific(change('c1', 'monochrome', tier=None), change('c2', 'warmth', tier='slight', asked=False))
        weights = S.get('pinning.tier_weight')
        heavy = weights[S.get('pinning.untiered_counts_as')]
        self.assertAlmostEqual(pinning(mono, S), heavy * S.get('pinning.asked') / (heavy + weights['slight']))

    def test_similarity_weight_follows_pinning(self):
        # reward.similarity_follows_pinning (DECIDED 10 Nov) with the proposed ends of reward.w.specific.
        self.assertAlmostEqual(weights_at('specific', 0.0, S)['similarity'], 0.20)
        self.assertAlmostEqual(weights_at('specific', 1.0, S)['similarity'], 0.60)
        self.assertAlmostEqual(weights_at('specific', 0.5, S)['similarity'], 0.40)
        self.assertAlmostEqual(weights_at('specific', 0.5, S)['quality'], 0.30)


class Similarity(unittest.TestCase):
    """reward.metrics (DECIDED), reward.metric_mix and reward.metric_scales (PLACEHOLDER)."""

    def test_d_is_one_when_every_metric_sits_on_its_scale(self):
        self.assertAlmostEqual(distance(S.get('similarity.metric_scale'), S), 1.0)
        result = score_parts(parts(specific(), d=1.0, measurements={'c1': PASS}), S)
        self.assertAlmostEqual(result.parts['F'], math.exp(-1))

    def test_d_is_the_weighted_sum_over_the_scales(self):
        self.assertAlmostEqual(distance({'ciede2000': 8.0, 'flip': 0.12, 'lpips': 0.0}, S), 0.5 * 2 + 0.25 * 1)

    def test_a_metric_with_no_weight_need_not_be_measured(self):
        colour_only = S.replace({'similarity.metric_weight': {'ciede2000': 1.0, 'flip': 0.0, 'lpips': 0.0}})
        self.assertAlmostEqual(distance({'ciede2000': 6.0}, colour_only), 1.5)

    def test_a_missing_metric_that_carries_weight_is_unresolved(self):
        self.assertIsNone(distance({'ciede2000': 4.0, 'flip': None, 'lpips': 0.1}, S))
        result = score_parts(parts(specific(), d=None, measurements={'c1': PASS}, gain=1.0), S)
        self.assertIn('similarity', result.unresolved)
        self.assertEqual(result.parts['F'], 0.0)     # unresolved earns nothing
        self.assertEqual(result.parts['gate2'], 0.0)  # and closes the quality bonus

    def test_a_negative_distance_is_refused(self):
        with self.assertRaises(ValueError):
            distance({'ciede2000': -1.0, 'flip': 0.1, 'lpips': 0.1}, S)

    def test_closer_is_never_worse(self):
        named = specific()
        scores = [U(parts(named, d=d, measurements={'c1': PASS}, grade=4, gain=0.2)) for d in (0, 0.5, 1, 2, 4, 8)]
        self.assertEqual(scores, sorted(scores, reverse=True))


class Gates(unittest.TestCase):
    """reward.two_gates (DECIDED 10 Nov); the window numbers are PLACEHOLDERs."""

    def test_gate_two_is_half_open_at_its_midpoint(self):
        self.assertAlmostEqual(similarity_gate(3.0, 3.0, S), 0.5)

    def test_gate_two_goes_from_88_to_12_percent_across_one_unit(self):
        # reward.gate2_smoothness: "from 88% to 12% open across one unit of D".
        self.assertAlmostEqual(similarity_gate(2.5, 3.0, S), 0.88, places=2)
        self.assertAlmostEqual(similarity_gate(3.5, 3.0, S), 0.12, places=2)

    def test_the_window_is_tight_when_pinned_and_loose_when_not(self):
        self.assertEqual(gate2_midpoint('specific', 1.0, S), S.get('gate2.strict_midpoint'))
        self.assertEqual(gate2_midpoint('specific', 0.0, S), S.get('gate2.loose_midpoint'))
        self.assertEqual(gate2_midpoint('specific', 0.5, S), 2.0)
        self.assertEqual(gate2_midpoint('open', 0.0, S), S.get('gate2.loose_midpoint'))

    def test_general_requests_get_the_loose_window_while_the_proposal_is_on(self):
        self.assertEqual(gate2_midpoint('general', 1.0, S), S.get('gate2.loose_midpoint'))
        off = S.replace({'gate2.general_uses_loose_window': False})
        self.assertEqual(gate2_midpoint('general', 1.0, off), S.get('gate2.strict_midpoint'))

    def test_both_gates_multiply_the_quality_bonus(self):
        half_done = specific(change('c1', tier='slight'), change('c2', 'warmth', tier='slight'))
        result = score_parts(parts(half_done, d=3.0, measurements={'c1': PASS, 'c2': 0.0}, grade=5, gain=0.35), S)
        self.assertAlmostEqual(result.parts['gate1'], 0.5)          # no critical check: the average of the named
        self.assertAlmostEqual(result.parts['gate2'], similarity_gate(3.0, result.parts['gate2_midpoint'], S))
        self.assertAlmostEqual(result.parts['Q'], 1.0)
        self.assertAlmostEqual(result.parts['Q_paid'], result.parts['gate1'] * result.parts['gate2'])

    def test_gate_one_is_the_weakest_critical_check(self):
        result = score_parts(parts(specific(), measurements={'c1': 0.75 * VISIBLE}, grade=5), S)
        self.assertAlmostEqual(result.parts['gate1'], 0.5)

    def test_with_nothing_named_gate_one_is_open(self):
        self.assertEqual(score_parts(parts(open_label()), S).parts['gate1'], 1.0)

    def test_a_result_far_from_the_persons_edit_earns_no_quality_bonus(self):
        far = score_parts(parts(open_label(), d=6.0, gain=1.0), S)
        self.assertLess(far.parts['Q_paid'], 1e-4)
        self.assertLess(far.utility, 2.001)


class Quality(unittest.TestCase):
    """reward.quality_score (DECIDED for now), reward.quality_scale (PLACEHOLDER)."""

    def test_unchanged_is_one_half_and_the_full_gain_is_one(self):
        full = S.get('quality.full_gain')
        self.assertAlmostEqual(quality_value(0.0, S), 0.5)
        self.assertAlmostEqual(quality_value(full, S), 1.0)
        self.assertAlmostEqual(quality_value(full / 2, S), 0.75)
        self.assertAlmostEqual(quality_value(-full, S), 0.0)

    def test_the_bonus_is_bounded(self):
        self.assertEqual(quality_value(100.0, S), 1.0)
        self.assertEqual(quality_value(-100.0, S), 0.0)

    def test_the_gain_is_the_plain_mean_of_the_two_parts(self):
        p = parts(open_label(), d=0.0)
        p = type(p)(label=p.label, status='valid', distances=p.distances, untouched_distances=p.untouched_distances,
                    quality_result={'aesthetic_appeal': 0.30, 'para_look': 0.10},
                    quality_untouched={'aesthetic_appeal': 0.00, 'para_look': 0.00})
        self.assertAlmostEqual(score_parts(p, S).parts['quality_gain'], 0.20)

    def test_missing_cwupid_scores_are_unresolved_and_earn_nothing(self):
        result = score_parts(parts(open_label(), gain=None), S)
        self.assertIn('quality', result.unresolved)
        self.assertEqual(result.parts['Q_paid'], 0.0)
        self.assertAlmostEqual(result.utility, 2.0)   # the weight is kept, not handed to another part

    def test_a_look_cwupid_scores_down_gives_its_weight_away(self):
        # reward.quality_off_looks: the label says quality does not apply; no rule sets the flag yet.
        named = specific(quality_applies=False)
        result = score_parts(parts(named, d=0.0, measurements={'c1': PASS}, grade=5, gain=-5.0), S)
        self.assertIsNone(result.parts['Q_paid'])
        self.assertEqual(result.parts['share_quality'], 0.0)
        self.assertAlmostEqual(result.parts['v'], 1.0)


class Judge(unittest.TestCase):
    """reward.judge_rule (DECIDED); the score and the weights are PROPOSALs (Q11a, Q12)."""

    def test_the_score_is_zero_at_level_two_and_one_at_level_four(self):
        for grade, expected in ((1, 0.0), (2, 0.0), (2.5, 0.25), (3, 0.5), (4, 1.0), (5, 1.0)):
            self.assertAlmostEqual(judge_score(grade, S), expected, msg=grade)

    def test_it_is_flat_between_the_full_edit_and_the_edit_at_three_quarters(self):
        # judge.level_order: the person's edit is level 5, the edit at 75% is level 4.
        self.assertEqual(judge_score(4, S), judge_score(5, S))

    def test_not_done_closes_the_quality_bonus_where_the_judge_counts(self):
        for grade, expected in ((1, 0.0), (2, 0.0), (2.5, 0.5), (3, 1.0), (5, 1.0)):
            self.assertAlmostEqual(judge_quality_gate(grade, S), expected, msg=grade)
        closed = score_parts(parts(specific(), measurements={'c1': PASS}, grade=2, gain=0.35), S)
        self.assertEqual(closed.parts['gate1'], 0.0)
        self.assertEqual(closed.parts['Q_paid'], 0.0)

    def test_it_counts_for_specific_requests_only(self):
        # reward.judge_qualified: H1b met the rule for specific requests (90.20%) and missed it for general (85.99%).
        named = (change('c1'),)
        for role, style, moved in (('specific', 'plain', True), ('general', 'plain', False)):
            the_label = label(role, style, named)
            low = U(parts(the_label, measurements={'c1': PASS}, grade=1))
            high = U(parts(the_label, measurements={'c1': PASS}, grade=5))
            self.assertEqual(high > low, moved, role)
        self.assertEqual(U(parts(open_label(), grade=1)), U(parts(open_label(), grade=5)))

    def test_its_grade_is_still_recorded_where_it_does_not_count(self):
        result = score_parts(parts(label('general', 'feeling', (change('c1', asked=False),)), grade=4.5), S)
        self.assertEqual(result.parts['judge_grade'], 4.5)
        self.assertEqual(result.parts['J_monitor'], 1.0)
        self.assertIsNone(result.parts['J'])
        self.assertEqual(result.parts['share_judge'], 0.0)

    def test_a_missing_grade_where_it_counts_is_unresolved(self):
        result = score_parts(parts(specific(), measurements={'c1': PASS}, grade=None), S)
        self.assertIn('judge', result.unresolved)
        self.assertEqual(result.parts['J'], 0.0)
        self.assertEqual(result.parts['gate1'], 1.0)     # a missing grade does not close the bonus by itself

    def test_a_grade_outside_the_levels_is_refused(self):
        for grade in (0.8, 5.5):
            with self.assertRaises(ValueError):
                score_parts(parts(specific(), measurements={'c1': PASS}, grade=grade), S)

    def test_the_weight_cannot_exceed_its_cap(self):
        with self.assertRaises(SettingsError):
            S.replace({'judge.weight.specific': S.get('judge.weight_cap') + 0.1})


class Shares(unittest.TestCase):
    """The table of plan section 8.4: shares of u, each row adding to 100%."""

    def shares(self, the_label, settings=S, **kwargs):
        result = score_parts(parts(the_label, grade=4, **kwargs), settings)
        got = {name: result.parts['share_' + name] for name in ('similarity', 'measured_effect', 'judge', 'quality')}
        self.assertAlmostEqual(sum(got.values()), 1.0)
        return got

    def test_specific_with_every_change_named_and_no_amounts(self):
        # Table row "specific, pinning 0": 13% similarity, 23% checks, 35% judge, 29% quality. Pinning 0 is the
        # row's own name for it; with the adopted pinning number such a request has pinning 0.5 (see the README).
        zero = S.replace({'pinning.asked': 0.0})
        got = self.shares(specific(), zero, measurements={'c1': PASS})
        self.assertEqual([round(100 * got[k]) for k in ('similarity', 'measured_effect', 'judge', 'quality')],
                         [13, 23, 35, 29])

    def test_specific_with_every_change_named_with_amounts(self):
        # Table row "specific, pinning 1": 39%, 16%, 35%, 10%.
        got = self.shares(specific(change('c1', amount=True)), measurements={'c1': PASS})
        self.assertEqual([round(100 * got[k]) for k in ('similarity', 'measured_effect', 'judge', 'quality')],
                         [39, 16, 35, 10])

    def test_general_when_the_judge_counts(self):
        # Table row "general": similarity gate only, 38% checks, 15% judge, 47% quality. The judge does not
        # count for general requests today, so this row needs it switched on.
        counting = S.replace({'judge.counts_for_role.general': True})
        got = self.shares(label('general', 'plain', (change('c1'),)), counting, measurements={'c1': PASS})
        self.assertEqual([round(100 * got[k]) for k in ('similarity', 'measured_effect', 'judge', 'quality')],
                         [0, 38, 15, 47])

    def test_general_today(self):
        got = self.shares(label('general', 'plain', (change('c1'),)), measurements={'c1': PASS})
        self.assertEqual([round(100 * got[k]) for k in ('similarity', 'measured_effect', 'judge', 'quality')],
                         [0, 45, 0, 55])

    def test_open_is_quality_alone(self):
        got = self.shares(open_label())
        self.assertEqual(got, {'similarity': 0.0, 'measured_effect': 0.0, 'judge': 0.0, 'quality': 1.0})

    def test_a_feeling_request_is_quality_alone(self):
        # label.requirements_from_message: feeling and scene requests get no measured check. The judge does
        # not count for general requests, so nothing but Cwupid quality is left (proposal section 4.8).
        feeling = label('general', 'feeling', (change('c1', asked=False),))
        self.assertEqual(self.shares(feeling)['quality'], 1.0)


class NothingNamed(unittest.TestCase):
    """Proposal section 4.8: requests scored by Cwupid quality alone, and the two candidate rules."""

    RULE_A = 'nothing_named_rules.closer_than_untouched.enabled'
    RULE_B = 'nothing_named_rules.min_visible_change.enabled'
    RULE_B_ACTS = 'nothing_named_rules.min_visible_change.acts_as'

    def do_nothing(self, the_label, far=1.0, **kwargs):
        # A do-nothing edit is the untouched photo: as far from the Lightroom final as the untouched photo
        # is (here ``far``, in units of D), with no quality gain and no change to see.
        return parts(the_label, candidate='do_nothing', d=far, d_untouched=far, gain=0.0,
                     whole={'dL': 0.0, 'cast': 0.0, 'chroma': 0.0, 'contrast': 0.0}, **kwargs)

    def test_do_nothing_on_an_open_request_scores_two_and_a_half(self):
        # THE KNOWN PROBLEM, documented and not fixed here: under the default settings a do-nothing edit
        # on an open request is paid 2.5 of 3 (valid 1 + no failed check 1 + half the quality bonus).
        result = score_parts(self.do_nothing(open_label()), S)
        self.assertEqual(result.c, 1.0)
        self.assertEqual(result.parts['Q'], 0.5)
        self.assertGreater(result.parts['gate2'], 0.999)       # well inside the loose window
        self.assertAlmostEqual(result.utility, 2.5, places=3)

    def test_do_nothing_is_paid_less_only_when_the_edit_was_a_big_one(self):
        # The only thing that lowers it is the loose similarity gate: U = 2 + 0.5 x gate 2. A photo whose
        # Lightroom final is two typical distances away still pays 2.49; at the gate's midpoint, 2.25.
        self.assertAlmostEqual(U(self.do_nothing(open_label(), far=2.0)), 2.49, places=2)
        self.assertAlmostEqual(U(self.do_nothing(open_label(), far=S.get('gate2.loose_midpoint'))), 2.25, places=6)

    def test_do_nothing_on_a_feeling_request_scores_the_same(self):
        feeling = label('general', 'feeling', (change('c1', asked=False),))
        self.assertAlmostEqual(U(self.do_nothing(feeling)), 2.5, places=3)

    def test_both_rules_are_off_by_default(self):
        self.assertFalse(S.get(self.RULE_A))
        self.assertFalse(S.get(self.RULE_B))

    def test_rule_a_do_nothing_cannot_earn_the_quality_bonus(self):
        rule_a = S.replace({self.RULE_A: True})
        result = score_parts(self.do_nothing(open_label()), rule_a)
        self.assertEqual(result.parts['rule_a_gate'], 0.0)
        self.assertEqual(result.parts['Q_paid'], 0.0)
        self.assertEqual(result.utility, 2.0)

    def test_rule_a_pays_a_result_closer_than_the_untouched_photo(self):
        rule_a = S.replace({self.RULE_A: True})
        closer = score_parts(parts(open_label(), d=1.0, d_untouched=2.0, gain=0.2), rule_a)
        farther = score_parts(parts(open_label(), d=2.5, d_untouched=2.0, gain=0.2), rule_a)
        self.assertEqual(closer.parts['rule_a_gate'], 1.0)
        self.assertGreater(closer.parts['Q_paid'], 0.7)
        self.assertEqual(farther.parts['Q_paid'], 0.0)     # prettier by Cwupid, but away from the person's edit
        self.assertEqual(closer.utility, U(parts(open_label(), d=1.0, d_untouched=2.0, gain=0.2)))

    def test_rule_a_needs_the_untouched_distance(self):
        rule_a = S.replace({self.RULE_A: True})
        result = score_parts(parts(open_label(), d=1.0, d_untouched=None, gain=0.2), rule_a)
        self.assertIn('closer_than_untouched', result.unresolved)
        self.assertEqual(result.parts['Q_paid'], 0.0)

    def test_rule_b_do_nothing_fails_a_critical_check(self):
        rule_b = S.replace({self.RULE_B: True})
        result = score_parts(self.do_nothing(open_label()), rule_b)
        self.assertEqual(result.c, 0.0)
        self.assertEqual(result.utility, 1.0)

    def test_rule_b_a_visible_change_passes(self):
        rule_b = S.replace({self.RULE_B: True})
        seen = parts(open_label(), d=1.0, gain=0.0, whole={'dL': VISIBLE, 'cast': 0.0, 'chroma': 0.0, 'contrast': 0.0})
        self.assertEqual(score_parts(seen, rule_b).c, 1.0)
        faint = parts(open_label(), d=1.0, gain=0.0, whole={'dL': 0.75 * VISIBLE, 'cast': 0.0})
        self.assertAlmostEqual(score_parts(faint, rule_b).c, 0.5)
        colour = parts(open_label(), d=1.0, gain=0.0, whole={'dL': 0.0, 'chroma': -S.scale('chroma')['visible']})
        self.assertEqual(score_parts(colour, rule_b).c, 1.0)

    def test_rule_b_as_a_quality_gate_only_takes_the_bonus(self):
        gate = S.replace({self.RULE_B: True, self.RULE_B_ACTS: 'quality_gate'})
        result = score_parts(self.do_nothing(open_label()), gate)
        self.assertEqual(result.c, 1.0)
        self.assertEqual(result.utility, 2.0)

    def test_rule_b_unmeasured_counts_as_failed(self):
        rule_b = S.replace({self.RULE_B: True})
        result = score_parts(parts(open_label(), whole=None), rule_b)
        self.assertIn('min_visible_change', result.unresolved)
        self.assertEqual(result.c, 0.0)

    def test_the_rules_leave_requests_that_name_something_alone(self):
        both = S.replace({self.RULE_A: True, self.RULE_B: True})
        named = parts(specific(), d=2.5, d_untouched=2.0, measurements={'c1': PASS}, grade=4, gain=0.2, whole={})
        self.assertEqual(U(named, both), U(named))


class SimilarityOnly(unittest.TestCase):
    """The first pilot rung (proposal section 4.11): a similarity-only reward."""

    def test_a_valid_result_is_paid_for_similarity_alone(self):
        named = specific()
        near = score_parts(parts(named, d=1.0, measurements={'c1': -PASS}, grade=1, gain=-9.0), S, SIMILARITY_ONLY)
        self.assertAlmostEqual(near.utility, 1 + S.get('similarity_only_mode.c_value') + math.exp(-1))
        self.assertEqual(near.checks, ())
        other = score_parts(parts(named, d=1.0, measurements={'c1': PASS}, grade=5, gain=9.0), S, SIMILARITY_ONLY)
        self.assertEqual(near.utility, other.utility)      # checks, judge and quality play no part

    def test_it_needs_nothing_but_the_distances(self):
        result = score_parts(parts(specific(), d=0.5, gain=None), S, SIMILARITY_ONLY)
        self.assertEqual(result.unresolved, ())

    def test_invalid_is_still_zero(self):
        self.assertEqual(U(parts(specific(), status='invalid'), mode=SIMILARITY_ONLY), 0.0)

    def test_the_band_term_is_a_setting(self):
        plain = S.replace({'similarity_only_mode.c_value': 0.0})
        self.assertAlmostEqual(U(parts(specific(), d=0.0), plain, SIMILARITY_ONLY), 2.0, places=6)

    def test_every_role_is_scored_the_same_way(self):
        scores = {U(parts(the_label, d=0.7), mode=SIMILARITY_ONLY)
                  for the_label in (specific(), label('general', 'plain', (change('c1'),)), open_label())}
        self.assertEqual(len(scores), 1)


class Shape(unittest.TestCase):
    def test_roles_that_are_not_built_are_refused(self):
        # mix.selective_share: no selective requests in the first run. roles.numeric: dropped on 17 Nov.
        for role in ('selective', 'numeric'):
            with self.assertRaises(ValueError):
                label(role, 'plain')

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            score_parts(parts(specific()), S, 'everything')

    def test_an_unknown_status_is_refused(self):
        with self.assertRaises(ValueError):
            parts(specific(), status='held')

    def test_the_trainers_word_for_valid_is_accepted(self):
        self.assertEqual(U(parts(specific(), status='complete', measurements={'c1': PASS}, grade=4)),
                         U(parts(specific(), status='valid', measurements={'c1': PASS}, grade=4)))

    def test_the_persons_own_edit_beats_doing_nothing_on_a_specific_request(self):
        named = specific()
        own = U(parts(named, candidate='own_edit', d=0.0, measurements={'c1': PASS}, grade=5, gain=0.2))
        nothing = U(parts(named, candidate='do_nothing', d=2.0, measurements={'c1': 0.0}, grade=1, gain=0.0))
        self.assertGreater(own, 2.5)
        self.assertLess(nothing, 1.5)

    def test_every_part_is_reported(self):
        result = score_parts(parts(specific(), measurements={'c1': PASS}, grade=4, gain=0.1), S)
        for name in ('D', 'D_untouched', 'closer_than_untouched', 'F', 'pinning', 'c', 'E', 'gate1', 'gate2',
                     'quality_gain', 'Q', 'Q_paid', 'judge_grade', 'J', 'v', 'u'):
            self.assertIsNotNone(result.parts[name], name)
        self.assertEqual(result.settings_sha256, S.sha256)
        self.assertAlmostEqual(result.utility, 1 + result.c + result.u)
        self.assertAlmostEqual(result.u, (1 - result.parts['w_judge']) * result.parts['v']
                               + result.parts['w_judge'] * result.parts['J'])

    def test_the_distance_helper_of_the_tests_is_exact(self):
        self.assertAlmostEqual(distance(distances_at(2.75), S), 2.75)



class UnstatedCap(unittest.TestCase):
    """checks.unstated_cap_rule: the upper cap of a check whose request states no amount."""

    OWN = {rule: S.replace({'checks.unstated_cap_rule': rule}) for rule in ('plan', 'none', 'own_factor')}

    def test_the_default_is_the_plan(self):
        entry = S.entry('checks.unstated_cap_rule')
        self.assertEqual((entry['value'], entry['register_id'], entry['status']), ('plan', None, 'PROPOSAL'))
        self.assertEqual(S.get('checks.unstated_cap_own_factor'), 1.5)

    def test_under_own_factor_the_persons_own_change_passes_every_upper_bound(self):
        own_factor = self.OWN['own_factor']
        for attribute, kind in (('lightness', 'dL'), ('warmth', 'cast'), ('chroma', 'chroma'),
                                ('contrast', 'contrast'), ('band_hue', 'hue'), ('vignette', 'vignette')):
            scale = S.scale(kind)
            for multiple in (1.0, 1.5, 3.0, 10.0, 40.0):
                own = scale['visible'] * multiple
                for tier in ('slight', 'moderate', 'strong'):
                    item = change('c', attribute, tier=tier, scope={'type': 'band', 'ref': 'green'}
                                  if attribute == 'band_hue' else None)
                    self.assertTrue(run_check(item, own, own_factor, own=own).passed, (attribute, own, tier))
        # under the plan, the same own change past the cap fails
        self.assertFalse(run_check(change('c'), 2 * CAP, S, own=2 * CAP).passed)

    def test_twice_the_persons_change_fails_under_own_factor_and_passes_under_none(self):
        own = 30.0                          # above the cap divided by the factor, so the factor sets the cap
        self.assertGreater(1.5 * own, CAP)
        twice = 2 * own
        self.assertFalse(run_check(change('c'), twice, self.OWN['own_factor'], own=own).passed)
        self.assertEqual(run_check(change('c'), twice, self.OWN['own_factor'], own=own).satisfaction, 0.0)
        self.assertTrue(run_check(change('c'), twice, self.OWN['none'], own=own).passed)
        self.assertFalse(run_check(change('c'), twice, self.OWN['plan'], own=own).passed)
        low, high, _, margin_high = check_interval(change('c'), self.OWN['own_factor'], own)
        self.assertEqual(high, 1.5 * own)
        self.assertAlmostEqual(margin_high, S.get('checks.ramp.plausible_edge_fraction') * 1.5 * own)

    def test_the_cap_never_moves_below_the_plausible_cap(self):
        self.assertEqual(check_interval(change('c'), self.OWN['own_factor'], 2.0)[1], CAP)

    def test_an_unmeasured_own_change_keeps_the_plausible_cap(self):
        self.assertEqual(check_interval(change('c'), self.OWN['own_factor'], None)[1], CAP)
        self.assertEqual(check_interval(change('c'), self.OWN['own_factor'], float('nan'))[1], CAP)

    def test_a_stated_amount_keeps_its_tier(self):
        stated = change('c', tier='moderate', amount=True)
        for rule, settings in self.OWN.items():
            self.assertEqual(check_interval(stated, settings, 50.0)[:2], (T1, T2), rule)
        strong = change('c', tier='strong', amount=True)
        self.assertEqual(check_interval(strong, self.OWN['none'], 50.0)[1], CAP)

    def test_a_scale_with_no_cap_stays_without_one(self):
        self.assertIsNone(check_interval(change('c', 'sharpness'), self.OWN['own_factor'], 5.0)[1])

    def test_the_factor_must_be_at_least_one(self):
        with self.assertRaises(SettingsError):
            S.replace({'checks.unstated_cap_own_factor': 0.8})
        with self.assertRaises(SettingsError):
            S.replace({'checks.unstated_cap_rule': 'own'})

    def test_score_parts_reads_the_own_change_from_the_parts(self):
        from .parts import RewardParts
        base = parts(specific(), measurements={'c1': 50.0}, grade=4)
        with_own = RewardParts.from_json(dict(base.to_json(), own_measurements={'c1': 45.0}))
        self.assertEqual(score_parts(with_own, S).band, 1)                     # the plan's cap: 50 fails
        self.assertEqual(score_parts(with_own, self.OWN['own_factor']).band, 2)  # 1.5 x 45 = 67.5
        self.assertEqual(score_parts(with_own, self.OWN['none']).band, 2)
        self.assertEqual(RewardParts.from_json(with_own.to_json()).own_measurements, {'c1': 45.0})

    def test_under_the_plan_scores_are_exactly_what_they_were(self):
        """Every number the formula returns is the same as with a settings document that has no cap rule."""
        import copy
        import random
        from .parts import RewardParts
        from .settings import Settings
        old = copy.deepcopy(S.document())
        del old['values']['checks']['unstated_cap_rule'], old['values']['checks']['unstated_cap_own_factor']
        before = Settings(old)
        self.assertFalse(before.has('checks.unstated_cap_rule'))
        rng = random.Random(7)
        compared = 0
        for _ in range(300):
            items = [change('c%d' % k, rng.choice(['lightness', 'warmth', 'chroma', 'contrast', 'vignette']),
                            rng.choice([-1, 1]), rng.choice(['slight', 'moderate', 'strong']),
                            amount=rng.random() < 0.3) for k in range(rng.randint(1, 4))]
            the_label = label(rng.choice(['specific', 'general']), 'plain', items)
            values = {c.id: rng.choice([None, rng.uniform(-5, 60)]) for c in items}
            own = {c.id: rng.choice([None, rng.uniform(0, 80)]) for c in items}
            p = RewardParts.from_json(dict(parts(the_label, measurements=values, grade=rng.uniform(1, 5),
                                                 gain=rng.uniform(-0.5, 0.5), d=rng.uniform(0, 5)).to_json(),
                                           own_measurements=own))
            for mode in (FULL, SIMILARITY_ONLY):
                now, then = score_parts(p, S, mode).to_json(), score_parts(p, before, mode).to_json()
                now.pop('settings_sha256'), then.pop('settings_sha256')
                self.assertEqual(now, then)
                compared += 1
        self.assertEqual(compared, 600)

if __name__ == '__main__':
    unittest.main()
