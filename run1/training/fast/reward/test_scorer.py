"""CPU tests of the trainer's entry point and of re-scoring a log, with stand-ins for every model.

Images are plain words here ('untouched', 'final', 'draw1'): the scorer only
passes them through to the adapters.
"""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

from . import rescore
from .formula import FULL, SIMILARITY_ONLY, score_parts
from .interfaces import FakeEffects, FakeJudge, FakeMetrics, FakeQuality
from .parts import parts_from_record
from .scorer import MissingEvidence, RewardScorer
from .settings import DEFAULT_PATH
from .test_support import DEFAULT as S, change, distances_at, label, open_label, quality_at

PASS = 10.0      # a lightness change, in L* units, inside "visible and plausible" under the default settings


def adapters():
    metrics = FakeMetrics({('untouched', 'final'): distances_at(2.0), ('draw1', 'final'): distances_at(0.5),
                           ('draw2', 'final'): distances_at(1.5)})
    effects = FakeEffects({'draw1': {'c1': PASS}, 'draw2': {'c1': 0.0}},
                          whole={'draw1': {'dL': PASS}, 'draw2': {'dL': 0.0}})
    quality = FakeQuality({'untouched': quality_at(0.0)[0], 'draw1': quality_at(0.2)[0], 'draw2': quality_at(0.0)[0]})
    judge = FakeJudge({'draw1': 4.5, 'draw2': 1.5})
    return metrics, effects, quality, judge


def scorer(mode=FULL, settings=S, collect='needed', **overrides):
    metrics, effects, quality, judge = adapters()
    given = dict(metrics=metrics, effects=effects, quality=quality, judge=judge)
    given.update(overrides)
    return RewardScorer(settings, mode=mode, collect=collect, **given)


SPECIFIC = label('specific', 'plain', (change('c1'),))


class EntryPoint(unittest.TestCase):
    def test_full_mode_scores_a_result_from_the_adapters(self):
        s = scorer()
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
        raw, result = s.score(pair, status='complete', result='draw1')
        self.assertEqual(result.band, 2)
        self.assertEqual(raw.measurements, {'c1': PASS})
        self.assertEqual(raw.judge_grade, 4.5)
        self.assertAlmostEqual(result.parts['D'], 0.5)
        self.assertAlmostEqual(result.parts['D_untouched'], 2.0)
        self.assertAlmostEqual(result.parts['quality_gain'], 0.2)
        self.assertEqual(result.utility, score_parts(raw, S, FULL).utility)
        self.assertEqual(s.utility(pair, status='complete', result='draw1'), result.utility)

    def test_a_result_that_did_not_do_it_lands_in_the_lower_band(self):
        s = scorer()
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
        _, result = s.score(pair, status='complete', result='draw2')
        self.assertEqual(result.band, 1)
        self.assertEqual(result.parts['gate1'], 0.0)

    def test_the_untouched_photo_is_measured_once_per_pair(self):
        s = scorer()
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
        self.assertEqual((s.metrics.calls, s.quality.calls), (1, 1))
        for image in ('draw1', 'draw2', 'draw1', 'draw2'):
            s.score(pair, status='complete', result=image)
        self.assertEqual((s.metrics.calls, s.quality.calls, s.judge.calls, s.effects.calls), (5, 5, 4, 4))

    def test_an_invalid_result_is_not_measured(self):
        s = scorer()
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
        before = (s.metrics.calls, s.effects.calls, s.quality.calls, s.judge.calls)
        for status in ('invalid', 'stopped'):
            raw, result = s.score(pair, status=status)
            self.assertEqual(result.utility, 0.0)
            self.assertIsNone(raw.distances)
        self.assertEqual((s.metrics.calls, s.effects.calls, s.quality.calls, s.judge.calls), before)

    def test_a_valid_result_needs_its_image(self):
        s = scorer()
        with self.assertRaises(ValueError):
            s.score(s.prepare_pair(SPECIFIC, 'untouched', 'final'), status='complete')

    def test_similarity_only_asks_only_for_distances(self):
        s = scorer(SIMILARITY_ONLY)
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
        raw, result = s.score(pair, status='complete', result='draw1')
        self.assertEqual((s.effects.calls, s.quality.calls, s.judge.calls), (0, 0, 0))
        self.assertIsNone(raw.judge_grade)
        self.assertEqual(result.unresolved, ())
        bare = RewardScorer(S, mode=SIMILARITY_ONLY, metrics=adapters()[0])
        self.assertEqual(bare.utility(bare.prepare_pair(SPECIFIC, 'untouched', 'final'), status='complete',
                                      result='draw1'), result.utility)

    def test_collect_all_measures_everything_so_the_log_can_be_rescored_in_full(self):
        s = scorer(SIMILARITY_ONLY, collect='all')
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
        raw, result = s.score(pair, status='complete', result='draw1')
        self.assertEqual((s.effects.calls > 0, s.quality.calls, s.judge.calls), (True, 2, 1))
        full = scorer()
        _, wanted = full.score(full.prepare_pair(SPECIFIC, 'untouched', 'final'), status='complete', result='draw1')
        self.assertEqual(score_parts(raw, S, FULL).utility, wanted.utility)
        self.assertNotEqual(result.utility, wanted.utility)

    def test_full_mode_refuses_to_run_without_a_part_it_needs(self):
        for missing in ('judge', 'quality', 'effects'):
            s = scorer(**{missing: None})
            with self.assertRaises(MissingEvidence, msg=missing):
                pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
                s.score(pair, status='complete', result='draw1')

    def test_a_part_the_role_does_not_use_is_not_demanded(self):
        s = scorer(judge=None, effects=None)                 # an open request has no check and no judge
        pair = s.prepare_pair(open_label(), 'untouched', 'final')
        _, result = s.score(pair, status='complete', result='draw1')
        self.assertEqual(result.unresolved, ())

    def test_values_handed_in_are_used_and_the_adapter_is_not_asked(self):
        s = scorer(judge=None, quality=None)
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final', quality_untouched=quality_at(0.0)[0])
        raw, result = s.score(pair, status='complete', result='draw1', judge_grade=4.5,
                              quality_result=quality_at(0.2)[0])
        full = scorer()
        _, wanted = full.score(full.prepare_pair(SPECIFIC, 'untouched', 'final'), status='complete', result='draw1')
        self.assertEqual(result.utility, wanted.utility)

    def test_an_adapter_that_could_not_measure_is_unresolved_not_an_error(self):
        s = scorer(judge=FakeJudge({}))
        pair = s.prepare_pair(SPECIFIC, 'untouched', 'final')
        _, result = s.score(pair, status='complete', result='draw1')
        self.assertIn('judge', result.unresolved)

    def test_the_judge_sees_the_request_and_never_the_comparison_image(self):
        seen = []
        judge = FakeJudge(lambda untouched, result, request: seen.append((untouched, result, request)) or 4.0)
        s = scorer(judge=judge)
        s.score(s.prepare_pair(SPECIFIC, 'untouched', 'final'), status='complete', result='draw1')
        self.assertEqual(seen, [('untouched', 'draw1', SPECIFIC.request)])

    def test_rule_b_asks_for_the_size_of_the_visible_change(self):
        on = S.replace({'nothing_named_rules.min_visible_change.enabled': True})
        s = scorer(settings=on)
        pair = s.prepare_pair(open_label(), 'untouched', 'final')
        raw, changed = s.score(pair, status='complete', result='draw1')
        _, unchanged = s.score(pair, status='complete', result='draw2')
        self.assertEqual(raw.whole_change, {'dL': PASS})
        self.assertEqual((changed.band, unchanged.band), (2, 1))

    def test_an_unknown_mode_or_status_is_refused(self):
        with self.assertRaises(ValueError):
            scorer('everything')
        s = scorer()
        with self.assertRaises(ValueError):
            s.score(s.prepare_pair(SPECIFIC, 'untouched', 'final'), status='held', result='draw1')


class LogAndRescore(unittest.TestCase):
    def lines(self, settings=S):
        s = scorer(settings=settings)
        out = []
        for the_label in (SPECIFIC, open_label(pair_id='pair-2')):
            pair = s.prepare_pair(the_label, 'untouched', 'final')
            for image, status in (('draw1', 'complete'), ('draw2', 'complete'), (None, 'invalid')):
                out.append(s.log_line(*s.score(pair, status=status, result=image, extra={'update': 7})))
        return out

    def test_a_log_line_holds_every_raw_part_and_every_scored_part(self):
        record = json.loads(self.lines()[0])
        self.assertEqual(sorted(record), ['raw', 'schema', 'scored'])
        raw, scored = record['raw'], record['scored']
        self.assertEqual(sorted(raw['distances']), ['ciede2000', 'flip', 'lpips'])
        self.assertEqual(raw['measurements'], {'c1': PASS})
        self.assertEqual(raw['judge_grade'], 4.5)
        self.assertEqual(raw['extra'], {'update': 7})
        self.assertEqual(raw['label']['role'], 'specific')
        for name in ('U', 'c', 'u', 'band', 'checks', 'unresolved', 'settings_sha256', 'mode'):
            self.assertIn(name, scored)
        for name in ('D', 'F', 'E', 'gate1', 'gate2', 'Q', 'Q_paid', 'J', 'quality_gain', 'pinning', 'v'):
            self.assertIn(name, scored['parts'])
        self.assertEqual(scored['checks'][0]['value'], PASS)

    def test_scoring_a_log_again_under_the_same_settings_changes_nothing(self):
        records = [json.loads(line) for line in self.lines()]
        again = list(rescore.rescore_records(records, S, FULL))
        self.assertEqual([r['scored']['U'] for r in again], [r['scored']['U'] for r in records])
        self.assertEqual(rescore.summary(again)['changed'], 0)

    def test_a_log_rescored_under_other_settings_equals_scoring_with_them_from_the_start(self):
        # Proposal 4.10: weights can be changed and re-scored without rerunning anything.
        other = S.replace({'judge.weight.specific': 0.2, 'gate2.loose_midpoint': 1.0, 'quality.full_gain': 0.1,
                           'nothing_named_rules.closer_than_untouched.enabled': True})
        records = [json.loads(line) for line in self.lines()]
        again = list(rescore.rescore_records(records, other, FULL))
        fresh = [json.loads(line) for line in self.lines(other)]
        self.assertEqual([r['scored']['U'] for r in again], [r['scored']['U'] for r in fresh])
        self.assertGreater(rescore.summary(again)['changed'], 0)
        self.assertEqual({r['scored']['settings_sha256'] for r in again}, {other.sha256})
        self.assertEqual(again[0]['scored_before'], records[0]['scored'])

    def test_rescoring_never_touches_an_adapter(self):
        records = [json.loads(line) for line in self.lines()]
        parts = [parts_from_record(record) for record in records]
        self.assertEqual(len(parts), 6)       # built from the log alone; no scorer and no adapter exists here

    def test_the_tool_reads_and_writes_plain_and_gzip_logs(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'log.jsonl').write_text('\n'.join(self.lines()) + '\n', encoding='utf-8')
            document = json.loads(DEFAULT_PATH.read_text(encoding='utf-8'))
            document['values']['weights']['specific']['similarity']['value'] = {'at_pinning_0': 0.6, 'at_pinning_1': 0.6}
            (folder / 'other.json').write_text(json.dumps(document), encoding='utf-8')
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                code = rescore.main(['--log', str(folder / 'log.jsonl'), '--settings', str(folder / 'other.json'),
                                     '--out', str(folder / 'out.jsonl.gz')])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(printed.getvalue())['results'], 6)
            with gzip.open(folder / 'out.jsonl.gz', 'rt', encoding='utf-8') as handle:
                out = [json.loads(line) for line in handle]
            self.assertEqual(len(out), 6)
            self.assertNotEqual(out[0]['scored']['U'], out[0]['scored_before']['U'])
            self.assertEqual(list(rescore.read_log(folder / 'out.jsonl.gz'))[5]['scored']['U'], 0.0)

    def test_a_line_that_is_not_a_reward_log_is_refused(self):
        with self.assertRaises(ValueError):
            parts_from_record({'schema': 'something-else/1', 'raw': {}})


if __name__ == '__main__':
    unittest.main()
