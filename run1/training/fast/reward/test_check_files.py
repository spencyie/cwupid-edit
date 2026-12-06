"""CPU test of the reward check on a folder of files (proposal section 4.2). Synthetic photos only.

Run: python -m unittest training.fast.reward.test_check_files
"""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import check_files
from .test_support import DEFAULT as S

CIEDE_ONLY = {'similarity.metric_weight': {'ciede2000': 1.0, 'flip': 0.0, 'lpips': 0.0}}


def picture(height=300, width=400, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    base = np.stack([.3 + .45 * x / width, .25 + .5 * y / height, .5 - .2 * x / width], -1)
    return np.clip(base + .02 * rng.standard_normal(base.shape).astype(np.float32), 0, 1).astype(np.float32)


def write_jpeg(path, image):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.round(image[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 97])


def write_png(path, image):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def build(root: Path, role='specific', style='plain', pair_id='fam:remix:x:1', seed=0):
    """One pair whose person made the photo 25% darker; a request that asks for darker."""
    before = picture(seed=seed)
    final = np.clip(before * 0.75, 0, 1)
    write_jpeg(root / 'sources' / ('b%d.jpg' % seed), before)
    write_jpeg(root / 'finals' / ('f%d.jpg' % seed), final)
    facts = [{'id': 'N1', 'scope': {'type': 'whole'}, 'attribute': 'lightness', 'direction': -1, 'tier': 'strong',
              'weight': 3}]
    row = {'pair_id': pair_id, 'before_sha256': 'b%d' % seed, 'final_sha256': 'f%d' % seed, 'edit_facts': facts,
           'notes': [{'n': 1, 'facts': ['N1']}],
           'visit': {'role': role, 'wording_style': style, 'source': 'luna', 'slot': 'D', 'request': 'darker please',
                     'measured_facts': ['N1'] if style in ('plain', 'vision') else []}}
    small = lambda image: check_files.FactMeter().shrink_to(image, (384, 512))
    folder = root / 'results' / pair_id.replace(':', '__')
    write_png(folder / 'most_likely.png', small(np.clip(before * 0.82, 0, 1)))
    write_png(folder / 'most_likely_half.png', small(np.clip(before * 0.91, 0, 1)))
    write_png(folder / 'own_half.png', small(np.clip(before * 0.875, 0, 1)))
    write_png(folder / 'draw_0.png', small(np.clip(before * 1.15, 0, 1)))      # went the wrong way
    write_png(folder / 'draw_1.png', small(np.clip(before * 0.78, 0, 1)))
    (folder / 'draw_2.invalid').write_text('')
    (folder / 'scores.json').write_text(json.dumps({
        'untouched': {'quality': {'aesthetic_appeal': 0.0, 'para_look': 0.0}},
        'own_edit': {'judge_grade': 5, 'quality': {'aesthetic_appeal': 0.2, 'para_look': 0.1}},
        'do_nothing': {'judge_grade': 1, 'quality': {'aesthetic_appeal': 0.0, 'para_look': 0.0}},
        'most_likely': {'judge_grade': 4, 'quality': {'aesthetic_appeal': 0.15, 'para_look': 0.1}},
        'most_likely_half': {'judge_grade': 3, 'quality': {'aesthetic_appeal': 0.1, 'para_look': 0.05}},
        'own_half': {'judge_grade': 3, 'quality': {'aesthetic_appeal': 0.1, 'para_look': 0.05}},
        'draw_0': {'judge_grade': 1, 'quality': {'aesthetic_appeal': 0.1, 'para_look': 0.0}},
        'draw_1': {'judge_grade': 4, 'quality': {'aesthetic_appeal': 0.12, 'para_look': 0.08}}}))
    return row


class Folder(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.overrides = self.root / 'overrides.json'
        self.overrides.write_text(json.dumps(CIEDE_ONLY))

    def tearDown(self):
        self._tmp.cleanup()

    def write_pairs(self, rows):
        (self.root / 'pairs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def run_tool(self, *extra):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(check_files.main(['--root', str(self.root), '--overrides', str(self.overrides), *extra]), 0)
        return json.loads((self.root / 'check_report.json').read_text()), printed.getvalue()

    def test_the_table_from_files(self):
        self.write_pairs([build(self.root), build(self.root, 'general', 'plain', 'fam:remix:y:1', seed=1)])
        report, text = self.run_tool('--no-blends')
        rows = {(r['role'], r['wording_style']): r for r in report['rows']}
        everything = rows[('all', 'all')]
        self.assertEqual(everything['pairs'], 2)
        self.assertEqual(everything['own_edit_first']['rate'], 1.0)
        self.assertEqual(everything['do_nothing_above_own']['count'], 0)
        self.assertEqual(everything['any_shrunken_above_own']['count'], 0)
        self.assertEqual(everything['own_edit_passes_all_critical_checks']['rate'], 1.0)
        self.assertEqual(everything['mean_U_draw']['of'], 2)
        self.assertIn('own first', text)
        compared = everything['critical_rule_comparison']
        self.assertEqual(compared['own_edit']['per_note_whole_first']['rate'], 1.0)
        self.assertEqual(compared['own_half']['per_fact']['of'], 2)
        self.assertIn('per_note_largest', text)
        self.assertEqual(report['unresolved_parts'], {})

    def test_the_log_holds_every_candidate_with_its_raw_parts(self):
        self.write_pairs([build(self.root)])
        self.run_tool('--no-blends')
        with gzip.open(self.root / 'check_log.jsonl.gz', 'rt') as handle:
            lines = [json.loads(line) for line in handle]
        by_file = {line['raw']['extra']['candidate_file']: line for line in lines}
        self.assertEqual(len(lines), 8)            # 6 files + do-nothing + own edit
        own = by_file['the Lightroom final']
        self.assertEqual(own['raw']['candidate'], 'own_edit')
        self.assertAlmostEqual(own['raw']['distances']['ciede2000'], 0.0, places=6)
        self.assertGreater(own['raw']['measurements']['N1'], 5.0)            # it got darker
        # measure_final_box never enlarges: a 300 x 400 photo is measured at 300 x 400 (real photos are larger)
        self.assertEqual(own['raw']['extra']['shape'], [300, 400])
        nothing = by_file['the untouched photo']
        self.assertAlmostEqual(nothing['raw']['measurements']['N1'], 0.0, places=3)
        self.assertEqual(nothing['scored']['band'], 1)
        self.assertLess(by_file['draw_0.png']['raw']['measurements']['N1'], 0)   # the wrong way
        self.assertEqual(by_file['draw_2.invalid']['scored']['U'], 0.0)
        self.assertEqual(by_file['most_likely.png']['raw']['judge_grade'], 4.0)

    def test_without_scores_the_missing_parts_are_counted(self):
        self.write_pairs([build(self.root)])
        (self.root / 'results' / 'fam__remix__x__1' / 'scores.json').unlink()
        report, text = self.run_tool()
        self.assertGreater(report['unresolved_parts'].get('quality', 0), 0)
        self.assertGreater(report['unresolved_parts'].get('judge', 0), 0)
        self.assertIn('not measured or not given', text)

    def test_similarity_only(self):
        self.write_pairs([build(self.root)])
        report, _ = self.run_tool('--mode', 'similarity_only')
        self.assertEqual(report['mode'], 'similarity_only')
        self.assertEqual({(r['role'], r['wording_style']): r for r in report['rows']}[('all', 'all')]
                         ['own_edit_first']['rate'], 1.0)

    def test_the_label_measurement_gap_is_reported(self):
        row = build(self.root)
        row['measured_whole'] = {'dL': -1.0}       # deliberately wrong: the gap must show it
        self.write_pairs([row])
        report, text = self.run_tool()
        self.assertGreater(report['label_measurement_gap']['max'], 3.0)
        self.assertIn('largest gap', text)

    def test_the_unstated_cap_rules_side_by_side(self):
        """A person's edit darker than the plausible cap allows: it fails its own check under the plan and
        passes under own_factor and none; the log carries the person's own change on every candidate."""
        row = build(self.root)
        before = picture(seed=0)
        write_jpeg(self.root / 'finals' / 'f0.jpg', np.clip(before * 0.25 - 0.05, 0, 1))
        self.write_pairs([row])
        report, text = self.run_tool()
        rates = {(r['role'], r['wording_style']): r for r in report['rows']}[('all', 'all')]['cap_rule_comparison']
        self.assertEqual(rates['plan']['own_edit_passes_all_critical_checks']['rate'], 0.0)
        self.assertEqual(rates['own_factor']['own_edit_passes_all_critical_checks']['rate'], 1.0)
        self.assertEqual(rates['none']['own_edit_passes_all_critical_checks']['rate'], 1.0)
        self.assertEqual(report['unstated_cap_rule'], 'plan')
        self.assertIn('Upper cap of a check whose request states no amount', text)
        with gzip.open(self.root / 'check_log.jsonl.gz', 'rt') as handle:
            lines = [json.loads(line) for line in handle]
        own = [line['raw']['own_measurements']['N1'] for line in lines if line['raw']['status'] == 'valid']
        self.assertEqual(len(set(own)), 1)
        self.assertGreater(own[0], S.scale('dL')['plausible'])

    def lines(self):
        with gzip.open(self.root / 'check_log.jsonl.gz', 'rt') as handle:
            return {line['raw']['candidate']: line for line in (json.loads(l) for l in handle)
                    if line['raw']['candidate'] != 'draw'}

    def test_blends_are_made_for_missing_candidates_and_marked(self):
        row = build(self.root)
        folder = self.root / 'results' / 'fam__remix__x__1'
        (folder / 'most_likely_half.png').unlink()
        self.write_pairs([row])
        report, text = self.run_tool()
        lines = self.lines()
        own = lines['own_edit']['raw']['measurements']['N1']
        for name, factor in (('own_quarter', 0.25), ('own_overdone', 1.5)):
            raw = lines[name]['raw']
            self.assertEqual(raw['extra']['blend']['toward'], 'the Lightroom final')
            self.assertEqual(raw['extra']['blend']['factor'], factor)
            self.assertIn('blend toward the Lightroom final', raw['extra']['candidate_file'])
            self.assertTrue((folder / 'blends' / (name + '.png')).exists())
            # lightness moves linearly in CIELAB, so the blend carries that share of the person's change
            self.assertAlmostEqual(raw['measurements']['N1'] / own, factor, delta=0.08)
        for name in ('most_likely_quarter', 'most_likely_half'):
            self.assertEqual(lines[name]['raw']['extra']['blend']['toward'], 'the most likely edit')
        self.assertIsNone(lines['own_half']['raw']['extra'].get('blend'))       # a supplied render wins
        self.assertEqual(lines['own_half']['raw']['extra']['candidate_file'], 'own_half.png')
        sources = report['candidate_sources']
        self.assertEqual(sources['own_quarter'], {'blend': 1})
        self.assertEqual(sources['own_half'], {'supplied': 1})
        self.assertEqual(sources['own_edit'], {'default': 1})
        self.assertEqual(report['missing_scores_by_candidate']['own_quarter/quality'], 1)
        everything = {(r['role'], r['wording_style']): r for r in report['rows']}[('all', 'all')]
        self.assertEqual(everything['own_quarter_is_blend']['rate'], 1.0)
        self.assertEqual(everything['own_half_is_blend']['rate'], 0.0)
        self.assertIn('candidates by origin', text)

    def test_blends_go_toward_a_supplied_own_edit_render(self):
        row = build(self.root)
        folder = self.root / 'results' / 'fam__remix__x__1'
        own_render = check_files.FactMeter().shrink_to(np.clip(picture(seed=0) * 0.6, 0, 1), (300, 400))
        write_png(folder / 'own_edit.png', own_render)
        self.write_pairs([row])
        self.run_tool()
        lines = self.lines()
        self.assertEqual(lines['own_quarter']['raw']['extra']['blend']['toward'], 'the supplied own_edit render')
        own = lines['own_edit']['raw']['measurements']['N1']
        self.assertAlmostEqual(lines['own_quarter']['raw']['measurements']['N1'] / own, 0.25, delta=0.08)

    def test_no_most_likely_blends_without_a_most_likely_edit(self):
        row = build(self.root)
        folder = self.root / 'results' / 'fam__remix__x__1'
        for name in ('most_likely.png', 'most_likely_half.png'):
            (folder / name).unlink()
        self.write_pairs([row])
        self.run_tool()
        lines = self.lines()
        self.assertNotIn('most_likely_quarter', lines)
        self.assertNotIn('most_likely_half', lines)

    def test_blends_can_be_turned_off_and_scored_like_any_candidate(self):
        self.write_pairs([build(self.root)])
        self.run_tool('--no-blends')
        self.assertNotIn('own_quarter', self.lines())
        scores_path = self.root / 'results' / 'fam__remix__x__1' / 'scores.json'
        scores = json.loads(scores_path.read_text())
        scores['own_quarter'] = {'judge_grade': 2.5, 'quality': {'aesthetic_appeal': 0.05, 'para_look': 0.02}}
        scores_path.write_text(json.dumps(scores))
        self.run_tool()
        self.assertEqual(self.lines()['own_quarter']['raw']['judge_grade'], 2.5)

    def test_an_overdone_edit_is_ranked_separately_under_each_cap_rule(self):
        row = build(self.root)
        folder = self.root / 'results' / 'fam__remix__x__1'
        overdone = check_files.FactMeter().shrink_to(np.clip(picture(seed=0) * 0.62, 0, 1), (300, 400))
        write_png(folder / 'own_overdone.png', overdone)
        scores = json.loads((folder / 'scores.json').read_text())
        scores['own_overdone'] = {'judge_grade': 5, 'quality': {'aesthetic_appeal': 0.25, 'para_look': 0.15}}
        (folder / 'scores.json').write_text(json.dumps(scores))
        self.write_pairs([row])
        report, text = self.run_tool()
        self.assertEqual(self.lines()['own_overdone']['raw']['extra']['candidate_file'], 'own_overdone.png')
        everything = {(r['role'], r['wording_style']): r for r in report['rows']}[('all', 'all')]
        self.assertIn('own_overdone_above_own', everything)
        for rule in ('plan', 'none', 'own_factor'):
            self.assertIn('own_overdone_above_own', everything['cap_rule_comparison'][rule])
        self.assertEqual(everything['own_edit_first']['rate'], 1.0)      # the overdone edit is not a competitor
        self.assertIn('overdone above own', text)

    def test_an_unknown_candidate_file_is_refused(self):
        self.write_pairs([build(self.root)])
        write_png(self.root / 'results' / 'fam__remix__x__1' / 'best_guess.png', picture(10, 10))
        with self.assertRaises(ValueError):
            self.run_tool()

    def test_a_requested_distance_that_is_not_installed_is_refused(self):
        self.write_pairs([build(self.root)])
        self.overrides.write_text('{}')
        from unittest import mock
        with mock.patch.object(check_files, 'missing_packages', return_value={'flip': ['flip_evaluator']}):
            with self.assertRaises(RuntimeError):
                self.run_tool()


if __name__ == '__main__':
    unittest.main()
