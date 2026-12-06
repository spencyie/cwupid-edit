"""Focused original-edit SFT regression checks, using synthetic source pixels."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
from action_units_v2 import digest
from . import adapter as a
from .original_edits import compile_original
from .test_adapter import fixture_source, renderer
from policy_tools_v4 import export_contract
from training_executor import build_original_policy_candidate, verify_policy_candidate


class OriginalEditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix='synthetic-original-edits-')
        cls.root = Path(cls.temp.name)
        cls.original = [{'op': 'exposure', 'params': {'Exposure2012': 1}},
                        {'op': 'contrast', 'params': {'Contrast2012': 17}},
                        {'op': 'dehaze', 'params': {'Dehaze': 80}},
                        {'op': 'clarity', 'params': {'Clarity2012': -15}}]
        selection, cls.pair, cls.stage, seal = fixture_source(cls.root/'source', original_actions=cls.original)
        cls.sources = a.SourceSet(selection, a.sources.sha_file(selection), scope_seal=seal)
        cls.renderer = renderer(cls.sources, 'v8'); cls.contract = export_contract(cls.renderer)
        cls.destination = cls.root/'candidate'
        with patch('training_relabel.fit', side_effect=AssertionError('SFT must never fit original edits')):
            cls.built = build_original_policy_candidate(cls.sources, cls.pair, cls.renderer,
                                                       cls.destination, contract=cls.contract)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_original_values_and_real_shared_replay_without_fitting(self):
        row = a.read(self.stage/'native_candidate_row.json')
        self.assertEqual(row['label']['action'], self.original)
        loaded = a.load_candidate(self.sources, self.pair, self.renderer, self.destination)
        by_op = {c['op']: c['params'] for c in loaded['model_target']}
        self.assertEqual(by_op['exposure']['Exposure2012'], 1)
        self.assertEqual(by_op['contrast']['Contrast2012'], 17)
        self.assertEqual(by_op['dehaze']['amount'], .8)
        self.assertEqual(by_op['clarity']['amount'], -.15)
        self.assertFalse((self.destination/'fit.json').exists())
        proof = a.read(self.destination/'original_edits.json')
        self.assertIs(proof['optimization_performed'], False)
        self.assertIs(proof['target_pixels_used_for_action_selection'], False)
        verification = verify_policy_candidate(self.sources, self.pair, self.renderer,
                                               self.destination, contract=self.contract)
        self.assertEqual(verification['candidate_sha256'], self.built['candidate']['candidate_sha256'])

    def test_rehashed_replacement_actions_cannot_become_original_supervision(self):
        path = self.destination/'candidate.json'; original = path.read_bytes()
        record = a.read(path); record['calls'][0]['params']['Exposure2012'] = .7
        record['episode'][0]['calls'] = copy.deepcopy(record['calls'])
        record['program_sha256'] = digest(record['calls']); record['episode_sha256'] = digest(record['episode'])
        record.pop('candidate_sha256'); record['candidate_sha256'] = digest(record); a.write(path, record)
        try:
            with self.assertRaisesRegex(ValueError, 'original source edits'):
                a.load_candidate(self.sources, self.pair, self.renderer, self.destination)
        finally: path.write_bytes(original)

    def test_unsupported_originals_and_unsafe_curves_are_withheld_without_rewrite(self):
        row = a.read(self.stage/'native_candidate_row.json')
        for program in [[{'op': 'local', 'params': {'elements': {'PaintBasedCorrections': 1}}}],
                        [{'op': 'curves', 'params': {'curves': {'ToneCurvePV2012': [[0, 0], [128, 220], [255, 100]]}}}]]:
            altered = copy.deepcopy(row); altered['label']['action'] = program; saved = copy.deepcopy(altered)
            with self.assertRaises(ValueError): compile_original(altered, self.renderer)
            self.assertEqual(altered, saved)

    def test_fitted_program_cannot_receive_a_training_release(self):
        fitted = copy.deepcopy(self.built['candidate']); fitted['schema'] = a.SCHEMA
        with self.assertRaisesRegex(ValueError, 'SFT requires original human edits'):
            a._release({'candidate': fitted}, self.sources, {}, {})


if __name__ == '__main__': unittest.main()
