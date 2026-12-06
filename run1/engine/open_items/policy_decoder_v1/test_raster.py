import copy
import os
from pathlib import Path
import unittest
import numpy as np
import torch
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from . import QueryKey, MemoryBank, RasterObservation, observe_rasters
from .test_core import model, memory


def structural(direction='x'):
    return [{'op': 'mask', 'params': {'name': 'a', 'spec': {'kind': 'linear', 'zero': [0., 0.],
        'full': [1., 0.] if direction == 'x' else [0., 1.]}}}]


class RasterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import jpath_fast, training_renderer
        from policy_colour_v9.runtime import ColourNativeRenderer
        from policy_replace_v1.test_episode import image
        cv2.setNumThreads(1); training_renderer._ACTIVE_BUNDLE_SHA = None
        cls.renderer = ColourNativeRenderer(jpath_fast.Fast(Path(os.environ['POLICY_TEST_CFG']),
            Path(os.environ['POLICY_TEST_MODELS'])), look_catalog={})
        cls.source = image(); cls.source_sha = pixel_sha256(cls.source); cls.renderer_sha = digest(cls.renderer.identity)

    def observe(self, calls):
        return observe_rasters(self.renderer, self.source, calls, expected_renderer_sha256=self.renderer_sha)

    def test_actual_v9_registry_hashes_and_source_are_preserved(self):
        calls = structural(); before = digest(calls); observed = self.observe(calls)
        checked = observed.verify(source_sha256=self.source_sha, structural_program_sha256=before)
        context = self.renderer.prepare(self.source); _, receipt = context.render(calls)
        self.assertEqual(checked['masks'][0]['canonical_mask_sha256'], receipt['masks']['a']['canonical_mask_sha256'])
        self.assertEqual(checked['masks'][0]['runtime_receipt']['native_mask_sha256'], receipt['masks']['a']['native_mask_sha256'])
        self.assertEqual(digest(calls), before); self.assertEqual(pixel_sha256(self.source), self.source_sha)
        self.assertTrue(all(np.isfinite(checked['masks'][0]['features'])))

    def test_V_head_really_changes_with_actual_sampled_geometry_summary(self):
        decoder = model(); bank = memory(source=self.source_sha)
        query = ((QueryKey('amount', 'exposure', 0),),)
        a = self.observe(structural('x')); b = self.observe(structural('y'))
        first = decoder('V', query, bank, prefixes=((),), rasters=(a,), structural_program_sha256=(digest(structural('x')),))[0][0]
        second = decoder('V', query, bank, prefixes=((),), rasters=(b,), structural_program_sha256=(digest(structural('y')),))[0][0]
        self.assertNotEqual(a.body['masks'][0]['canonical_mask_sha256'], b.body['masks'][0]['canonical_mask_sha256'])
        self.assertGreater(float((first-second).abs().max().detach()), 1e-8)
        first.sum().backward(); self.assertGreater(float(decoder.raster_projection.weight.grad.abs().sum()), 0.)

    def test_warp_uses_actual_transformed_original_frame_for_rasters(self):
        calls = structural()+[{'op': 'warp', 'params': {'quad': [[.1, .1], [.9, .05], [.95, .95], [.05, .9]]}}]
        packet = self.observe(calls).body
        self.assertNotEqual(packet['transformed_source_sha256'], self.source_sha)
        self.assertEqual(packet['masks'][0]['runtime_receipt']['source_sha256'], packet['transformed_source_sha256'])
        self.assertEqual(packet['source_sha256'], self.source_sha)
        self.assertIsNotNone(packet['geometry_receipt'])

    def test_changed_source_prefix_or_mutated_receipt_is_refused(self):
        observed = self.observe(structural())
        with self.assertRaises(ValueError): observed.verify(source_sha256=digest('other source'), structural_program_sha256=digest(structural()))
        with self.assertRaises(ValueError): observed.verify(source_sha256=self.source_sha, structural_program_sha256=digest(structural('y')))
        public = observed.body; public['masks'][0]['features'][0] = 999.
        observed.verify(source_sha256=self.source_sha, structural_program_sha256=digest(structural()))
        observed._body['masks'][0]['features'][0] = 999.
        with self.assertRaises(ValueError): observed.verify(source_sha256=self.source_sha, structural_program_sha256=digest(structural()))

    def test_photometric_values_wrong_runtime_or_source_coercion_are_refused(self):
        with self.assertRaises(ValueError): self.observe([{'op': 'exposure', 'params': {'Exposure2012': .1}}])
        with self.assertRaises(ValueError): observe_rasters(self.renderer, self.source, structural(), expected_renderer_sha256='f'*64)
        with self.assertRaises(ValueError): observe_rasters(self.renderer, self.source.astype(np.float64), structural(), expected_renderer_sha256=self.renderer_sha)
        with self.assertRaises(ValueError): RasterObservation({})

    def test_empty_and_zero_area_masks_are_finite_without_invented_geometry(self):
        self.assertEqual(self.observe([]).body['masks'], [])
        calls = structural(); calls[0]['params']['spec']['full'] = [0., 0.]
        observed = self.observe(calls); values = observed.body['masks'][0]['features']
        self.assertTrue(all(np.isfinite(values))); self.assertEqual(values, [0.]*len(values))

    def test_V_local_target_without_an_actual_raster_is_refused(self):
        with self.assertRaises(ValueError): model()('V', ((QueryKey('amount', 'exposure', 0),),),
            memory(source=self.source_sha), prefixes=((),), rasters=(self.observe([]),), structural_program_sha256=(digest([]),))
