import copy
import json
from pathlib import Path
import unittest
import cv2
import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder, frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_layout_v1 import SchemaLayout
import training_renderer
from .controller import OPERATIONS, _fields, numeric_config, project_original, run_numeric


class NumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_optimized = cv2.useOptimized()
        cls.previous_bundle = training_renderer._ACTIVE_BUNDLE_SHA
        cv2.setUseOptimized(False)
        fixtures.RasterTests.setUpClass()
        e = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema = json.loads((e/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']

    @classmethod
    def tearDownClass(cls):
        cv2.setUseOptimized(cls.previous_optimized)
        training_renderer._ACTIVE_BUNDLE_SHA = cls.previous_bundle

    def actor(self):
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(3121)
            return SharedDecoder(numeric_config(self.schema, memory_width=12, memory_layers=(0, 2), width=16,
                layers=2, attention_heads=4, feedforward_width=64)).double().eval()

    def run_profile(self, actor, *, reference=False, **kwargs):
        return run_numeric(actor, memory(role='reference' if reference else 'editor', source=fixtures.RasterTests.source_sha),
            fixtures.RasterTests.renderer, fixtures.RasterTests.source, self.schema,
            max_fingerprint_bytes=2**24, **kwargs)

    def defaults(self):
        return [{'op': op, 'params': dict(_fields(self.schema)[2][op])} for op in reversed(OPERATIONS)]

    def test_all_fifteen_operations_and_forty_seven_values_use_two_shared_passes(self):
        actor = self.actor(); original = self.defaults(); before = digest(original); seen = []
        hook = actor.register_forward_hook(lambda m, args, out: seen.append(args[0]))
        try: actual = self.run_profile(actor, teacher_calls=original)
        finally: hook.remove()
        replay = self.run_profile(frozen_reference(actor), reference=True, replay=actual)
        self.assertEqual(seen, ['S', 'V']); self.assertEqual(len(actual['program']), 15)
        # Seven singleton field sets are forced and unscored:15 presence
        # events plus eight genuinely stochastic joint-field-set events.
        self.assertEqual(actual['scores']['stage_event_counts'], {'S': 23, 'V': 47})
        self.assertEqual(actual['trace'], replay['trace']); self.assertEqual(actual['plan_receipt'], replay['plan_receipt'])
        torch.testing.assert_close(actual['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], atol=1e-12, rtol=1e-12)
        self.assertEqual(digest(actual['restored_original_calls']), before); self.assertEqual(digest(original), before)
        output, _ = fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(actual['program'])
        neutral, _ = fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render([])
        np.testing.assert_array_equal(output, neutral)
        NumericTests.all_report = {'operations': 15, 'selected_scalar_values': 47, 'neural_passes': 2,
            'stage_event_counts': actual['scores']['stage_event_counts'], 'all_actual_defaults_render_neutral': True,
            'restored_original_exact': True}

    def test_nonzero_defaults_have_actual_native_values_and_one_atom_each(self):
        _, _, native = _fields(self.schema); actor = self.actor()
        for op, field, expected in [('grade', 'ColorGradeBlending', 50), ('nr_luminance', 'LuminanceNoiseReductionDetail', 50),
                ('nr_colour', 'ColorNoiseReductionSmoothness', 50), ('sharpen', 'SharpenRadius', 1),
                ('sharpen', 'SharpenDetail', 25), ('vignette', 'PostCropVignetteMidpoint', 50),
                ('vignette', 'PostCropVignetteFeather', 50)]:
            self.assertEqual(native[op][field], expected)
            spec = next(h for h in actor.config.heads if h.name == field)
            self.assertEqual(spec.defaults, (expected,))
            actual = self.run_profile(actor, teacher_calls=[{'op': op, 'params': {field: expected}}])
            self.assertEqual(actual['scores']['stage_event_counts'], {'S': 16, 'V': 1})
            self.assertTrue(torch.isfinite(actual['scores']['whole_log_prob']))

    def test_largest_joint_field_head_keeps_all_nonempty_grade_subsets(self):
        actor = self.actor(); layout = SchemaLayout(self.schema)
        head = next(h for h in actor.config.heads if h.name == 'grade_fields')
        self.assertEqual(len(head.values), 16383); self.assertEqual(len(set(head.values)), 16383)
        self.assertEqual(set(head.values), {layout.subsets['grade'].decode(i) for i in range(16383)})
        self.assertEqual(max(len(x) for x in head.values), 14)
        # A single joint categorical, retaining arbitrary field interactions;
        # the full24-field HSL head remains outside this explicit profile.
        self.assertEqual(head.kind, 'categorical')
        self.assertFalse(any(op.name == 'hsl' for op in actor.config.operations))

    def test_absence_and_omission_do_not_create_forced_value_scores(self):
        actor = self.actor(); empty = self.run_profile(actor, teacher_calls=[])
        self.assertEqual(empty['program'], []); self.assertEqual(empty['neural_passes'], 1)
        self.assertEqual(empty['scores']['stage_event_counts'], {'S': 15})
        original = [{'op': 'sharpen', 'params': {'Sharpness': 0}}]
        actual = self.run_profile(actor, teacher_calls=original)
        self.assertEqual(actual['program'], original); self.assertEqual(actual['scores']['stage_event_counts']['V'], 1)
        self.assertEqual(digest(actual['restored_original_calls']), digest(original))

    def test_complete_original_number_types_order_and_signed_zero_restore(self):
        original = [{'op': 'vignette', 'params': {'PostCropVignetteAmount': -.0}},
            {'op': 'grade', 'params': {'ColorGradeBlending': 50.0}},
            {'op': 'calibration', 'params': {'RedHue': -7, 'ShadowTint': 2.5}}]
        actual = self.run_profile(self.actor(), teacher_calls=original)
        self.assertEqual(digest(actual['restored_original_calls']), digest(original))
        self.assertEqual(actual['restored_original_calls'][0]['params']['PostCropVignetteAmount'].hex(), (-.0).hex())

    def test_unsupported_originals_reject_whole_before_neural_work(self):
        actor = self.actor(); seen = []; hook = actor.register_forward_hook(lambda *args: seen.append(1))
        try:
            for calls in [[{'op': 'hsl', 'params': {'HueAdjustmentRed': 0}}],
                    [{'op': 'grain', 'params': {'GrainSeed': 0}}],
                    [{'op': 'curves', 'params': {'ParametricDarks': 1}}],
                    [{'op': 'exposure', 'params': {'Exposure2012': 0, 'target': 'global'}}]]:
                with self.assertRaises(ValueError): self.run_profile(actor, teacher_calls=calls)
        finally: hook.remove()
        self.assertEqual(seen, [])

    def test_unused_heads_have_no_derivative_and_no_parameter_updates(self):
        actor = self.actor(); before = actor.fingerprint(max_tensor_bytes=2**24)
        actual = self.run_profile(actor, teacher_calls=[{'op': 'sharpen', 'params': {'Sharpness': 0}}])
        params = tuple(actor.parameters()); grads = torch.autograd.grad(actual['scores']['sft_loss'], params, allow_unused=True)
        by_id = {id(p): g for p, g in zip(params, grads)}
        selected = actor.output_heads[actor._heads['Sharpness']].weight
        unselected = actor.output_heads[actor._heads['SharpenRadius']].weight
        self.assertGreater(float(by_id[id(selected)].abs().sum()), 0.); self.assertIsNone(by_id[id(unselected)])
        self.assertEqual(actor.fingerprint(max_tensor_bytes=2**24), before); self.assertTrue(all(p.grad is None for p in params))

    def test_one_actual_draw_has_independent_reference_without_resampling(self):
        actor = self.actor(); before = actor.fingerprint(max_tensor_bytes=2**24)
        actual = self.run_profile(actor, generator=torch.Generator().manual_seed(3122))
        replay = self.run_profile(frozen_reference(actor), reference=True, replay=actual)
        self.assertEqual(actual['trace'], replay['trace']); self.assertEqual(actual['program'], replay['program'])
        torch.testing.assert_close(actual['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], atol=1e-12, rtol=1e-12)
        self.assertEqual(actor.fingerprint(max_tensor_bytes=2**24), before)
