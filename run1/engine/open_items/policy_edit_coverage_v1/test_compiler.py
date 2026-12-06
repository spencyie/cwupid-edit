import copy
import json
from pathlib import Path
import unittest
import torch
from action_units_v2 import digest
from . import EditCompiler, CoverageHeld, mixed_curve_config
from .compiler import CHANNELS, FLAGS

E = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


class EditCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads((E/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']
        cls.compiler = EditCompiler(cls.schema)

    def calls(self):
        return [
            {'op': 'mask', 'params': {'name': 'global', 'spec': {'kind': 'brush', 'dabs': [
                {'point': [.2, .3], 'radius': .1, 'opacity': .7, 'hardness': .4, 'erase': False},
                {'point': [.4, .5], 'radius': .2, 'erase': True}]}}},
            {'op': 'exposure', 'params': {'Exposure2012': -.0}},
            {'op': 'curves', 'params': {'ParametricDarks': -7., 'ParametricShadowSplit': 25,
                'curves': {CHANNELS[0]: [[-.0, 0.], [57., 42.], [255., 255.]], CHANNELS[1]: [[3, 0], [250, 255]]}}},
            {'op': 'curves', 'params': {'target': 'global', 'ParametricLights': 2, 'curves': {}}},
            {'op': 'hsl', 'params': {'HueAdjustmentRed': 4, 'SaturationAdjustmentGreen': -5.}},
            {'op': 'look', 'params': {'name': 'Modern 01', 'amount': 1., 'OverrideLookVignette': False, 'target': 'global'}},
            {'op': 'grain', 'params': {'GrainSeed': 2147483647., 'GrainAmount': 3}},
            {'op': 'bw', 'params': {'ConvertToGrayscale': 'False', 'GrayMixerRed': 1}}]

    def test_complete_mixed_curve_parametric_look_masks_types_omissions_and_order(self):
        calls = self.calls(); before = digest(calls); packet = self.compiler.compile(calls)
        restored = packet.restore_original()
        self.assertEqual(digest(restored), before); self.assertEqual(digest(calls), before)
        self.assertEqual(restored[0]['params']['name'], 'global'); self.assertNotIn('opacity', restored[0]['params']['spec'])
        self.assertIs(type(restored[-2]['params']['GrainSeed']), float)
        self.assertEqual(restored[2]['params']['curves'][CHANNELS[0]][0][0].hex(), (-.0).hex())
        self.assertEqual(restored[1]['params']['Exposure2012'].hex(), (-.0).hex())
        self.assertEqual(packet.condition['selection'][3]['target_slot'], 0)

    def test_empty_curve_object_is_distinct_from_absent_curve_object(self):
        a = [{'op': 'curves', 'params': {'curves': {}}}]
        b = [{'op': 'curves', 'params': {'ParametricDarks': 0}}]
        for calls in (a, b): self.assertEqual(digest(self.compiler.compile(calls).restore_original()), digest(calls))
        self.assertNotEqual(self.compiler.compile(a).condition, self.compiler.compile(b).condition)
        self.assertEqual(len(self.compiler.compile(a).G_plan), 0)
        self.assertEqual(len(self.compiler.compile(a).original_V), 0)

    def test_all_four_channels_and_global_local_targets_have_distinct_addresses(self):
        calls = self.calls()[:1] + [{'op': 'curves', 'params': {'curves': {c: [[0, 0], [255, 255]] for c in CHANNELS}}},
            {'op': 'curves', 'params': {'target': 'global', 'curves': {c: [[0, 0], [255, 255]] for c in CHANNELS}}}]
        packet = self.compiler.compile(calls); plan = packet.v_plan(packet.original_G)
        self.assertEqual(sum('channel' in e for e in packet.G_plan), 8)
        self.assertEqual(sum('channel' in e for e in plan), 16)
        self.assertEqual(len({e['event_path'] for e in plan}), len(plan)); self.assertEqual(digest(packet.restore_original()), digest(calls))

    def test_actual_G_knots_build_actual_V_queries_and_not_the_original_knots(self):
        packet = self.compiler.compile([{'op': 'curves', 'params': {'curves': {CHANNELS[0]: [[0, 0], [255, 255]]}}}])
        g = packet.original_G; key = packet.G_plan[0]['event_path']; g[key] = [i in (7, 128, 245) for i in range(256)]
        plan = packet.v_plan(g); self.assertEqual([e['x'] for e in plan], [7, 128, 245])
        v = {e['event_path']: value for e, value in zip(plan, (3, 44, 200))}
        actual = packet.materialize(g, v)
        self.assertEqual(actual[0]['params']['curves'][CHANNELS[0]], [[7, 3], [128, 44], [245, 200]])

    def test_y_chain_resets_per_channel_and_normalizes_over_actual_predecessor(self):
        packet = self.compiler.compile([{'op': 'curves', 'params': {'curves': {c: [[0, 0], [255, 255]] for c in CHANNELS[:2]}}}])
        g = packet.original_G; plan = packet.v_plan(g); raw = torch.linspace(-2., 2., 256, dtype=torch.float64)
        self.assertIsNone(plan[0]['constraint']['previous_event_path']); self.assertIsNone(plan[2]['constraint']['previous_event_path'])
        law = packet.value_law(plan[1], raw, g_values=g, previous_values={plan[0]['event_path']: 250})
        self.assertEqual(law.values, tuple(range(250, 256)))
        self.assertAlmostEqual(float(sum(law.log_prob(v).exp() for v in law.values)), 1., places=13)
        self.assertEqual(packet.value_law(plan[2], raw, g_values=g, previous_values={plan[1]['event_path']: 255}).values, tuple(range(256)))

    def test_incomplete_bundle_and_descending_y_are_rejected_without_repair(self):
        packet = self.compiler.compile(self.calls()); g = packet.original_G; v = packet.original_V
        broken = copy.deepcopy(g); broken.pop(next(iter(broken)))
        with self.assertRaises(CoverageHeld): packet.v_plan(broken)
        broken_v = copy.deepcopy(v); broken_v.pop(next(iter(broken_v)))
        with self.assertRaises(CoverageHeld): packet.materialize(g, broken_v)
        curve = [e for e in packet.v_plan(g) if 'channel' in e and e['channel'] == CHANNELS[0]]
        v[curve[0]['event_path']] = 255; v[curve[1]['event_path']] = 0
        with self.assertRaises(ValueError): packet.materialize(g, v)

    def test_unsupported_operation_or_field_holds_whole_original(self):
        for extra in ({'op': 'warp', 'params': {'x': 0}}, {'op': 'curves', 'params': {'unknown': 0}},
                {'op': 'look', 'params': {'name': 'invented'}}, {'op': 'grain', 'params': {'GrainSeed': 1.25}}):
            calls = self.calls()+[extra]; before = digest(calls)
            with self.assertRaises(ValueError): self.compiler.compile(calls)
            self.assertEqual(digest(calls), before)

    def test_duplicate_slot_and_unresolved_local_target_are_held_whole(self):
        for calls in ([{'op': 'curves', 'params': {'curves': {}}}]*2,
                [{'op': 'look', 'params': {'name': 'Modern 01', 'target': 'missing'}}]):
            with self.assertRaises(ValueError): self.compiler.compile(calls)

    def test_curve_originals_are_never_sorted_rounded_or_simplified(self):
        for points in ([[0, 0], [0, 1]], [[0, 4], [255, 3]], [[0, 0], [255, 255.5]], [[i, i] for i in range(65)]):
            calls = [{'op': 'curves', 'params': {'curves': {CHANNELS[0]: points}}}]; before = digest(calls)
            with self.assertRaises(ValueError): self.compiler.compile(calls)
            self.assertEqual(digest(calls), before)

    def test_look_all_literal_flags_have_distinct_laws_and_exact_restoration(self):
        head = self.compiler.heads['coverage_look_flag']; self.assertEqual(head.values, FLAGS)
        law = head.distribution(torch.tensor([-.1, .2, .3, -.4], dtype=torch.float64))
        self.assertAlmostEqual(float(sum(law.log_prob(v).exp() for v in FLAGS)), 1., places=13)
        for flag in FLAGS:
            calls = [{'op': 'look', 'params': {'name': 'Modern 01', 'OverrideLookVignette': flag}}]
            self.assertEqual(digest(self.compiler.compile(calls).restore_original()), digest(calls))
        with self.assertRaises(ValueError): self.compiler.compile([{'op': 'look', 'params': {'name': 'Modern 01', 'OverrideLookVignette': 1}}])

    def test_look_name_enum_and_amount_default_are_bound_to_actual_schema(self):
        heads = self.compiler.heads; names = heads['coverage_look_name'].values
        self.assertEqual(len(names), 59); self.assertEqual(heads['coverage_look_amount'].defaults, (1.,))
        law = heads['coverage_look_name'].distribution(torch.zeros(len(names), dtype=torch.float64))
        self.assertAlmostEqual(float(sum(law.log_prob(v).exp() for v in names)), 1., places=13)
        a = self.compiler.compile([{'op': 'look', 'params': {'name': names[0]}}])
        self.assertEqual(len(a.original_V), 1); self.assertNotIn('amount', a.restore_original()[0]['params'])

    def test_current_G_V_values_do_not_enter_fixed_conditioning_structure(self):
        a = self.calls(); b = copy.deepcopy(a)
        b[0]['params']['spec']['dabs'][0]['point'] = [.8, .9]
        b[1]['params']['Exposure2012'] = 2.; b[2]['params']['ParametricDarks'] = 4.
        b[2]['params']['curves'][CHANNELS[0]] = [[3, 2], [70, 64], [250, 253]]
        b[-3]['params']['name'] = 'Vintage 01'; b[-2]['params']['GrainSeed'] = 5.
        self.assertEqual(self.compiler.compile(a).condition, self.compiler.compile(b).condition)

    def test_compiled_and_schema_mutation_are_detected(self):
        packet = self.compiler.compile(self.calls()); packet._observed_G[next(iter(packet._observed_G))] = 33
        with self.assertRaises(CoverageHeld): packet.restore_original()
        compiler = EditCompiler(self.schema); compiler.schema['maxProperties'] = 2
        with self.assertRaises(CoverageHeld): compiler.compile([])

    def test_returned_containers_are_independent(self):
        packet = self.compiler.compile(self.calls()); condition = packet.condition; condition['selection'].clear()
        g = packet.original_G; g.clear(); plan = packet.G_plan; plan.clear()
        self.assertTrue(packet.condition['selection']); self.assertTrue(packet.G_plan); self.assertEqual(digest(packet.restore_original()), digest(self.calls()))

    def test_forged_V_descriptor_and_missing_actual_predecessor_are_rejected(self):
        packet = self.compiler.compile(self.calls()); g = packet.original_G
        row = next(e for e in packet.v_plan(g) if 'channel' in e and e['constraint']['previous_event_path'] is not None)
        with self.assertRaises(CoverageHeld): packet.value_law(row, torch.zeros(256), g_values=g, previous_values={})
        row['x'] = 4
        with self.assertRaises(CoverageHeld): packet.value_law(row, torch.zeros(256), g_values=g, previous_values={})

    def test_combined_registry_has_distinct_native_heads_and_no_trained_policy_claim(self):
        config = mixed_curve_config(self.schema, memory_width=12, memory_layers=(0,), width=16, layers=1, attention_heads=4, feedforward_width=32)
        self.assertEqual(len(config.operations), 25); self.assertEqual(len({h.name for h in config.heads}), len(config.heads))
        self.assertFalse(self.compiler.identity['full_neural_grammar_qualified'])
        self.assertIn('whole-program', self.compiler.identity['curve_constraints'])

    def test_empty_original_remains_empty(self):
        packet = self.compiler.compile([])
        self.assertEqual(packet.restore_original(), []); self.assertEqual(packet.G_plan, []); self.assertEqual(packet.original_V, {})


if __name__ == '__main__': unittest.main()
