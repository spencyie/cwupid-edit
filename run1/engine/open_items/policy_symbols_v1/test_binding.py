import copy
import json
import os
from pathlib import Path
import unittest
import numpy as np
from action_units_v2 import digest, canonical
from . import encode_mask_symbols, restore_mask_symbols

EVIDENCE = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


def mask(name):
    return {'op': 'mask', 'params': {'name': name, 'spec': {'kind': 'linear', 'zero': [0., -0.0], 'full': [1., 0.]}}}


def exposure(value, target=None):
    p = {'Exposure2012': value}
    if target is not None: p['target'] = target
    return {'op': 'exposure', 'params': p}


def resign(packet):
    packet['binding_sha256'] = digest({k: v for k, v in packet.items() if k != 'binding_sha256'})
    return packet


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        contract = json.loads((EVIDENCE/'inputs/v9_tool_contract.json').read_text())
        assert digest({k: v for k, v in contract.items() if k != 'contract_sha256'}) == contract['contract_sha256']
        cls.schema = contract['model_tool']['input_schema']
        assert digest(cls.schema) == contract['schema_sha256']

    def roundtrip(self, calls):
        before = canonical(calls)
        packet = encode_mask_symbols(calls, self.schema)
        packet = json.loads(json.dumps(packet, allow_nan=False))
        restored = restore_mask_symbols(packet, self.schema, original_program_sha256=digest(calls))
        self.assertEqual(canonical(restored), before)
        self.assertEqual(canonical(calls), before)
        return packet

    def test_unicode_names_follow_renderer_sort_and_call_order_is_preserved(self):
        calls = [mask('雪'), mask('Z'), mask('a'), exposure(.1, '雪'), exposure(.2, 'Z')]
        packet = self.roundtrip(calls)
        self.assertEqual(packet['original_names_by_slot'], ['Z', 'a', '雪'])
        self.assertEqual([c['params']['name'] for c in packet['bound_calls'][:3]], ['c', 'a', 'b'])
        self.assertEqual([c['params']['target'] for c in packet['bound_calls'][3:]], ['c', 'a'])
        self.assertEqual(packet['bound_calls'][0]['params']['spec']['zero'][1].hex(), (-0.0).hex())

    def test_global_absence_and_mask_literally_named_global_stay_distinct(self):
        packet = self.roundtrip([mask('global'), exposure(.1), exposure(.2, 'global')])
        self.assertNotIn('target', packet['bound_calls'][1]['params'])
        self.assertEqual(packet['bound_calls'][2]['params']['target'], 'a')

    def test_unused_masks_and_other_named_enums_are_preserved(self):
        calls = [mask('Artistic 01'), mask('unused'),
            {'op': 'look', 'params': {'name': 'Artistic 01', 'amount': .5, 'target': 'Artistic 01'}}]
        packet = self.roundtrip(calls)
        self.assertEqual(len(packet['original_names_by_slot']), 2)
        self.assertEqual(packet['bound_calls'][-1]['params']['name'], 'Artistic 01')

    def test_empty_and_global_only_programs_have_no_invented_mask(self):
        for calls in ([], [exposure(.1)]):
            packet = self.roundtrip(calls)
            self.assertEqual(packet['original_names_by_slot'], [])
            self.assertEqual(packet['bound_calls'], calls)

    def test_all_sixteen_short_aliases_are_collision_free_and_never_enlarge_payload(self):
        calls = [mask(chr(ord('p')-i)) for i in range(16)]+[exposure(.1, 'p')]
        packet = self.roundtrip(calls)
        self.assertEqual(packet['original_names_by_slot'], list('abcdefghijklmnop'))
        self.assertEqual(len(canonical(packet['bound_calls'])), len(canonical(calls)))

    def test_duplicate_mask_late_definition_or_dangling_target_is_refused(self):
        for calls in ([mask('x'), mask('x')], [exposure(.1), mask('x')], [mask('x'), exposure(.1, 'missing')]):
            with self.assertRaises(ValueError): encode_mask_symbols(calls, self.schema)

    def test_duplicate_absolute_operation_slot_is_not_merged(self):
        for calls in ([exposure(.1), exposure(.2)], [mask('x'), exposure(.1, 'x'), exposure(.2, 'x')]):
            with self.assertRaises(ValueError): encode_mask_symbols(calls, self.schema)

    def test_original_mask_and_byte_caps_are_checked_before_shortening_names(self):
        with self.assertRaises(ValueError): encode_mask_symbols([mask(str(i)) for i in range(17)], self.schema)
        spec = {'kind': 'brush', 'dabs': [{'point': [.12345678901234567, .9876543210123456], 'radius': .12345678901234567} for _ in range(1024)]}
        calls = [{'op': 'mask', 'params': {'name': 'long original', 'spec': spec}}]
        self.assertGreater(len(canonical(calls)), 32768)
        with self.assertRaises(ValueError): encode_mask_symbols(calls, self.schema)

    def test_table_or_source_mutation_cannot_restore_another_original(self):
        calls = [mask('x'), exposure(.1, 'x')]; good = encode_mask_symbols(calls, self.schema)
        with self.assertRaises(ValueError): restore_mask_symbols(good, self.schema, original_program_sha256='f'*64)
        for names in ([], ['y'], ['x', 'x'], ['z', 'a']):
            p = copy.deepcopy(good); p['original_names_by_slot'] = names
            with self.assertRaises(ValueError): restore_mask_symbols(resign(p), self.schema, original_program_sha256=digest(calls))

    def test_unknown_fields_or_missing_aliases_cannot_disappear(self):
        calls = [mask('x'), exposure(.1, 'x')]; good = encode_mask_symbols(calls, self.schema)
        p = copy.deepcopy(good); p['bound_calls'][1]['params']['target'] = 'b'
        with self.assertRaises(ValueError): restore_mask_symbols(resign(p), self.schema, original_program_sha256=digest(calls))
        calls[0]['params']['spec']['unsupported'] = 1
        with self.assertRaises(ValueError): encode_mask_symbols(calls, self.schema)

    def test_integer_bridge_composes_in_both_orders_with_exact_source_restoration(self):
        from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
        calls = [mask('original'), {'op': 'curves', 'params': {'target': 'original',
            'curves': {'ToneCurvePV2012': [[-0.0, 0.0], [255.0, 255.0]]}}}]
        symbols = encode_mask_symbols(calls, self.schema)
        integers = encode_integer_observations(symbols['bound_calls'], self.schema)
        restored_integers = restore_integer_observations(integers, self.schema,
            original_program_sha256=digest(symbols['bound_calls']))
        restored = restore_mask_symbols({**symbols, 'bound_calls': restored_integers}, self.schema,
            original_program_sha256=digest(calls))
        self.assertEqual(canonical(restored), canonical(calls))
        other_integers = encode_integer_observations(calls, self.schema)
        other_symbols = encode_mask_symbols(other_integers['semantic_calls'], self.schema)
        self.assertEqual(canonical(integers['semantic_calls']), canonical(other_symbols['bound_calls']))
        with self.assertRaises(ValueError): restore_integer_observations(integers, self.schema,
            original_program_sha256=digest(calls))


class RuntimeBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import jpath_fast, training_renderer
        from policy_colour_v9.runtime import ColourNativeRenderer
        cv2.setNumThreads(1); training_renderer._ACTIVE_BUNDLE_SHA = None
        cls.renderer = ColourNativeRenderer(jpath_fast.Fast(
            Path(os.environ['POLICY_TEST_CFG']), Path(os.environ['POLICY_TEST_MODELS'])), look_catalog={})
        BindingTests.setUpClass(); cls.schema = BindingTests.schema

    def test_actual_v9_numeric_render_and_local_colour_order_survive_name_binding(self):
        from policy_replace_v1.test_episode import image
        calls = [mask('z'), mask('A'), exposure(.15), exposure(.2, 'z'), exposure(-.1, 'A'),
            {'op': 'local_hue', 'params': {'target': 'z', 'LocalHue': .2, 'CorrectionAmount': .8}},
            {'op': 'local_toning', 'params': {'target': 'A', 'LocalToningHue': 60., 'LocalToningSaturation': .2, 'CorrectionAmount': .5}}]
        before = canonical(calls); packet = encode_mask_symbols(calls, self.schema)
        source = image(); pixels_before = source.tobytes()
        original, receipt = self.renderer.prepare(source).render(calls)
        renamed, renamed_receipt = self.renderer.prepare(source).render(packet['bound_calls'])
        self.assertTrue(np.array_equal(original, renamed))
        self.assertEqual(receipt['output_sha256'], renamed_receipt['output_sha256'])
        names = packet['original_names_by_slot']; reverse = dict(zip('abcdefghijklmnop', names))
        restored_normalized = copy.deepcopy(renamed_receipt['model_calls'])
        for call in restored_normalized:
            if call['op'] == 'mask': call['params']['name'] = reverse[call['params']['name']]
            elif 'target' in call['params']: call['params']['target'] = reverse[call['params']['target']]
        self.assertEqual(restored_normalized, receipt['model_calls'])
        self.assertEqual(canonical(calls), before); self.assertEqual(source.tobytes(), pixels_before)
