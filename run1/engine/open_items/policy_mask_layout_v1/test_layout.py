"""All mask kinds, depth/record extremes and exact actual-raster preservation."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from action_units_v2 import digest
from policy_decoder_v1 import test_raster as fixtures
from . import encode_mask_layout, restore_mask_layout


def atoms():
    return [
        {'kind': 'linear', 'zero': [0, -.0], 'full': [1., 0], 'invert': True, 'opacity': .7},
        {'kind': 'radial', 'center': [.5, .5], 'radius': [.2, .3]},
        {'kind': 'brush', 'opacity': .8, 'dabs': [{'point': [.2, .3], 'radius': .2,
            'opacity': 1, 'hardness': .5, 'erase': False}, {'point': [.4, .4], 'radius': .1, 'erase': True}]},
        {'kind': 'polygon', 'points': [[0, 0], [1., 0], [.4, 1.]], 'feather': .01},
        {'kind': 'luminance', 'range': [0, .5, .5, 1.]},
        {'kind': 'color', 'point': [.3, .4]},
        {'kind': 'color', 'rgb': [.1, .2, .3], 'radius': 50., 'softness': 0.},
    ]


class MaskLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.RasterTests.setUpClass()
        evidence = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema = json.loads((evidence/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']

    def encode(self, spec, slot=0): return encode_mask_layout(spec, self.schema, mask_slot=slot)
    def restore(self, packet): return restore_mask_layout(packet, self.schema, original_spec_sha256=packet['original_spec_sha256'])

    def test_every_atomic_kind_and_exact_number_types_restore(self):
        for spec in atoms():
            before = digest(spec); packet = self.encode(spec, 15); restored = self.restore(packet)
            self.assertEqual(digest(restored), before); self.assertEqual(digest(spec), before)
            self.assertTrue(all(q['stage'] == 'G' and q['query']['target_slot'] == 15 for q in packet['queries']))
        restored = self.restore(self.encode(atoms()[0]))
        self.assertIs(type(restored['zero'][0]), int); self.assertEqual(restored['zero'][1].hex(), (-.0).hex())

    def test_four_combine_levels_preserve_child_modes_and_order(self):
        spec = atoms()[0]
        for mode in ('intersect', 'subtract', 'add', 'subtract'):
            spec = {'kind': 'combine', 'components': [{'mode': mode, 'spec': spec}], 'opacity': .9}
        packet = self.encode(spec)
        self.assertEqual([n['stage'] for n in packet['nodes']], ['S', 'T1', 'T2', 'T3', 'T4'])
        self.assertEqual([n['incoming_mode'] for n in packet['nodes']], [None, 'subtract', 'add', 'subtract', 'intersect'])
        self.assertEqual(packet['physical_points'], 2); self.assertEqual(self.restore(packet), spec)
        MaskLayoutTests.deep_report = {'stages': [n['stage'] for n in packet['nodes']], 'physical_points': 2,
            'incoming_modes_preserved': True, 'exact_roundtrip': True, 'neural_grammar_qualified': False}

    def test_full_1024_record_brush_and_polygon_do_not_consume_tree_depth(self):
        brush = {'kind': 'brush', 'dabs': [{'point': [i/1024, 0], 'radius': .01} for i in range(1024)]}
        polygon = {'kind': 'polygon', 'points': [[i/1024, 0] for i in range(1024)]}
        for spec in (brush, polygon):
            packet = self.encode(spec); self.assertEqual(packet['physical_points'], 1024)
            self.assertEqual(len(packet['nodes']), 1); self.assertEqual(packet['nodes'][0]['stage'], 'S')
            self.assertEqual(max(q['query']['record_index'] for q in packet['queries']), 1023)
            self.assertEqual(self.restore(packet), spec)
        self.assertEqual(len(self.encode(brush)['queries']), 3072)
        self.assertEqual(len(self.encode(polygon)['queries']), 2048)

    def test_node_opacity_dab_opacity_and_tree_siblings_have_distinct_addresses(self):
        brush = atoms()[2]; packet = self.encode(brush)
        paths = {tuple(q['json_path']): q['query'] for q in packet['queries']}
        self.assertNotEqual(paths[('opacity',)], paths[('dabs', 0, 'opacity')])
        spec = {'kind': 'combine', 'components': [{'mode': 'add', 'spec': brush}, {'mode': 'add', 'spec': brush}]}
        combined = self.encode(spec)
        self.assertEqual(len({digest(q['query']) for q in combined['queries']}), len(combined['queries']))
        self.assertEqual(self.restore(combined), spec)

    def test_luminance_ties_retain_an_explicit_ordered_constraint(self):
        packet = self.encode(atoms()[4]); entries = packet['queries']
        self.assertEqual([e['query']['component_index'] for e in entries], [0, 1, 2, 3])
        self.assertEqual([e['constraint']['previous_query_index'] for e in entries], [None, 0, 1, 2])
        self.assertTrue(all(e['constraint']['tie_atom'] for e in entries))
        self.assertFalse(packet['probability_law_implemented']); self.assertEqual(self.restore(packet), atoms()[4])

    def test_absent_optional_defaults_stay_absent_and_object_order_is_irrelevant(self):
        spec = atoms()[1]; original = copy.deepcopy(spec)
        absent = self.encode(spec); explicit = self.encode({**spec, 'angle': 0, 'feather': .5})
        self.assertNotEqual(absent['projection_sha256'], explicit['projection_sha256'])
        self.assertNotIn('angle', self.restore(absent)); self.assertEqual(spec, original)
        reordered = dict(reversed(list(spec.items())))
        self.assertEqual(digest(absent), digest(self.encode(reordered)))

    def test_changed_missing_duplicated_or_readdressed_events_are_refused(self):
        original = self.encode(atoms()[2]); variants = []
        changed = copy.deepcopy(original); changed['queries'][0]['value'] = .999; variants.append(changed)
        missing = copy.deepcopy(original); missing['queries'].pop(); variants.append(missing)
        address = copy.deepcopy(original); address['queries'][0]['query']['tree_path'] = [0]; variants.append(address)
        for packet in variants:
            packet['projection_sha256'] = digest({k: v for k, v in packet.items() if k != 'projection_sha256'})
            with self.assertRaises(ValueError): self.restore(packet)
        with self.assertRaises(ValueError): restore_mask_layout(original, self.schema, original_spec_sha256='a'*64)

    def test_invalid_depth_domains_unordered_thresholds_and_slots_are_refused(self):
        spec = atoms()[0]
        for _ in range(5): spec = {'kind': 'combine', 'components': [{'mode': 'add', 'spec': spec}]}
        invalid = [spec, {'kind': 'luminance', 'range': [0, .6, .5, 1]},
            {'kind': 'radial', 'center': [.5, .5], 'radius': [0, 1]},
            {'kind': 'linear', 'zero': [False, 0], 'full': [1, 0]}]
        for value in invalid:
            with self.assertRaises(ValueError): self.encode(value)
        for slot in (-1, 16, True):
            with self.assertRaises(ValueError): self.encode(atoms()[0], slot)

    def test_actual_native_and_canonical_rasters_match_for_all_kinds_and_combine(self):
        specs = atoms(); specs.append({'kind': 'combine', 'components': [
            {'mode': 'subtract', 'spec': specs[0]}, {'mode': 'intersect', 'spec': specs[1]}, {'mode': 'add', 'spec': specs[4]}]})
        original = [{'op': 'mask', 'params': {'name': str(i), 'spec': s}} for i, s in enumerate(specs)]
        restored = [{'op': 'mask', 'params': {'name': str(i), 'spec': self.restore(self.encode(s, i))}} for i, s in enumerate(specs)]
        before = digest(original)
        first, a = fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(original)
        second, b = fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(restored)
        self.assertEqual(digest(original), before); np.testing.assert_array_equal(first, second)
        for key in a['masks']:
            self.assertEqual(a['masks'][key]['native_mask_sha256'], b['masks'][key]['native_mask_sha256'])
            self.assertEqual(a['masks'][key]['canonical_mask_sha256'], b['masks'][key]['canonical_mask_sha256'])
        MaskLayoutTests.raster_report = {'mask_specs': len(specs), 'native_and_canonical_hashes_exact': True,
            'scope': 'All supported kinds on mathematical RGB only', 'optimizer_steps': 0}
