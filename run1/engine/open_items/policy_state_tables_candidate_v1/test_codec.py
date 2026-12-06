import copy
import math
import unittest

from action_units_v2 import canonical, digest
from . import encode_state, decode_state, TableHeld
from .codec import TABLE, LITERAL


class TableTests(unittest.TestCase):
    def options(self):
        return dict(max_input_bytes=2**20, max_nodes=100000, max_depth=64)

    def encode(self, value, **kw):
        return encode_state(value, **self.options(), **kw)

    def decode(self, packet, **kw):
        options = dict(**self.options(), max_encoded_bytes=2**21, max_dag_bytes=2**21)
        options.update(kw)
        return decode_state(packet, **options)

    def state(self):
        spec = {'kind': 'brush', 'dabs': [
            {'point': [i / 1000., -0.0], 'radius': .1, 'opacity': .5,
             'hardness': 0., 'erase': False, 'tag': '可逆'} for i in range(64)]}
        return {'calls': [{'op': 'mask', 'params': {'spec': spec}}],
                'mask_readback': {'same': {'definition': copy.deepcopy(spec)}},
                'numbers': [False, True, None, 0, 0., -0., 1, 1., 'False', 'True']}

    def resign(self, packet):
        packet['packet_sha256'] = digest({k: v for k, v in packet.items() if k != 'packet_sha256'})
        return packet

    def tables(self, value):
        if type(value) is dict:
            if set(value) == {TABLE}:
                yield value[TABLE]
            for child in value.values():
                yield from self.tables(child)
        elif type(value) is list:
            for child in value:
                yield from self.tables(child)

    def test_native_brush_and_readback_complete_roundtrip(self):
        state = self.state()
        before = canonical(state)
        packet = self.encode(state)
        self.assertEqual(canonical(self.decode(packet)), before)
        self.assertEqual(canonical(state), before)
        self.assertTrue(list(self.tables(packet)))
        self.assertFalse(packet['production_context_activated'])

    def test_types_signed_zero_unicode_and_boolean_strings_stay_exact(self):
        value = self.decode(self.encode(self.state()))
        self.assertEqual([type(v) for v in value['numbers']],
                         [bool, bool, type(None), int, float, float, int, float, str, str])
        self.assertEqual(value['numbers'][5].hex(), (-0.).hex())
        self.assertEqual(value['calls'][0]['params']['spec']['dabs'][0]['tag'], '可逆')

    def test_missing_fields_do_not_become_defaults_or_table_columns(self):
        rows = [{'same': 'long_constant_' * 8, 'present': i} for i in range(16)]
        rows[5].pop('present')
        value = self.decode(self.encode(rows))
        self.assertEqual(canonical(value), canonical(rows))
        self.assertNotIn('present', value[5])

    def test_constant_cells_expand_to_independent_mutable_values(self):
        rows = [{'fixed': {'large_label': 'x' * 200, 'values': [0., -0.]}, 'i': i} for i in range(16)]
        value = self.decode(self.encode(rows))
        value[0]['fixed']['values'][0] = 33
        self.assertEqual(value[1]['fixed']['values'][0], 0.)

    def test_type_distinct_equal_python_values_are_not_merged(self):
        rows = [{'typed': [False, 0, 0., -0.][i % 4], 'padding': 'same_string_' * 20} for i in range(32)]
        self.assertEqual(canonical(self.decode(self.encode(rows))), canonical(rows))

    def test_marker_shaped_dicts_are_literal_at_every_position(self):
        marker = {TABLE: {'count': 100000000000, 'constant': {}, 'columns': {}}}
        rows = [{'literal': marker, 'escape': {LITERAL: [[TABLE, marker]]}, 'i': i} for i in range(24)]
        self.assertEqual(canonical(self.decode(self.encode(rows))), canonical(rows))

    def test_dictionary_canonical_order_and_list_order(self):
        state = self.state()
        self.assertEqual(digest(self.encode(state)), digest(self.encode(dict(reversed(list(state.items()))))))
        different = copy.deepcopy(state)
        different['numbers'].reverse()
        self.assertNotEqual(digest(self.encode(state)), digest(self.encode(different)))

    def test_small_and_unstructured_states_can_grow_without_false_savings(self):
        for state in ({'one': 1}, [1, 'x', False], []):
            packet = self.encode(state)
            self.assertGreater(len(canonical(packet)), len(canonical(state)))
            self.assertEqual(canonical(self.decode(packet)), canonical(state))

    def test_each_table_is_smaller_than_its_unpacked_plain_rows(self):
        packet = self.encode(self.state())
        for table in self.tables(packet):
            rows = [{**copy.deepcopy(table['constant']),
                     **{k: copy.deepcopy(v[i]) for k, v in table['columns'].items()}}
                    for i in range(table['count'])]
            self.assertLess(len(canonical({TABLE: table})), len(canonical(rows)))

    def test_integrity_and_source_identity_hold_even_after_outer_resign(self):
        for key, val in [('encoder_code_sha256', {}), ('production_context_activated', True),
                         ('schema', 'different')]:
            packet = self.encode(self.state())
            packet[key] = val
            with self.assertRaises(TableHeld):
                self.decode(packet)
            self.resign(packet)
            with self.assertRaises(TableHeld):
                self.decode(packet)

    def test_corrupt_column_lengths_counts_and_key_overlap_hold(self):
        for variant in ('bool_count', 'negative_count', 'short_column', 'overlap'):
            packet = self.encode(self.state())
            table = next(self.tables(packet))
            if variant == 'bool_count':
                table['count'] = True
            elif variant == 'negative_count':
                table['count'] = -1
            elif variant == 'short_column':
                next(iter(table['columns'].values())).pop()
            else:
                table['columns'][next(iter(table['constant']))] = [1] * table['count']
            with self.assertRaises(TableHeld):
                self.decode(self.resign(packet))

    def test_constant_replication_bomb_rejects_before_allocating_rows(self):
        packet = self.encode(self.state())
        packet['dag'] = {TABLE: {'count': 10**12, 'constant': {'x': 0}, 'columns': {}}}
        with self.assertRaisesRegex(TableHeld, 'count|node|dimensions'):
            self.decode(self.resign(packet))
        packet['dag'] = {TABLE: {'count': 10000, 'constant': {'x': 'x' * 500}, 'columns': {}}}
        with self.assertRaisesRegex(TableHeld, 'expansion'):
            self.decode(self.resign(packet), max_dag_bytes=1024)

    def test_separate_transport_dag_and_original_bounds_all_enforced(self):
        packet = self.encode(self.state())
        for key in ('max_encoded_bytes', 'max_dag_bytes', 'max_input_bytes', 'max_nodes', 'max_depth'):
            with self.assertRaises(TableHeld):
                self.decode(packet, **{key: 1})

    def test_parent_expansion_is_charged_before_visiting_later_children(self):
        # The third child is malformed. Correct incremental accounting must
        # refuse the combined first two expansions before reaching that child.
        inner = {TABLE: {'count': 4, 'constant': {'payload': 'x' * 100}, 'columns': {}}}
        outer = {TABLE: {'count': 2, 'constant':
                         {'a': inner, 'b': copy.deepcopy(inner), 'c': {TABLE: 'malformed'}}, 'columns': {}}}
        packet = self.encode({})
        packet['dag'] = outer
        with self.assertRaisesRegex(TableHeld, 'expansion'):
            self.decode(self.resign(packet), max_dag_bytes=1200)

    def test_noncanonical_alternate_table_size_or_unused_dag_nodes_hold(self):
        packet = self.encode(self.state())
        packet['min_rows'] = 10000
        with self.assertRaisesRegex(TableHeld, 'noncanonical'):
            self.decode(self.resign(packet))

    def test_invalid_json_types_nonfinite_and_bad_bounds_hold(self):
        for value in ({1: 'bad'}, (1, 2), b'bytes', {1, 2}, {'x': math.nan}, {'x': math.inf}):
            with self.assertRaises(TableHeld):
                self.encode(value)
        for count in (True, -1, 0, 1, 1.5):
            with self.assertRaises(TableHeld):
                self.encode({}, min_rows=count)
        for key in ('max_encoded_bytes', 'max_dag_bytes'):
            with self.assertRaises(TableHeld):
                self.decode(self.encode({}), **{key: True})

    def test_nested_marker_literals_and_deep_finite_state_roundtrip(self):
        value = {'ordinary': -0.}
        for i in range(12):
            value = {TABLE if i % 2 else LITERAL: value}
        self.assertEqual(canonical(self.decode(self.encode(value))), canonical(value))

    def test_corrupt_literal_escape_duplicate_keys_hold(self):
        for val in ('bad', [['x', 1], ['x', 2]], [[2, 'nonstring']], [['missing']]):
            packet = self.encode({})
            packet['dag'] = {LITERAL: val}
            with self.assertRaises(TableHeld):
                self.decode(self.resign(packet))

    def test_complete_original_exceeds_bound_without_truncation(self):
        with self.assertRaises(TableHeld):
            encode_state(self.state(), max_input_bytes=32, max_nodes=100000, max_depth=64)
