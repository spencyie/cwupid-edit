import copy
import math
import random
import struct
import unittest
from unittest.mock import patch

from action_units_v2 import canonical, digest
from . import CompactHeld, select_view, restore_view
from . import compact as impl


class CompactTests(unittest.TestCase):
    opts = dict(max_input_bytes=2**20, max_nodes=100000, max_depth=64,
                max_visible_bytes=2**21, max_dag_bytes=2**21)
    identity = digest('explicit complete-input deterministic byte-count test scorer; not tokenizer evidence')

    @staticmethod
    def measure(body):
        return len(canonical(body))

    def encode(self, state, **kw):
        options = {**self.opts, **kw}
        return select_view(state, measure=self.measure, measurement_identity=self.identity, **options)

    def decode(self, view, **kw):
        return restore_view(view, measure=self.measure, measurement_identity=self.identity, **{**self.opts, **kw})

    @staticmethod
    def state():
        return {'mask': [{'x': .1234567890123456 + i * .000000001,
                          'y': .6543210987654321 - i * .000000001,
                          'hardness': .5, 'opacity': 1., 'erase': False} for i in range(100)]}

    def test_complete_decimal_table_roundtrip_and_smaller(self):
        state = self.state()
        before = canonical(state)
        view = self.encode(state)
        self.assertEqual(view['receipt']['mode'], 'decimal_columns')
        self.assertIn(impl.FLOATS, canonical(view['visible_body']).decode())
        self.assertEqual(canonical(self.decode(view)), before)
        self.assertEqual(canonical(state), before)
        self.assertLess(view['receipt']['candidate_bytes']['decimal_columns'],
                        view['receipt']['candidate_bytes']['state_tables'])

    def test_small_native_fallback_has_identical_body(self):
        state = {'settings': {'exposure': .12}, 'mask': []}
        view = self.encode(state)
        self.assertEqual(view['receipt']['mode'], 'native_json')
        self.assertEqual(canonical(view['visible_body']), canonical(state))
        self.assertEqual(self.decode(view), state)

    def test_signed_zero_bool_int_float_unicode_null_and_order(self):
        state = {'é空': [0., -0., True, False, 0, 1., None, '0.0', [3, 2, 1]], 'mask': self.state()}
        self.assertEqual(canonical(self.decode(self.encode(state))), canonical(state))
        values = [0., -0., .1234567890123456, -.1234567890123456] * 10
        self.assertEqual(canonical(impl._pack(values)), canonical(values))

    def test_literal_marker_shapes_and_nested_numeric_columns(self):
        state = {impl.FLOATS: {'decimal_exponent': -4, 'coefficients': [1, 2, 3, 4]}}
        value = {impl.LITERAL: [[impl.FLOATS, state]], 'nested': self.state()}
        self.assertEqual(canonical(self.decode(self.encode(value))), canonical(value))

    def test_arbitrary_finite_ieee754_bit_patterns_roundtrip(self):
        rng = random.Random(20261030)
        for _ in range(20):
            numbers = []
            while len(numbers) < 32:
                value = struct.unpack('>d', rng.getrandbits(64).to_bytes(8, 'big'))[0]
                if math.isfinite(value):
                    numbers.append(value)
            state = {'data': numbers, 'other': self.state()}
            self.assertEqual(canonical(self.decode(self.encode(state))), canonical(state))

    def test_measured_tokens_override_byte_order(self):
        def score(body):
            return 1 if body.get('lossless_state_candidate', {}).get('schema') == impl.tables.VERSION else 100000
        view = select_view(self.state(), measure=score, measurement_identity=self.identity, **self.opts)
        self.assertEqual(view['receipt']['mode'], 'state_tables')
        self.assertEqual(canonical(restore_view(view, measure=score, measurement_identity=self.identity,
                                              **self.opts)), canonical(self.state()))

    def test_unchanged_dag_is_included_and_restores_when_token_minimum(self):
        def score(body):
            return 1 if body.get('lossless_state_candidate', {}).get('schema') == impl.dag.VERSION else 100000
        view = select_view(self.state(), measure=score, measurement_identity=self.identity, **self.opts)
        self.assertEqual(view['receipt']['mode'], 'state_dag')
        self.assertEqual(canonical(restore_view(view, measure=score, measurement_identity=self.identity,
                                              **self.opts)), canonical(self.state()))

    def test_fixed_tie_order_is_native(self):
        view = select_view(self.state(), measure=lambda b: 7, measurement_identity=self.identity, **self.opts)
        self.assertEqual(view['receipt']['mode'], 'native_json')

    def test_visible_tampering_and_receipt_rehash_do_not_hide_change(self):
        view = self.encode(self.state())
        view['visible_body'][impl.ROOT]['root']['unexpected'] = 'change'
        view['receipt']['visible_body_sha256'] = digest(view['visible_body'])
        view['receipt']['receipt_sha256'] = digest({k: v for k, v in view['receipt'].items()
                                                  if k != 'receipt_sha256'})
        with self.assertRaises(CompactHeld):
            self.decode(view)

    def test_external_metadata_or_count_tamper_is_held(self):
        for field in ('external_table_metadata', 'candidate_input_tokens'):
            view = self.encode(self.state())
            if field == 'external_table_metadata':
                view['receipt'][field]['dag']['original_bytes'] += 1
            else:
                view['receipt'][field]['native_json'] += 1
            view['receipt']['receipt_sha256'] = digest({k: v for k, v in view['receipt'].items()
                                                      if k != 'receipt_sha256'})
            with self.assertRaises(CompactHeld):
                self.decode(view)

    def test_limits_and_measurement_pin_drift_are_held(self):
        view = self.encode(self.state())
        with self.assertRaises(CompactHeld):
            self.decode(view, max_nodes=99999)
        with self.assertRaises(CompactHeld):
            restore_view(view, measure=self.measure, measurement_identity=digest('different'), **self.opts)
        with patch.object(impl, '_code', return_value={'different': digest('code')}):
            with self.assertRaises(CompactHeld):
                self.decode(view)

    def test_no_truncation_and_invalid_originals(self):
        for state, kw in [(self.state(), {'max_input_bytes': 16}),
                          (self.state(), {'max_visible_bytes': 16}),
                          ({'x': float('nan')}, {}), ({'x': float('inf')}, {}),
                          ({1: 'key'}, {}), ({'x': (1, 2)}, {}),
                          (self.state(), {'max_nodes': True})]:
            with self.assertRaises(CompactHeld):
                self.encode(state, **kw)

    def test_measurement_mutation_or_invalid_count_is_held(self):
        def mutate(body):
            body['new'] = 1
            return 4
        for measure in (mutate, lambda b: True, lambda b: -1, lambda b: 1.5):
            with self.assertRaises(CompactHeld):
                select_view(self.state(), measure=measure, measurement_identity=self.identity, **self.opts)

    def test_expansion_depth_nodes_and_overflow_guard(self):
        column = {impl.FLOATS: {'decimal_exponent': -18,
                              'coefficients': [123456789012345678] * 10}}
        for kw in ({'max_nodes': 8}, {'max_bytes': 12}, {'max_depth': 1}):
            options = dict(max_nodes=1000, max_bytes=10000, max_depth=64)
            options.update(kw)
            value = {'outer': {'inner': column}} if 'max_depth' in kw else column
            with self.assertRaises(CompactHeld):
                impl._unpack(value, **options)
        column[impl.FLOATS]['decimal_exponent'] = 309
        with self.assertRaises(CompactHeld):
            impl._unpack(column, max_nodes=1000, max_bytes=10000, max_depth=64)

    def test_missing_fields_extra_fields_and_boolean_coefficients_hold(self):
        for column in ({impl.FLOATS: {'decimal_exponent': -5}},
                       {impl.FLOATS: {'decimal_exponent': -5, 'coefficients': [True] * 4}},
                       {impl.FLOATS: {'decimal_exponent': -5, 'coefficients': [1] * 4, 'extra': 1}}):
            with self.assertRaises(CompactHeld):
                impl._unpack(column, max_nodes=1000, max_bytes=10000, max_depth=64)

    def test_owns_returned_storage_and_flags_remain_unactivated(self):
        state = self.state()
        view = self.encode(state)
        restored = self.decode(view)
        restored['mask'][0]['x'] = 0
        self.assertNotEqual(restored, state)
        self.assertFalse(view['receipt']['production_context_activated'])
        self.assertFalse(view['receipt']['model_comprehension_qualified'])


if __name__ == '__main__':
    unittest.main()
