import copy
import unittest
from .audit_support import audit_program


def schema(kind='integer'):
    scalar = {'type': kind, 'minimum': 0, 'maximum': 255}
    call = {'type': 'object', 'properties': {'op': {'const': 'fixture'},
        'params': {'type': 'object', 'properties': {'value': scalar}, 'required': ['value'], 'additionalProperties': False}},
        'required': ['op', 'params'], 'additionalProperties': False}
    return {'$defs': {'call': {'oneOf': [call]}}, 'type': 'object',
        'properties': {'calls': {'type': 'array', 'items': {'$ref': '#/$defs/call'}}}, 'required': ['calls'], 'additionalProperties': False}


class SupportAuditTests(unittest.TestCase):
    def test_integral_float_is_reported_without_retyping_original(self):
        original = [{'op': 'fixture', 'params': {'value': 7.0}}]; before=copy.deepcopy(original)
        result=audit_program(original, schema())
        self.assertEqual(result['direct_integer_primitive_type_mismatches']['call/fixture/params/value'], 1)
        self.assertIs(type(original[0]['params']['value']), float); self.assertEqual(before, original)

    def test_integer_and_continuous_literals_keep_their_types(self):
        for kind, value in (('integer', 7), ('number', .12345678901234567)):
            result=audit_program([{'op': 'fixture', 'params': {'value': value}}], schema(kind))
            self.assertFalse(result['direct_integer_primitive_type_mismatches'])

    def test_unknown_source_field_cannot_disappear(self):
        with self.assertRaises(ValueError):
            audit_program([{'op': 'fixture', 'params': {'value': 7, 'unsupported': 1}}], schema())

    def test_wrong_scalar_or_variant_is_not_filled_with_defaults(self):
        for calls in ([{'op': 'other', 'params': {'value': 7}}], [{'op': 'fixture', 'params': {'value': True}}]):
            with self.assertRaises(ValueError): audit_program(calls, schema())
