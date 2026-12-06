from dataclasses import asdict
import unittest
from action_units_v2 import canonical, digest
from .test_core import config
from . import HeadSpec

class ConfigSerializationTests(unittest.TestCase):
    def test_exact_asdict_structure_and_serialized_bytes(self):
        value = config()
        self.assertEqual(value.to_dict(), asdict(value))
        self.assertEqual(canonical(value.to_dict()), canonical(asdict(value)))
        self.assertEqual(digest(value.to_dict()), digest(asdict(value)))

    def test_fresh_mutable_dicts_and_object_setattr_rechecked(self):
        value = config(); first = value.to_dict(); first['heads'][0]['name'] = 'changed'
        self.assertEqual(value.to_dict(), asdict(value))
        object.__setattr__(value.heads[0], 'name', 'new-name')
        object.__setattr__(value, 'width', 32)
        self.assertEqual(value.to_dict(), asdict(value))
        self.assertEqual(value.to_dict()['width'], 32)
        self.assertEqual(value.to_dict()['heads'][0]['name'], 'new-name')

    def test_mutable_nested_head_values_keep_deepcopy_semantics(self):
        nested = {'a': [1, 2]}; value = config(heads=(HeadSpec('nested', 'categorical', ('S',), values=(nested,)),))
        result = value.to_dict(); self.assertEqual(result, asdict(value))
        result['heads'][0]['values'][0]['a'].append(3)
        self.assertEqual(nested, {'a': [1, 2]})
        nested['a'].append(4)
        self.assertEqual(value.to_dict(), asdict(value))
