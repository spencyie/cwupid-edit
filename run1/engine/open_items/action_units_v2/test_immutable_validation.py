import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from . import contract

class ImmutableValidationTests(unittest.TestCase):
    def test_bytes_match_json_for_nested_immutable_and_mutable_values(self):
        values = [(('a', 1, None, True, 3.25), ('nested', (2, 3))), {'x': (('a',), [1, 2]), 'b': False}]
        for value in values:
            expected = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
            self.assertEqual(contract.canonical(value), expected)
            self.assertEqual(contract.canonical(value), expected)

    def test_nested_mutables_and_subclasses_are_rechecked(self):
        leaf = {'a': 1}; value = (leaf,)
        before = contract.digest(value); leaf['a'] = 2
        self.assertNotEqual(contract.digest(value), before)
        leaf[3] = 'invalid key'
        with self.assertRaises(contract.ContractError): contract.canonical(value)
        class TupleSubclass(tuple): pass
        subclass = TupleSubclass((1, 2))
        self.assertFalse(contract._immutable_tuple(subclass))
        class DictSubclass(dict): pass
        mapping = DictSubclass(a=1); wrapped = (mapping,)
        self.assertFalse(contract._immutable_tuple(wrapped))
        self.assertEqual(contract.canonical(wrapped), b'[{"a":1}]')
        mapping['a'] = 2
        self.assertEqual(contract.canonical(wrapped), b'[{"a":2}]')

    def test_nonfinite_values_still_rejected_after_cached_proof(self):
        for number in (float('nan'), float('inf'), -float('inf')):
            value = ('x', number)
            self.assertTrue(contract._immutable_tuple(value))
            for _ in range(2):
                with self.assertRaises(contract.ContractError): contract.canonical(value)

    def test_invalid_nested_leaf_is_not_cached(self):
        for invalid in (object(), {1: 'bad'}, [object()]):
            value = (('valid',), invalid)
            self.assertFalse(contract._immutable_tuple(value))
            with self.assertRaises(contract.ContractError): contract.canonical(value)

    def test_bounded_cache_with_strong_identity_references_and_threads(self):
        values = [tuple(('unique-%s' % i, j) for j in range(10)) for i in range(400)]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(contract.canonical, values))
        with contract._TUPLE_PROOF_LOCK:
            self.assertLessEqual(len(contract._TUPLE_PROOFS), contract._TUPLE_PROOF_MAX_ENTRIES)
            self.assertLessEqual(contract._TUPLE_PROOF_BYTES, contract._TUPLE_PROOF_MAX_BYTES)
            self.assertEqual(contract._TUPLE_PROOF_BYTES, sum(row[1] for row in contract._TUPLE_PROOFS.values()))
            self.assertTrue(all(key == id(row[0]) and type(row[0]) is tuple for key, row in contract._TUPLE_PROOFS.items()))
