import copy
import json
import math
import unittest
import torch
from action_units_v2 import digest
from .test_audit_support import schema
from .integer_transport import encode_integer_observations, restore_integer_observations
from .distributions import Categorical
from .trace import TraceSession


def program(value): return [{'op': 'fixture', 'params': {'value': value}}]


def resign(packet):
    packet['transport_sha256'] = digest({k: v for k, v in packet.items() if k != 'transport_sha256'})
    return packet


class IntegerTransportTests(unittest.TestCase):
    def test_integral_float_preserves_type_and_binary64_without_touching_original(self):
        original = program(7.0); before = json.dumps(original)
        packet = encode_integer_observations(original, schema())
        self.assertIs(type(packet['semantic_calls'][0]['params']['value']), int)
        packet = json.loads(json.dumps(packet))
        restored = restore_integer_observations(packet, schema(), original_program_sha256=digest(original))
        self.assertIs(type(restored[0]['params']['value']), float)
        self.assertEqual(restored[0]['params']['value'].hex(), (7.0).hex())
        self.assertEqual(json.dumps(original), before)

    def test_signed_zero_and_large_exact_float_keep_original_representation(self):
        for value in (-0.0, 0.0, float(2**60)):
            definition = schema(); definition['$defs']['call']['oneOf'][0]['properties']['params']['properties']['value']['maximum'] = 2**61
            packet = encode_integer_observations(program(value), definition)
            restored = restore_integer_observations(packet, definition, original_program_sha256=digest(program(value)))
            self.assertEqual(restored[0]['params']['value'].hex(), value.hex())

    def test_typed_aliases_have_one_semantic_event_and_same_reference_replay(self):
        logits = torch.tensor([.2, -.1], dtype=torch.float64, requires_grad=True)
        distribution = Categorical([0, 7], logits)
        receipts = []
        for value in (7, 7.0):
            packet = encode_integer_observations(program(value), schema())
            trace = TraceSession('a'*64, 'b'*64, anchor=logits.sum())
            event = packet['semantic_calls'][0]['params']['value']
            trace.decision('fixture/value', 'V', distribution, observed=event, teacher_forced=True)
            receipts.append(trace.finish())
            self.assertEqual(float(trace.scores()['whole_log_prob'].detach()), float(distribution.log_prob(7).detach()))
        self.assertEqual(receipts[0], receipts[1])
        reference = TraceSession('a'*64, 'c'*64, anchor=logits.sum(), replay=receipts[0])
        reference.decision('fixture/value', 'V', Categorical([0, 7], torch.zeros(2)))
        reference.finish()

    def test_continuous_integer_looking_float_is_not_retyped(self):
        definition = schema('number'); original = program(7.0)
        packet = encode_integer_observations(original, definition)
        self.assertEqual(packet['integer_float_representations'], [])
        self.assertIs(type(packet['semantic_calls'][0]['params']['value']), float)
        self.assertEqual(restore_integer_observations(packet, definition, original_program_sha256=digest(original)), original)

    def test_bool_fraction_nonfinite_or_unknown_field_is_refused(self):
        for value in (True, 1.5, math.nan, math.inf):
            with self.assertRaises(ValueError): encode_integer_observations(program(value), schema())
        original = program(7.0); original[0]['params']['extra'] = 1
        with self.assertRaises(ValueError): encode_integer_observations(original, schema())

    def test_bound_source_schema_or_receipt_changes_are_refused(self):
        packet = encode_integer_observations(program(7.0), schema())
        for bad in ('d'*64, digest(program(7))):
            with self.assertRaises(ValueError): restore_integer_observations(packet, schema(), original_program_sha256=bad)
        changed = schema(); changed['description'] = 'different frozen grammar'
        with self.assertRaises(ValueError): restore_integer_observations(packet, changed, original_program_sha256=digest(program(7.0)))
        packet['semantic_calls'][0]['params']['value'] = 8
        with self.assertRaises(ValueError): restore_integer_observations(packet, schema(), original_program_sha256=digest(program(7.0)))

    def test_missing_duplicate_noncanonical_or_wrong_path_sidecar_is_refused(self):
        original = program(7.0); good = encode_integer_observations(original, schema())
        cases = []
        p = copy.deepcopy(good); p['integer_float_representations'] = []; cases.append(p)
        p = copy.deepcopy(good); p['integer_float_representations'] *= 2; cases.append(p)
        p = copy.deepcopy(good); p['integer_float_representations'][0]['path'][-1] = 'absent'; cases.append(p)
        p = copy.deepcopy(good); p['integer_float_representations'][0]['binary64_hex'] = '0x1.cp+2'; cases.append(p)
        for packet in cases:
            with self.assertRaises(ValueError): restore_integer_observations(resign(packet), schema(), original_program_sha256=digest(original))

    def test_noninteger_schema_sidecar_cannot_claim_a_second_event(self):
        definition = schema('number'); packet = encode_integer_observations(program(7.0), definition)
        packet['semantic_calls'][0]['params']['value'] = 7
        packet['integer_float_representations'] = [{'path': [0, 'params', 'value'], 'binary64_hex': (7.0).hex()}]
        with self.assertRaises(ValueError): restore_integer_observations(resign(packet), definition, original_program_sha256=digest(program(7.0)))
