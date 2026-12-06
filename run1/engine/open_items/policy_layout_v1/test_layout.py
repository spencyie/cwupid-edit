import copy
import itertools
import json
from pathlib import Path
import unittest
import torch
from action_units_v2 import digest
from policy_probability_v1 import Categorical
from policy_symbols_v1 import encode_mask_symbols
from policy_decoder_v1 import HeadSpec, OperationSpec, QueryKey, SharedDecoder, DecoderConfig
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as raster_tests
from . import SchemaLayout, FieldSetDomain, encode_program_slots, restore_program_slots

EVIDENCE = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


def schema(): return json.loads((EVIDENCE/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']


def calls():
    result = raster_tests.structural(); result[0]['params']['name'] = 'global'
    return result+[
        {'op': 'hsl', 'params': {'HueAdjustmentRed': 7., 'SaturationAdjustmentBlue': -3., 'target': 'global'}},
        {'op': 'exposure', 'params': {'Exposure2012': -.0}},
        {'op': 'local_toning', 'params': {'target': 'global', 'LocalToningHue': 42.,
            'LocalToningSaturation': .22, 'CorrectionAmount': .2}},
        {'op': 'local_hue', 'params': {'target': 'global', 'LocalHue': .1, 'CorrectionAmount': .7}}]


class LayoutTests(unittest.TestCase):
    def test_actual_schema_has_all_440_distinct_legal_root_slots(self):
        layout = SchemaLayout(schema())
        self.assertEqual(len(layout.slots), 440); self.assertEqual(len(set(layout.slots)), 440)
        self.assertEqual(layout.slots[:16], tuple(('mask', i) for i in range(16)))
        self.assertIn(('warp', -1), layout.slots); self.assertNotIn(('warp', 0), layout.slots)
        self.assertIn(('local_hue', 0), layout.slots); self.assertNotIn(('local_hue', -1), layout.slots)
        self.assertNotIn(('mask', -1), layout.slots)
        self.assertEqual(set(layout.subsets), {a['properties']['op']['const'] for a in
            schema()['$defs']['call']['oneOf'] if 'anyOf' in a['properties']['params']})

    def test_field_subset_index_is_bijective_without_probability_factorization(self):
        domain = FieldSetDomain(('a', 'b', 'c', 'd')); self.assertEqual(domain.categories, 15)
        seen = set()
        for bits in itertools.product((False, True), repeat=4):
            if any(bits):
                fields = tuple(f for f, present in zip(domain.fields, bits) if present)
                code = domain.encode(fields); self.assertEqual(domain.decode(code), fields); seen.add(code)
        self.assertEqual(seen, set(range(15)))
        self.assertEqual(domain.encode(('d', 'a')), domain.encode(('a', 'd')))
        with self.assertRaises(ValueError): domain.encode(())
        with self.assertRaises(ValueError): domain.encode(('a', 'a'))
        with self.assertRaises(ValueError): domain.encode(('unknown',))
        with self.assertRaises(ValueError): domain.decode(True)
        with self.assertRaises(ValueError): domain.decode(15)

    def test_complete_general_subset_categorical_retains_nonadditive_joint_logits(self):
        domain = FieldSetDomain(('a', 'b', 'c'))
        values = domain.categorical_values(max_categories=7)
        logits = torch.tensor([.2, -.1, 1.7, -.8, .3, .6, -1.], dtype=torch.float64, requires_grad=True)
        distribution = Categorical(values, logits)
        self.assertAlmostEqual(float(sum(distribution.log_prob(v).exp() for v in values).detach()), 1., places=14)
        # For additive log weights, these two same-multiplicity products agree.
        # Independent seven-way logits need not obey that restriction.
        a = distribution.log_prob(('a',))+distribution.log_prob(('b', 'c'))
        b = distribution.log_prob(('b',))+distribution.log_prob(('a', 'c'))
        self.assertGreater(float((a-b).abs().detach()), .1)
        (-distribution.log_prob(('a', 'b'))).backward(); self.assertTrue(torch.isfinite(logits.grad).all())

    def test_large_schema_support_is_implicit_and_meta_cost_is_honest(self):
        layout = SchemaLayout(schema()); domain = layout.subsets['hsl']
        self.assertEqual(len(domain.fields), 24); self.assertEqual(domain.categories, 16777215)
        with self.assertRaises(ValueError): domain.categorical_values(max_categories=100000)
        with torch.device('meta'): head = torch.nn.Linear(1024, domain.categories)
        count = sum(p.numel() for p in head.parameters()); cost = domain.flat_head_cost(1024)
        self.assertEqual(count, 17196645375); self.assertEqual(cost['parameters_with_bias'], count)
        self.assertTrue(all(p.is_meta for p in head.parameters()))
        self.assertEqual(domain.decode(domain.encode(domain.fields)), domain.fields)
        LayoutTests.head_cost_report = {op: d.flat_head_cost(1024) for op, d in sorted(layout.subsets.items())}

    def test_slot_projection_restores_original_order_names_values_and_signed_zero(self):
        layout = SchemaLayout(schema()); original = calls(); before = copy.deepcopy(original)
        packet = encode_program_slots(original, layout)
        self.assertEqual(restore_program_slots(packet, layout, original_program_sha256=digest(original)), original)
        self.assertEqual(original, before); self.assertEqual(digest(original), digest(before))
        restored = restore_program_slots(packet, layout, original_program_sha256=digest(original))
        self.assertEqual(restored[2]['params']['Exposure2012'].hex(), (-.0).hex())
        field_set = next(f for f in packet['field_sets'] if f['operation'] == 'hsl')
        self.assertEqual(field_set['fields'], ['HueAdjustmentRed', 'SaturationAdjustmentBlue'])
        bound = {x['call']['op']: layout.slots[x['slot']] for x in packet['slots']}
        self.assertEqual(bound['mask'], ('mask', 0)); self.assertEqual(bound['exposure'], ('exposure', -1))
        self.assertEqual(bound['hsl'], ('hsl', 0))
        self.assertNotEqual(packet['original_slot_order'], sorted(packet['original_slot_order']))

    def test_rehashed_order_slot_field_or_symbol_corruption_cannot_restore(self):
        layout = SchemaLayout(schema()); original = calls(); good = encode_program_slots(original, layout)
        for mutation in ('order', 'slot', 'field', 'name'):
            bad = copy.deepcopy(good)
            if mutation == 'order': bad['original_slot_order'] = list(reversed(bad['original_slot_order']))
            elif mutation == 'slot': bad['slots'][0]['slot'] += 1
            elif mutation == 'field': bad['field_sets'][0]['category'] += 1
            else: bad['mask_symbol_metadata']['original_names_by_slot'] = ['other']
            bad['projection_sha256'] = digest({k: v for k, v in bad.items() if k != 'projection_sha256'})
            with self.assertRaises(ValueError): restore_program_slots(bad, layout, original_program_sha256=digest(original))

    def test_original_invalid_support_and_duplicates_are_not_repaired(self):
        layout = SchemaLayout(schema())
        for original in ([{'op': 'exposure', 'params': {'Exposure2012': .2}}]*2,
                [{'op': 'local_hue', 'params': {'LocalHue': .1, 'CorrectionAmount': 1.}}],
                [{'op': 'hsl', 'params': {}}],
                [{'op': 'warp', 'params': {'target': 'a', 'quad': [[0, 0], [1, 0], [1, 1], [0, 1]]}}]):
            with self.assertRaises(ValueError): encode_program_slots(original, layout)

    def test_schema_mutation_and_unsupported_anyof_are_refused(self):
        layout = SchemaLayout(schema()); layout.schema['title'] = 'changed'
        with self.assertRaises(ValueError): encode_program_slots([], layout)
        changed = schema(); wb = next(c for c in changed['$defs']['call']['oneOf'] if c['properties']['op']['const'] == 'wb')
        wb['properties']['params']['anyOf'][0]['required'].append('IncrementalTint')
        with self.assertRaises(ValueError): SchemaLayout(changed)
        layout = SchemaLayout(schema()); layout._indices[('warp', -1)] += 1
        with self.assertRaises(ValueError): layout.verify()

    def test_every_root_slot_really_enters_one_parallel_neural_pass(self):
        layout = SchemaLayout(schema()); operations = tuple(OperationSpec(op, d['global'], d['local']) for op, d in sorted(layout.operations.items()))
        c = DecoderConfig(memory_width=12, memory_layers=(0, 2), width=16, layers=2,
            attention_heads=4, feedforward_width=64, operations=operations, heads=(HeadSpec('presence', 'presence', ('S',)),))
        torch.set_num_threads(1)
        with torch.random.fork_rng(): torch.manual_seed(123); decoder = SharedDecoder(c).double()
        queries = tuple(QueryKey('presence', op, target) for op, target in layout.slots)
        invocations = []; hooks = [b.register_forward_hook(lambda *args: invocations.append(1)) for b in decoder.blocks]
        try: output = decoder('S', (queries,), memory(), prefixes=((),))[0]
        finally:
            for hook in hooks: hook.remove()
        self.assertEqual(len(output), 440); self.assertEqual(len(invocations), 2)
        self.assertTrue(all(tuple(o.shape) == (1,) and bool(torch.isfinite(o).all()) for o in output))
        (-sum(c.heads[0].distribution(raw).log_prob(False) for raw in output)).backward()
        self.assertGreater(float(decoder.output_heads[0].weight.grad.abs().sum()), 0.)
        LayoutTests.root_pass_report = {'schema_root_slots': len(queries), 'neural_passes': 1,
            'shared_blocks_per_pass': len(invocations), 'scope': 'root presence only, random tiny CPU weights',
            'subset_descendant_sampling_in_same_pass_implemented': False, 'optimizer_steps': 0}

    def test_actual_v9_render_is_unchanged_after_slot_roundtrip(self):
        import numpy as np
        raster_tests.RasterTests.setUpClass(); renderer = raster_tests.RasterTests.renderer
        original = calls(); layout = SchemaLayout(schema()); packet = encode_program_slots(original, layout)
        restored = restore_program_slots(packet, layout, original_program_sha256=digest(original))
        first, a = renderer.prepare(raster_tests.RasterTests.source).render(original)
        second, b = renderer.prepare(raster_tests.RasterTests.source).render(restored)
        self.assertTrue(np.array_equal(first, second)); self.assertEqual(a['model_calls'], b['model_calls'])
        self.assertEqual(digest(encode_mask_symbols(restored, layout.schema)), digest(encode_mask_symbols(original, layout.schema)))
