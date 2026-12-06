"""Tiny random CPU neural mechanics; no photographs, pretrained weights or updates."""
import copy
import json
from pathlib import Path
import unittest

import torch
from action_units_v2 import digest
from policy_decoder_v1 import MemoryBank, SharedDecoder, frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_numeric_v1 import DecoderNumericalProfile, DecoderNumericalHeld
from policy_mask_geometry_events_v1.geometry import prototypes
from policy_mask_structure_events_v1 import StructureRegistry, project_structure, run_structure
from . import (StructureDecoderHeld, potential_queries, resource_bounds,
               run_structure_decoder, structure_config)


class StructureDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema = json.loads((root/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']
        cls.source = digest('synthetic source')
        torch.set_num_threads(1)

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(1031)
            return SharedDecoder(structure_config(self.schema, memory_width=12, memory_layers=(0, 2),
                                 width=16, layers=2, attention_heads=4, feedforward_width=64)).double().eval()

    def run_model(self, decoder, bank, **kwargs):
        options = dict(expected_source_sha256=self.source, **resource_bounds(self.schema),
                       max_fingerprint_bytes=2**24,
                       numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()))
        options.update(kwargs)
        return run_structure_decoder(decoder, bank, self.schema, **options)

    def force(self, model, values):
        with torch.no_grad():
            for name, value in values.items():
                index = model._heads[name]; head = model.config.heads[index]
                model.output_heads[index].weight.zero_()
                model.output_heads[index].bias.fill_(-80.)
                model.output_heads[index].bias[head.values.index(value)] = 80.

    def test_every_native_kind_and_field_omission_uses_one_target_independent_S_pass(self):
        model = self.model(); specs = prototypes(); seen = []
        hook = model.register_forward_hook(lambda m, args, out: seen.append(args[0]))
        try:
            result = self.run_model(model, memory(), teacher_specs=specs)
        finally:
            hook.remove()
        self.assertEqual(seen, ['S', 'T1'])
        self.assertEqual(result['structure'], project_structure(specs, self.schema))
        self.assertEqual(len(result['plans'][0]['queries']), 241)
        self.assertEqual(result['plans'][0]['prior_events'], [])
        self.assertFalse(result['whole_action_policy_implemented'])
        self.assertTrue(result['node_conditioned_dab_field_parameters'])

    def test_depth_four_uses_one_forward_per_level_and_pools_all_T_events(self):
        spec = prototypes()[1]
        for mode in ('add', 'subtract', 'intersect', 'add'):
            spec = {'kind': 'combine', 'components': [{'mode': mode, 'spec': spec}], 'opacity': .7}
        model = self.model(); seen = []
        hook = model.register_forward_hook(lambda m, args, out: seen.append(args[0]))
        try:
            result = self.run_model(model, memory(), teacher_specs=[spec])
        finally:
            hook.remove()
        self.assertEqual(seen, ['S', 'T1', 'T2', 'T3', 'T4'])
        self.assertEqual(set(result['scores']['stage_nll']), {'S', 'T'})
        self.assertEqual([len(p['queries']) for p in result['plans']], [241, 16, 16, 16, 14])
        self.assertEqual(result['structure'], project_structure([spec], self.schema))
        for plan in result['plans']:
            self.assertTrue(all(('S','T1','T2','T3','T4').index(p['stage']) <
                                ('S','T1','T2','T3','T4').index(plan['stage']) for p in plan['prior_events']))

    def test_current_structure_and_G_values_do_not_select_S_query_plan_or_outputs(self):
        model = self.model(); bank = memory()
        a = self.run_model(model, bank, teacher_specs=[prototypes()[0]])
        b = self.run_model(model, bank, teacher_specs=prototypes()[:4])
        self.assertEqual(a['plans'][0], b['plans'][0])
        for x, y in zip(a['stage_raws']['S'], b['stage_raws']['S']):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        changed = copy.deepcopy(prototypes()[:4]); changed[0]['zero'] = [.13, .87]
        changed[2]['dabs'][0]['point'] = [.23, .67]
        c = self.run_model(model, bank, teacher_specs=changed)
        self.assertEqual(b['trace'], c['trace'])

    def test_committed_prior_structure_changes_T_inputs_and_outputs(self):
        model = self.model(); bank = memory()
        leaf = prototypes()[0]
        a = {'kind': 'combine', 'components': [{'mode': 'add', 'spec': leaf}], 'invert': False}
        b = copy.deepcopy(a); b['invert'] = True
        left = self.run_model(model, bank, teacher_specs=[a])
        right = self.run_model(model, bank, teacher_specs=[b])
        self.assertNotEqual(left['plans'][1]['prior_events'], right['plans'][1]['prior_events'])
        self.assertGreater(max(float((x-y).detach().abs().max()) for x,y in
                               zip(left['stage_raws']['T1'], right['stage_raws']['T1'])), 1e-8)

    def test_frozen_reference_has_own_forwards_storage_and_live_actor_derivatives(self):
        model = self.model(); reference = frozen_reference(model); bank = memory(grad=True)
        other = memory(role='reference', states=tuple(t.detach().clone() for t in bank.hidden_states))
        actual = self.run_model(model, bank, teacher_specs=prototypes()[:3])
        replay = self.run_model(reference, other, replay=actual)
        self.assertEqual(actual['trace'], replay['trace'])
        torch.testing.assert_close(actual['scores']['whole_log_prob'].detach(),
                                   replay['scores']['whole_log_prob'], atol=1e-12, rtol=1e-12)
        variables = (model.blocks[0].cross_attention.in_proj_weight,
                     model.output_heads[model._heads['node_kind']].weight,
                     bank.hidden_states[0], bank.hidden_states[2])
        grads = torch.autograd.grad(actual['scores']['sft_loss'], variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0 for g in grads))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(model.fingerprint(max_tensor_bytes=2**24), actual['decoder_fingerprint_before'])
        self.assertFalse(replay['scores']['whole_log_prob'].requires_grad)

    def test_zero_mask_sample_scores_only_count_despite_all_potential_outputs(self):
        model = self.model(); self.force(model, {'mask_count': 0})
        result = self.run_model(model, memory(), generator=torch.Generator().manual_seed(1032))
        self.assertEqual(result['structure'], {'mask_count': 0, 'nodes': []})
        self.assertEqual(result['scores']['stage_event_counts'], {'S': 1})
        self.assertEqual(result['neural_passes'], 1)
        self.assertEqual(len(result['plans'][0]['queries']), 241)

    def test_impossible_count_stops_before_dab_fields_and_any_T_forward(self):
        model = self.model()
        self.force(model, {'mask_count': 16, 'node_kind': 'brush',
                           'fields_brush': (), 'count_brush': 1024})
        # Keep both owners alive: freed historical pointers can be reused by
        # fresh allocations and must not masquerade as borrowed live storage.
        actor_bank = memory(); reference_bank = memory(role='reference')
        self.assertIsNot(actor_bank, reference_bank)
        actor_storage = {t.untyped_storage().data_ptr() for t in (*actor_bank.hidden_states, actor_bank.attention_mask)}
        reference_storage = {t.untyped_storage().data_ptr() for t in (*reference_bank.hidden_states, reference_bank.attention_mask)}
        self.assertTrue(actor_storage.isdisjoint(reference_storage))
        actual = self.run_model(model, actor_bank, generator=torch.Generator().manual_seed(1033))
        reference = self.run_model(frozen_reference(model), reference_bank, replay=actual)
        self.assertEqual(actual['terminal'], 'stopped')
        self.assertEqual(actual['scores']['stage_event_counts'], {'S': 49})
        self.assertEqual(actual['neural_passes'], 1)
        self.assertEqual(actual['trace'], reference['trace'])
        self.assertEqual(actual['trace']['steps'][-1]['packet']['minimum_points'], 16384)
        self.assertTrue(all(row['dab_fields'] == [] for row in actual['structure']['nodes']))

    def test_all_1024_brush_records_keep_distinct_events_with_node_shared_parameters(self):
        model = self.model()
        spec = {'kind': 'brush', 'dabs': [{'point': [.2, .3], 'radius': .01,
                                         **({'opacity': .5} if i%2 else {})} for i in range(1024)]}
        result = self.run_model(model, memory(), teacher_specs=[spec])
        self.assertEqual(result['scores']['stage_event_counts'], {'S': 1028})
        self.assertEqual(len(result['structure']['nodes'][0]['dab_fields']), 1024)
        events = [s for s in result['trace']['steps'] if s['kind'] == 'event']
        self.assertEqual(len({s['path'] for s in events}), 1028)
        self.assertEqual(sum(q['head'] == 'dab_fields' for q in result['plans'][0]['queries']), 16)

    def test_zero_neural_heads_match_existing_independent_scalar_law_scores(self):
        model = self.model()
        with torch.no_grad():
            for head in model.output_heads:
                head.weight.zero_(); head.bias.zero_()
        specs = prototypes(); result = self.run_model(model, memory(), teacher_specs=specs)
        registry = StructureRegistry(self.schema)
        oracle = run_structure(registry, registry.zero_bank(), teacher_specs=specs)
        self.assertEqual(result['structure'], oracle['structure'])
        torch.testing.assert_close(result['scores']['whole_log_prob'], oracle['scores']['whole_log_prob'], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(result['scores']['sft_loss'], oracle['scores']['sft_loss'], atol=1e-12, rtol=1e-12)
        self.assertEqual(result['scores']['stage_event_counts'], oracle['scores']['stage_event_counts'])

    def test_full_native_resource_bounds_hold_before_forward_or_RNG(self):
        model = self.model(); seen = []; gen = torch.Generator().manual_seed(3)
        before = gen.get_state().clone()
        hook = model.register_forward_hook(lambda *args: seen.append(1))
        try:
            for name in ('max_stage_queries', 'max_prefix_events'):
                with self.assertRaises(StructureDecoderHeld):
                    self.run_model(model, memory(), generator=gen, **{name: 1})
        finally:
            hook.remove()
        self.assertEqual(seen, [])
        self.assertTrue(torch.equal(before, gen.get_state()))

    def test_source_context_and_borrowed_reference_memory_reject_before_forward(self):
        model = self.model(); bank = memory(); actual = self.run_model(model, bank, teacher_specs=[])
        reference = frozen_reference(model)
        borrowed = memory(role='reference', states=bank.hidden_states)
        with self.assertRaises(StructureDecoderHeld):
            self.run_model(reference, borrowed, replay=actual)
        seen = []; hook = model.register_forward_hook(lambda *args: seen.append(1))
        try:
            with self.assertRaises(StructureDecoderHeld):
                self.run_model(model, memory(), teacher_specs=[], expected_source_sha256=digest('different source'))
            other = memory()
            changed = MemoryBank(other.hidden_states, other.attention_mask, role='editor',
                                 component_sha256=other.component_sha256,
                                 context_sha256=digest('different context'), source_sha256=self.source)
            with self.assertRaises(ValueError):
                self.run_model(model, changed, replay=actual)
        finally:
            hook.remove()
        self.assertEqual(seen, [])

    def test_invalid_teacher_and_changed_numerical_profile_hold_before_forward(self):
        model = self.model(); seen = []; hook = model.register_forward_hook(lambda *args: seen.append(1))
        flag = torch.backends.mha.get_fastpath_enabled()
        profile = DecoderNumericalProfile(mha_fastpath_enabled=flag)
        try:
            with self.assertRaises(ValueError):
                self.run_model(model, memory(), teacher_specs=[{'kind': 'linear'}])
            torch.backends.mha.set_fastpath_enabled(not flag)
            with self.assertRaises(DecoderNumericalHeld):
                self.run_model(model, memory(), teacher_specs=[], numerical_profile=profile)
        finally:
            hook.remove(); torch.backends.mha.set_fastpath_enabled(flag)
        self.assertEqual(seen, [])

    def test_nonfinite_unselected_head_holds_before_any_S_sampling(self):
        model = self.model(); gen = torch.Generator().manual_seed(4); before = gen.get_state().clone()
        def corrupt(m, args, output):
            rows = list(output[0]); rows[-1] = rows[-1]*float('nan')
            return (tuple(rows),)
        hook = model.register_forward_hook(corrupt)
        try:
            with self.assertRaises(StructureDecoderHeld):
                self.run_model(model, memory(), generator=gen)
        finally:
            hook.remove()
        self.assertTrue(torch.equal(before, gen.get_state()))

    def test_plan_frontier_requires_unique_actual_depth_addresses(self):
        registry = StructureRegistry(self.schema)
        for frontier in ([(0, ()), (0, ())], [(0, (1,))], [(-1, ())]):
            with self.assertRaises(StructureDecoderHeld):
                potential_queries(registry, 'S', frontier)


if __name__ == '__main__':
    unittest.main()
