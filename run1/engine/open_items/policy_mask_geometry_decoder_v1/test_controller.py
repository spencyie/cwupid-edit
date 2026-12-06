"""Tiny random decoder/mathematical memory only; no pretrained/photo inference."""
import copy,json
from pathlib import Path
import unittest
import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder,frozen_reference,observe_rasters,MemoryBank
from policy_decoder_numeric_v1 import DecoderNumericalProfile,DecoderNumericalHeld
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_mask_geometry_events_v1.geometry import prototypes
from . import geometry_config,run_geometry,ConditionalGeometryHeld


class JointGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema=json.loads((p/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']
        cls.source_sha=digest('synthetic source')

    def model(self):
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(822)
            return SharedDecoder(geometry_config(self.schema,memory_width=12,memory_layers=(0,2),
                width=16,layers=2,attention_heads=4,feedforward_width=64)).double().eval()

    def collect(self,model,bank,specs,**kwargs):
        defaults={'expected_source_sha256':self.source_sha,'max_G_queries':512,
            'max_prefix_events':512,'max_fingerprint_bytes':2**24,'teacher_forced':True,
            'numerical_profile':DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled())}
        defaults.update(kwargs)
        return run_geometry(model,bank,specs,self.schema,**defaults)

    def test_all_native_mask_roots_use_exactly_one_shared_G_forward(self):
        model=self.model();calls=[];hook=model.register_forward_hook(lambda m,args,out:calls.append(args[0]))
        specs=prototypes();before=digest(specs)
        try:result=self.collect(model,memory(),specs)
        finally:hook.remove()
        self.assertEqual(calls,['G']);self.assertEqual(result['neural_passes'],1)
        self.assertEqual(digest(result['specs']),before);self.assertEqual(digest(specs),before)
        self.assertEqual(len(result['mask_calls']),8)
        self.assertEqual(result['scores']['scored_events'],result['G_queries'])
        self.assertFalse(result['S_T_probability_implemented']);self.assertTrue(result['actual_raster_required_before_V'])
        JointGeometryTests.all_report={k:result[k] for k in ['G_queries','literal_prefix_events','physical_points','neural_passes',
            'conditional_on_fixed_structure','S_T_probability_implemented','full_neural_grammar_qualified','stage_aggregation']}

    def test_independent_frozen_reference_replay_has_live_actor_derivatives_without_updates(self):
        model=self.model();reference=frozen_reference(model);bank=memory(grad=True)
        other=memory(role='reference',states=tuple(t.detach().clone() for t in bank.hidden_states))
        specs=prototypes()[:3];actual=self.collect(model,bank,specs)
        replay=self.collect(reference,other,specs,teacher_forced=False,replay=actual)
        self.assertEqual(actual['trace'],replay['trace'])
        torch.testing.assert_close(actual['scores']['whole_log_prob'].detach(),replay['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        self.assertFalse(replay['scores']['sft_loss'].requires_grad)
        target=model.blocks[0].cross_attention.in_proj_weight
        gradients=torch.autograd.grad(actual['scores']['sft_loss'],(target,bank.hidden_states[0],bank.hidden_states[2]))
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in gradients))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(t.grad is None for t in bank.hidden_states))
        self.assertEqual(model.fingerprint(max_tensor_bytes=2**24),actual['decoder_fingerprint_before'])
        self.assertFalse(any(a.data_ptr()==b.data_ptr() for a,b in zip(bank.hidden_states,other.hidden_states)))

    def test_current_G_target_values_cannot_change_structural_features_or_raw_logits(self):
        model=self.model();bank=memory();a=[prototypes()[1],prototypes()[2]];b=copy.deepcopy(a)
        b[0]['center']=[.1,.9];b[0]['angle']=7.;b[1]['dabs'][0]['erase']=True
        first=self.collect(model,bank,a);second=self.collect(model,bank,b)
        self.assertEqual(first['geometry_condition_sha256'],second['geometry_condition_sha256'])
        self.assertEqual(first['geometry_condition']['literal_structural_prefix'],second['geometry_condition']['literal_structural_prefix'])
        for left,right in zip(first['raws'],second['raws']):torch.testing.assert_close(left,right,atol=1e-13,rtol=1e-13)
        self.assertNotEqual(digest(first['specs']),digest(second['specs']))

    def test_committed_inversion_changes_context_and_G_outputs(self):
        model=self.model();bank=memory();a=[prototypes()[1]];b=copy.deepcopy(a);b[0]['invert']=True
        first=self.collect(model,bank,a);second=self.collect(model,bank,b)
        self.assertNotEqual(first['geometry_condition_sha256'],second['geometry_condition_sha256'])
        self.assertGreater(max(float((x-y).detach().abs().max()) for x,y in zip(first['raws'],second['raws'])),1e-8)

    def test_unequal_mask_lengths_pool_all_G_events_before_stage_averaging(self):
        model=self.model();bank=memory();specs=[prototypes()[4],prototypes()[2]]
        joint=self.collect(model,bank,specs);registry=GeometryRegistry(self.schema);parts=[];offset=0
        for slot,spec in enumerate(specs):
            prepared=registry.prepare(spec,mask_slot=slot);n=len(prepared.widths)
            part=prepared.run(joint['raws'][offset:offset+n],conditioning_sha256=digest('fixed scalar pooling fixture'),
                distribution_identity_sha256=digest('same actual joint raw heads'),teacher_values=prepared.original_values)
            offset+=n;parts.append(part['scores'])
        total=sum(p['scored_events'] for p in parts)
        weighted=sum(p['sft_loss']*p['scored_events'] for p in parts)/total
        torch.testing.assert_close(joint['scores']['sft_loss'],weighted,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(joint['scores']['whole_log_prob'],sum(p['whole_log_prob'] for p in parts),atol=1e-12,rtol=1e-12)
        self.assertGreater(abs(float((joint['scores']['sft_loss']-sum(p['sft_loss'] for p in parts)).detach())),1e-4)
        JointGeometryTests.pool_report={'mask_scored_events':[p['scored_events'] for p in parts],
            'pooled_scored_events':total,'stage_G_mean_pooled_before_averaging':True,
            'per_mask_mean_sum_is_not_used':True,'whole_log_probability_additive':True}

    def test_empty_geometry_has_no_neural_or_probability_event(self):
        model=self.model();seen=[];hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:result=self.collect(model,memory(),[],max_G_queries=0,max_prefix_events=0)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertEqual(result['neural_passes'],0)
        self.assertEqual(result['scores']['scored_events'],0);self.assertEqual(result['trace']['steps'],[])
        self.assertEqual(float(result['scores']['whole_log_prob'].detach()),0.)
        self.assertEqual(result['mask_calls'],[])

    def test_query_prefix_and_whole_physical_bounds_refuse_before_model(self):
        model=self.model();seen=[];hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            for kwargs in ({'max_G_queries':1},{'max_prefix_events':1}):
                with self.assertRaises(ConditionalGeometryHeld):self.collect(model,memory(),prototypes(),**kwargs)
            brush={'kind':'brush','dabs':[{'point':[0,0],'radius':.01} for _ in range(1024)]}
            with self.assertRaises(ConditionalGeometryHeld):
                self.collect(model,memory(),[brush,brush],max_G_queries=10000,max_prefix_events=10000)
        finally:hook.remove()
        self.assertEqual(seen,[])

    def test_source_context_and_reference_graph_bindings_hold_before_replay_forward(self):
        model=self.model();bank=memory();specs=prototypes()[:2];result=self.collect(model,bank,specs)
        seen=[];hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            with self.assertRaises(ConditionalGeometryHeld):
                self.collect(model,bank,specs,expected_source_sha256=digest('wrong source'))
            original=memory()
            other=MemoryBank(tuple(t.clone() for t in original.hidden_states),original.attention_mask.clone(),
                role='editor',component_sha256=original.component_sha256,context_sha256=digest('different context'),
                source_sha256=original.source_sha256)
            with self.assertRaises(ValueError):self.collect(model,other,specs,teacher_forced=False,replay=result)
        finally:hook.remove()
        self.assertEqual(seen,[])
        reference=frozen_reference(model);ref_graph=memory(role='reference',grad=True)
        with self.assertRaises(ConditionalGeometryHeld):self.collect(reference,ref_graph,specs)

    def test_native_mathematical_rasters_match_teacher_controls_after_materialization(self):
        fixtures.RasterTests.setUpClass();model=self.model();specs=prototypes();source=fixtures.RasterTests.source
        bank=memory(source=fixtures.RasterTests.source_sha)
        result=self.collect(model,bank,specs,expected_source_sha256=fixtures.RasterTests.source_sha)
        renderer=fixtures.RasterTests.renderer
        observed=observe_rasters(renderer,source,result['mask_calls'],expected_renderer_sha256=digest(renderer.identity)).body
        expected_calls=[{'op':'mask','params':{'name':chr(97+i),'spec':spec}} for i,spec in enumerate(specs)]
        _,receipt=renderer.prepare(source).render(expected_calls)
        for row in observed['masks']:
            self.assertEqual(row['canonical_mask_sha256'],receipt['masks'][row['name']]['canonical_mask_sha256'])
            self.assertEqual(row['runtime_receipt']['native_mask_sha256'],receipt['masks'][row['name']]['native_mask_sha256'])
        self.assertEqual(result['source_photo_calls'],0)

    def test_depth_four_literal_topology_still_needs_one_G_forward(self):
        spec=prototypes()[2]
        for mode in ('add','subtract','intersect','add'):
            spec={'kind':'combine','components':[{'mode':mode,'spec':spec}],'opacity':.7}
        model=self.model();result=self.collect(model,memory(),[spec])
        self.assertEqual(result['neural_passes'],1);self.assertEqual(digest(result['specs']),digest([spec]))
        self.assertEqual({p['stage'] for p in result['geometry_condition']['literal_structural_prefix']},
            {'S','T1','T2','T3','T4'})
        self.assertEqual(set(result['scores']['stage_event_counts']),{'G'})

    def test_one_conditional_sample_has_independent_reference_without_resampling(self):
        model=self.model();reference=frozen_reference(model);bank=memory();other=memory(role='reference')
        specs=prototypes();actual=self.collect(model,bank,specs,teacher_forced=False,generator=torch.Generator().manual_seed(823))
        replay=self.collect(reference,other,specs,teacher_forced=False,replay=actual)
        self.assertEqual(actual['trace'],replay['trace']);self.assertEqual(digest(actual['specs']),digest(replay['specs']))
        self.assertEqual(actual['neural_passes'],1)
        torch.testing.assert_close(actual['scores']['whole_log_prob'].detach(),replay['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)

    def test_numerical_profile_mismatch_or_cross_profile_replay_holds_before_forward(self):
        before=torch.backends.mha.get_fastpath_enabled();model=self.model();bank=memory();specs=prototypes()[:2]
        profile=DecoderNumericalProfile(mha_fastpath_enabled=before);actual=self.collect(model,bank,specs,numerical_profile=profile)
        seen=[];hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            torch.backends.mha.set_fastpath_enabled(not before)
            with self.assertRaises(DecoderNumericalHeld):self.collect(model,bank,specs,numerical_profile=profile)
            with self.assertRaises(ValueError):self.collect(model,bank,specs,teacher_forced=False,replay=actual)
        finally:hook.remove();torch.backends.mha.set_fastpath_enabled(before)
        self.assertEqual(seen,[])
