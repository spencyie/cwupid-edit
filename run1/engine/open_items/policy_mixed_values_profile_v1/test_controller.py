import copy,math,tempfile,time
from pathlib import Path
import unittest
import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder,frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_native_numeric_profile_v1 import test_controller as prior
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from . import mixed_fixed_config,project_mixed_original,run_mixed_fixed,MixedValuesHeld
from .controller import BOOLEAN_VALUES


class MixedValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):prior.NativeNumericTests.setUpClass.__func__(cls)
    @classmethod
    def tearDownClass(cls):prior.NativeNumericTests.tearDownClass.__func__(cls)
    def actor(self):
        with torch.random.fork_rng():
            torch.manual_seed(2719);return SharedDecoder(mixed_fixed_config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)).double().eval()
    def calls(self):
        return prior.NativeNumericTests.calls(self)+[{'op':'bw','params':{'ConvertToGrayscale':'True','GrayMixerRed':7,'GrayMixerBlue':-4.0}},
            {'op':'grain','params':{'GrainAmount':2.,'GrainSize':25.0,'GrainFrequency':50,'GrainSeed':2147483647.0}},
            {'op':'grain','params':{'GrainSeed':0,'target':'global'}}]
    def run_profile(self,actor,calls=None,*,reference=False,bank=None,renderer=None,**kwargs):
        options=dict(max_G_queries=6200,max_V_queries=2048,max_fixed_prefix_events=4096,max_V_prefix_events=10300,max_fingerprint_bytes=2**26,numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=False));options.update(kwargs)
        return run_mixed_fixed(actor,bank or memory(role='reference' if reference else 'editor',source=fixtures.RasterTests.source_sha),renderer or fixtures.RasterTests.renderer,fixtures.RasterTests.source,self.schema,fixed_calls=self.calls() if calls is None else calls,**options)
    def test_native_mixed_BW_grain_controls_roundtrip_types_aliases_and_exact_pixels(self):
        actor=self.actor();calls=self.calls();seen=[];hook=actor.register_forward_hook(lambda m,args,out:seen.append(args[0]))
        try:actual=self.run_profile(actor,teacher_forced=True)
        finally:hook.remove()
        with torch.no_grad():reference=self.run_profile(frozen_reference(actor),reference=True,replay=actual)
        self.assertEqual(seen,['G','V']);self.assertEqual(actual['V_queries'],45);self.assertEqual(digest(actual['restored_original_calls']),digest(calls));self.assertEqual(actual['trace'],reference['trace']);torch.testing.assert_close(actual['scores']['whole_log_prob'],reference['scores']['whole_log_prob'],atol=0,rtol=0)
        a,_=fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(calls);b,_=fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(actual['program']);np.testing.assert_array_equal(a,b)
        self.assertIs(type(actual['restored_original_calls'][-2]['params']['GrainSeed']),float);self.assertIs(type(actual['program'][-2]['params']['GrainSeed']),int)
        MixedValueTests.joint_report={'conditional_operations':22,'G_queries':actual['G_queries'],'V_queries':45,'passes_each_role':2,'whole_original_types_order_aliases_and_native_pixels_exact':True,'own_reference_LP_delta':0.,'integer_seed_float_presentation_restored':True,'full_selection_policy_qualified':False}
    def test_boolean_and_string_flag_forms_are_distinct_complete_scored_support(self):
        actor=self.actor();head=actor.config.heads[actor._heads['bw__ConvertToGrayscale']];self.assertEqual(head.values,BOOLEAN_VALUES);law=head.distribution(torch.tensor([-.4,.2,.7,-.1],dtype=torch.float64))
        self.assertAlmostEqual(float(sum(law.log_prob(v).exp() for v in BOOLEAN_VALUES)),1.,places=13)
        images={}
        for flag in BOOLEAN_VALUES:
            calls=[{'op':'bw','params':{'ConvertToGrayscale':flag,'GrayMixerRed':7}}];actual=self.run_profile(actor,calls,teacher_forced=True)
            self.assertEqual(digest(actual['restored_original_calls']),digest(calls));images[digest(flag)]=fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(calls)[0]
        np.testing.assert_array_equal(images[digest(True)],images[digest('True')]);np.testing.assert_array_equal(images[digest(False)],images[digest('False')])
        MixedValueTests.boolean_report={'literal_public_values':[False,True,'False','True'],'categories':4,'total_mass':float(sum(law.log_prob(v).exp() for v in BOOLEAN_VALUES)),'native_bool_string_equivalence_does_not_merge_original_actions':True}
    def test_full_seed_integer_interval_is_fixed_uniform_and_not_rounded_or_learned(self):
        actor=self.actor();head=actor.config.heads[actor._heads['grain__GrainSeed']];self.assertEqual(head.output_width,0);law=head.distribution(torch.empty(0,dtype=torch.float64))
        for value in (0,1,2147483647):self.assertAlmostEqual(float(law.log_prob(value)),-math.log(2**31),places=13)
        for value in (-1,2147483648):self.assertTrue(bool(torch.isneginf(law.log_prob(value))))
        with self.assertRaises(ValueError):law.log_prob(1.0)
        self.assertIsInstance(actor.output_heads[actor._heads['grain__GrainSeed']],torch.nn.Identity);self.assertEqual(sum(p.numel() for p in actor.output_heads[actor._heads['grain__GrainSeed']].parameters()),0)
    def test_grain_and_BW_native_defaults_are_exact_selected_atoms_only(self):
        actor=self.actor()
        for field,value in [('GrainAmount',0),('GrainSize',25),('GrainFrequency',50)]:self.assertEqual(actor.config.heads[actor._heads['grain__'+field]].defaults,(value,))
        for name in ('GrayMixerRed','GrayMixerBlue','GrayMixerGreen'):self.assertEqual(actor.config.heads[actor._heads['bw__'+name]].defaults,(0,))
        a=self.run_profile(actor,[{'op':'grain','params':{'GrainAmount':0}}],teacher_forced=True);self.assertEqual(a['V_queries'],1)
        MixedValueTests.defaults_report={'GrainAmount':0,'GrainSize':25,'GrainFrequency':50,'GrainSeed':'fixed uniform integer,0default not substituted for omitted original','GrayMixer_fields':0,'omitted_fields_unscored_and_preserved':True}
    def test_one_mixed_draw_and_independent_reference_replay_preserve_native_types(self):
        actor=self.actor();actual=self.run_profile(actor,generator=torch.Generator().manual_seed(207))
        with torch.no_grad():reference=self.run_profile(frozen_reference(actor),reference=True,replay=actual)
        self.assertEqual(actual['trace'],reference['trace']);self.assertEqual(digest(actual['program']),digest(reference['program']))
        for call in actual['program']:
            if call['op']=='grain' and 'GrainSeed' in call['params']:self.assertIs(type(call['params']['GrainSeed']),int)
    def test_BW_grain_current_values_do_not_condition_their_own_G_or_V_logits(self):
        actor=self.actor();a=self.calls();b=copy.deepcopy(a);b[-3]['params']['ConvertToGrayscale']=True;b[-2]['params']['GrainSeed']=7
        x=self.run_profile(actor,a,teacher_forced=True);y=self.run_profile(actor,b,teacher_forced=True);self.assertEqual(x['condition_sha256'],y['condition_sha256'])
        for kind in ('G_raws','V_raws'):
            for left,right in zip(x[kind],y[kind]):self.assertTrue(torch.equal(left,right))
    def test_mixed_V_heads_have_finite_derivatives_and_seed_has_no_learned_output(self):
        actor=self.actor();before=actor.fingerprint(max_tensor_bytes=2**26);bank=memory(grad=True,source=fixtures.RasterTests.source_sha);actual=self.run_profile(actor,bank=bank,teacher_forced=True)
        weights=[actor.output_heads[actor._heads[n]].weight for n in ['bw__ConvertToGrayscale','bw__GrayMixerRed','grain__GrainAmount','grain__GrainSize','grain__GrainFrequency']];grads=torch.autograd.grad(actual['scores']['sft_loss'],[*weights,bank.hidden_states[0]])
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in grads));self.assertTrue(all(p.grad is None for p in actor.parameters()));self.assertEqual(before,actor.fingerprint(max_tensor_bytes=2**26))
    def test_bad_flag_fractional_seed_unsupported_whole_calls_and_bounds_hold_before_NN(self):
        actor=self.actor();seen=[];hook=actor.register_forward_hook(lambda *unused:seen.append(1));g=torch.Generator().manual_seed(9);before=g.get_state().clone()
        try:
            for call in [{'op':'bw','params':{'ConvertToGrayscale':1}},{'op':'grain','params':{'GrainSeed':1.25}},{'op':'grain','params':{'GrainSeed':2147483648}},{'op':'look','params':{'name':'Modern 01'}},{'op':'curves','params':{'ParametricDarks':0}}]:
                with self.assertRaises(ValueError):self.run_profile(actor,self.calls()+[call],teacher_forced=True)
            with self.assertRaises(MixedValuesHeld):self.run_profile(actor,generator=g,max_V_queries=44)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(before,g.get_state()))
    def test_mixed_full_size_meta_registry_does_not_activate_joint_HSL_head(self):
        cfg=mixed_fixed_config(self.schema,memory_width=2560,memory_layers=(0,16,32),width=1024,layers=8,attention_heads=16,feedforward_width=4096)
        with torch.device('meta'):actor=SharedDecoder(cfg)
        self.assertLess(sum(p.numel() for p in actor.parameters()),200_000_000);self.assertTrue(all(p.is_meta for p in actor.parameters()))
        MixedValueTests.meta_report={'parameters':sum(p.numel() for p in actor.parameters()),'operations_including_mask':len(cfg.operations),'actual_model_storage':0,'whole_policy_qualified':False}
    def test_durable_mixed_replacement_restores_color_and_removes_old_noise_controls(self):
        from policy_render_meter_v1 import metered_renderer
        from policy_replace_v1 import DurableReplacementEpisode
        from policy_tools_v4 import ToolsSession,payload
        actor=self.actor();reference=frozen_reference(actor)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);renderer,meter=metered_renderer(root/'meter.sqlite',fixtures.RasterTests.renderer.F,run_id='mixed-GV-math',max_calls=7,deadline_unix=int(time.time())+3600,create=True,look_catalog={});self.addCleanup(meter.close)
            binding={'policy_identity_sha256':digest({'model':actor.fingerprint(max_tensor_bytes=2**26),'meter':renderer.qualification_identity}),'request_sha256':digest('mechanical BW/grain replacement'),'requirement_ids':['mechanical'],'assessor_identity_sha256':digest('unused semantic assessor'),'comparison_identity_sha256':digest('no semantic comparison')}
            episode=DurableReplacementEpisode.create(root/'episode.sqlite',ToolsSession.diagnostic(renderer,fixtures.RasterTests.source),**binding);self.addCleanup(episode.close);calls=[]
            def generate(program):
                def once(ticket):
                    a=self.run_profile(actor,program,renderer=renderer,teacher_forced=True)
                    with torch.no_grad():r=self.run_profile(reference,program,reference=True,renderer=renderer,replay=a)
                    self.assertEqual(a['trace'],r['trace']);calls.append(ticket['ordinal']);return payload(a['program'])
                return once
            initial=episode.generate_and_execute(generate(self.calls()),policy_identity_sha256=binding['policy_identity_sha256']);self.assertEqual(initial['status'],'valid');incumbent=episode.image()
            trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':initial['attempt_id'],'output_sha256':initial['output_sha256'],'assessor_identity_sha256':binding['assessor_identity_sha256'],'flags':['partial'],'evidence_sha256':digest('synthetic mechanical diagnostic only, not owner labels')}
            repair=episode.generate_and_execute(generate([{'op':'grain','params':{'GrainAmount':0,'GrainSeed':0}}]),policy_identity_sha256=binding['policy_identity_sha256'],repair_trigger=trigger);self.assertEqual(repair['status'],'valid');self.assertEqual(meter.snapshot()['used_calls'],6)
            neutral,_=renderer.prepare(fixtures.RasterTests.source).render([]);np.testing.assert_array_equal(episode.image('current'),neutral);np.testing.assert_array_equal(episode.image(),incumbent);self.assertEqual(calls,[1,2]);episode.retain_incumbent('mechanical fixture, no semantic comparison');checkpoint=episode.checkpoint();episode.close()
            resumed=DurableReplacementEpisode.resume(root/'episode.sqlite',ToolsSession.diagnostic(renderer,fixtures.RasterTests.source),checkpoint=checkpoint,**binding)
            try:np.testing.assert_array_equal(resumed.image(),incumbent)
            finally:resumed.close()
            self.assertEqual(meter.snapshot()['used_calls'],7);MixedValueTests.replace_report={'actor_reference_structural_calls':4,'final_calls':2,'explicit_neutral_oracle':1,'total_metered':7,'resume_calls':0,'BW_and_grain_controls_dropped_on_replacement':True,'semantic_selection':False}
