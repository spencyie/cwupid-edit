import copy,tempfile,time
from pathlib import Path
import unittest
import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder,frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_hsl_numeric_profile_v1 import test_controller as prior
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from . import native_fixed_config,project_native_original,run_native_fixed,NativeNumericHeld
from .controller import _fields,_head,EXTRA


class NativeNumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):prior.HSLTests.setUpClass.__func__(cls)
    @classmethod
    def tearDownClass(cls):prior.HSLTests.tearDownClass.__func__(cls)
    def actor(self):
        with torch.random.fork_rng():
            torch.manual_seed(2507);return SharedDecoder(native_fixed_config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)).double().eval()
    def calls(self):
        calls=prior.HSLTests.calls(self)
        return calls+[{'op':'dehaze','params':{'amount':.15,'color':.6}},
            {'op':'clarity','params':{'amount':-.2,'target':'global'}},
            {'op':'local_hue','params':{'target':'a','LocalHue':.2,'CorrectionAmount':1.25}},
            {'op':'local_toning','params':{'target':'a','LocalToningHue':235.,'LocalToningSaturation':.3,'CorrectionAmount':.8}}]
    def run_profile(self,actor,calls=None,*,reference=False,bank=None,renderer=None,**kwargs):
        options=dict(max_G_queries=6200,max_V_queries=2048,max_fixed_prefix_events=4096,max_V_prefix_events=10300,max_fingerprint_bytes=2**26,numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=False));options.update(kwargs)
        return run_native_fixed(actor,bank or memory(role='reference' if reference else 'editor',source=fixtures.RasterTests.source_sha),renderer or fixtures.RasterTests.renderer,fixtures.RasterTests.source,self.schema,fixed_calls=self.calls() if calls is None else calls,**options)
    def test_native_algorithmic_and_local_color_values_restore_exactly_and_match_original_native_pixels(self):
        actor=self.actor();calls=self.calls();seen=[];hook=actor.register_forward_hook(lambda m,args,out:seen.append(args[0]))
        try:actual=self.run_profile(actor,teacher_forced=True)
        finally:hook.remove()
        with torch.no_grad():replay=self.run_profile(frozen_reference(actor),reference=True,replay=actual)
        self.assertEqual(seen,['G','V']);self.assertEqual(actual['V_queries'],37);self.assertEqual(digest(actual['restored_original_calls']),digest(calls));self.assertEqual(actual['trace'],replay['trace']);torch.testing.assert_close(actual['scores']['whole_log_prob'],replay['scores']['whole_log_prob'],atol=0,rtol=0)
        a,_=fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(calls);b,_=fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(actual['program']);np.testing.assert_array_equal(a,b)
        NativeNumericTests.joint_report={'supported_numeric_operations':20,'new_operations':list(EXTRA),'extra_fields':8,'V_queries':37,'G_queries':actual['G_queries'],'passes_each_role':2,'own_reference_LP_delta':0.,'native_pixels_and_whole_original_exact':True,'selection_or_whole_policy_qualified':False}
    def test_required_controls_have_no_invented_default_atoms_optional_dehaze_color_retains_native_one(self):
        actor=self.actor();definitions,defaults=_fields(self.schema)[1:]
        for op in EXTRA:
            for field in definitions[op]:
                h=actor.config.heads[actor._heads[_head(op,field)]];self.assertEqual(h.defaults,(1.,) if (op,field)==('dehaze','color') else ())
        a=self.run_profile(actor,[{'op':'dehaze','params':{'amount':.2}}],teacher_forced=True);b=self.run_profile(actor,[{'op':'dehaze','params':{'amount':.2,'color':1}}],teacher_forced=True)
        self.assertEqual(a['V_queries'],1);self.assertEqual(b['V_queries'],2)
        h=actor.config.heads[actor._heads['dehaze__color']];law=h.distribution(b['V_raws'][1]);self.assertEqual(float(law.log_prob(1).detach()),float(law.atom_log_mass(1).detach()))
        NativeNumericTests.default_report={'required_value_atoms_invented':False,'optional_native_dehaze_color_default':1.,'omitted_color_has_no_V_query':True}
    def test_native_amount_fields_are_separate_heads_and_local_only_slots_exclude_global(self):
        actor=self.actor();self.assertNotEqual(actor._heads['dehaze__amount'],actor._heads['clarity__amount']);self.assertNotEqual(actor._heads['local_hue__CorrectionAmount'],actor._heads['local_toning__CorrectionAmount'])
        for op in actor.config.operations:
            if op.name in ('local_hue','local_toning'):self.assertFalse(op.global_allowed);self.assertTrue(op.local_allowed)
        actual=self.run_profile(actor,teacher_forced=True)
        self.assertTrue(all(p['query']['target_slot']>=0 for p in actual['condition']['literal_prefix'] if p['query']['operation'] in ('local_hue','local_toning')))
        for op,n in [('dehaze',2),('clarity',1),('local_hue',1),('local_toning',1)]:self.assertEqual(len(actor.config.heads[actor._heads['fixed_'+op+'_fields']].values),n)
    def test_new_value_targets_do_not_enter_their_own_G_or_V_inputs(self):
        actor=self.actor();a=self.calls();b=copy.deepcopy(a);b[-4]['params']['amount']=.4;b[-2]['params']['CorrectionAmount']=.5
        x=self.run_profile(actor,a,teacher_forced=True);y=self.run_profile(actor,b,teacher_forced=True);self.assertEqual(x['condition_sha256'],y['condition_sha256'])
        for key in ('G_raws','V_raws'):
            for left,right in zip(x[key],y[key]):self.assertTrue(torch.equal(left,right))
        self.assertNotEqual(float(x['scores']['whole_log_prob'].detach()),float(y['scores']['whole_log_prob'].detach()))
    def test_all_extra_heads_and_context_have_derivatives_without_renderer_gradient_or_update(self):
        actor=self.actor();bank=memory(grad=True,source=fixtures.RasterTests.source_sha);before=actor.fingerprint(max_tensor_bytes=2**26);actual=self.run_profile(actor,bank=bank,teacher_forced=True)
        weights=[actor.output_heads[actor._heads[_head(op,f)]].weight for op,fields in _fields(self.schema)[1].items() if op in EXTRA for f in fields];grads=torch.autograd.grad(actual['scores']['sft_loss'],[*weights,bank.hidden_states[0]])
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in grads));self.assertEqual(before,actor.fingerprint(max_tensor_bytes=2**26));self.assertTrue(all(p.grad is None for p in actor.parameters()))
    def test_one_GV_sample_has_exact_own_reference_replay_and_native_parameter_names(self):
        actor=self.actor();actual=self.run_profile(actor,generator=torch.Generator().manual_seed(24))
        with torch.no_grad():replay=self.run_profile(frozen_reference(actor),reference=True,replay=actual)
        self.assertEqual(actual['trace'],replay['trace']);self.assertEqual(digest(actual['program']),digest(replay['program']))
        for call in actual['program']:self.assertFalse(any('__' in name for name in call['params']))
    def test_missing_required_or_unsupported_whole_programs_and_bounds_hold_before_NN_or_RNG(self):
        actor=self.actor();seen=[];hook=actor.register_forward_hook(lambda *unused:seen.append(1));g=torch.Generator().manual_seed(99);state=g.get_state().clone()
        try:
            for call in [{'op':'clarity','params':{}},{'op':'dehaze','params':{'color':1}},{'op':'local_hue','params':{'LocalHue':0,'CorrectionAmount':1}},{'op':'local_toning','params':{'target':'a','LocalToningHue':0,'CorrectionAmount':1}},{'op':'curves','params':{'ParametricDarks':0}},{'op':'grain','params':{'GrainSeed':0}}]:
                with self.assertRaises(ValueError):self.run_profile(actor,self.calls()+[call],teacher_forced=True)
            with self.assertRaises(NativeNumericHeld):self.run_profile(actor,generator=g,max_V_queries=36)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(state,g.get_state()))
    def test_actual_native_source_drift_is_bound_in_grammar_without_modifying_frozen_files(self):
        from .controller import _code
        code=_code()
        for name in ['policy_renderer_v3','policy_colour_v9.runtime','policy_colour_v9.operators','algorithmic_tools_20261022.resolution_v2.clarity_v2','algorithmic_tools_20261022.colored_v2.dehaze_v2','policy_hsl_numeric_profile_v1.controller']:self.assertIn(name,code)
        self.assertEqual(len(set(code.values())),len(code))
    def test_native_meta_configuration_adds_small_value_heads_with_no_HSL_subset_table(self):
        cfg=native_fixed_config(self.schema,memory_width=2560,memory_layers=(0,16,32),width=1024,layers=8,attention_heads=16,feedforward_width=4096)
        with torch.device('meta'):actor=SharedDecoder(cfg)
        self.assertLess(sum(p.numel() for p in actor.parameters()),200_000_000);self.assertTrue(all(p.is_meta for p in actor.parameters()))
        NativeNumericTests.meta_report={'parameters':sum(p.numel() for p in actor.parameters()),'operations_including_mask':len(cfg.operations),'actual_weight_storage_bytes':0,'full_selection_law_activated':False}
    def test_durable_native_one_plus_one_drops_initial_controls_and_preserves_original_on_resume(self):
        from policy_render_meter_v1 import metered_renderer
        from policy_replace_v1 import DurableReplacementEpisode
        from policy_tools_v4 import ToolsSession,payload
        actor=self.actor();ref=frozen_reference(actor)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);renderer,meter=metered_renderer(root/'meter.sqlite',fixtures.RasterTests.renderer.F,run_id='native-numeric-GV-math',max_calls=7,deadline_unix=int(time.time())+3600,create=True,look_catalog={});self.addCleanup(meter.close)
            binding={'policy_identity_sha256':digest({'actor':actor.fingerprint(max_tensor_bytes=2**26),'meter':renderer.qualification_identity}),'request_sha256':digest('mechanical native tool1+1'),'requirement_ids':['mechanical'],'assessor_identity_sha256':digest('unused semantic assessor'),'comparison_identity_sha256':digest('no semantic comparison')}
            episode=DurableReplacementEpisode.create(root/'episode.sqlite',ToolsSession.diagnostic(renderer,fixtures.RasterTests.source),**binding);self.addCleanup(episode.close);count=[]
            def generate(calls):
                def once(ticket):
                    a=self.run_profile(actor,calls,renderer=renderer,teacher_forced=True)
                    with torch.no_grad():r=self.run_profile(ref,calls,reference=True,renderer=renderer,replay=a)
                    self.assertEqual(a['trace'],r['trace']);count.append(ticket['ordinal']);return payload(a['program'])
                return once
            initial=episode.generate_and_execute(generate(self.calls()),policy_identity_sha256=binding['policy_identity_sha256']);self.assertEqual(initial['status'],'valid');incumbent=episode.image();self.assertEqual(meter.snapshot()['used_calls'],3)
            trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':initial['attempt_id'],'output_sha256':initial['output_sha256'],'assessor_identity_sha256':binding['assessor_identity_sha256'],'flags':['partial'],'evidence_sha256':digest('synthetic mechanical diagnostic trigger, not owner labels')}
            repair=episode.generate_and_execute(generate([{'op':'clarity','params':{'amount':0}}]),policy_identity_sha256=binding['policy_identity_sha256'],repair_trigger=trigger);self.assertEqual(repair['status'],'valid');self.assertEqual(meter.snapshot()['used_calls'],6)
            neutral,_=renderer.prepare(fixtures.RasterTests.source).render([]);np.testing.assert_array_equal(episode.image('current'),neutral);np.testing.assert_array_equal(episode.image(),incumbent);self.assertEqual(count,[1,2]);state=episode.retain_incumbent('mechanical execution only');checkpoint=episode.checkpoint();episode.close()
            resumed=DurableReplacementEpisode.resume(root/'episode.sqlite',ToolsSession.diagnostic(renderer,fixtures.RasterTests.source),checkpoint=checkpoint,**binding)
            try:np.testing.assert_array_equal(resumed.image(),incumbent)
            finally:resumed.close()
            self.assertEqual(meter.snapshot()['used_calls'],7);NativeNumericTests.replace_report={'callbacks':2,'actor_reference_raster_calls':4,'final_calls':2,'neutral_oracle_calls':1,'total_metered_calls':7,'resume_calls':0,'semantic_comparison_performed':False}
