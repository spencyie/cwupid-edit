import copy,json,tempfile,time
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder,frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_mask_numeric_profile_v1 import test_controller as prior
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from . import hsl_fixed_config,project_hsl_original,run_hsl_fixed,HSLProfileHeld
from .controller import _fields


class HSLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):prior.MaskNumericTests.setUpClass.__func__(cls)
    @classmethod
    def tearDownClass(cls):prior.MaskNumericTests.tearDownClass.__func__(cls)
    def actor(self):
        with torch.random.fork_rng():
            torch.manual_seed(2211);return SharedDecoder(hsl_fixed_config(self.schema,memory_width=12,memory_layers=(0,2),width=16,
                layers=2,attention_heads=4,feedforward_width=64)).double().eval()
    def calls(self):
        calls=prior.MaskNumericTests.calls(self);fields=_fields(self.schema)[1]['hsl']
        params={name:0 if i%2 else -0.0 for i,name in enumerate(fields)};params['HueAdjustmentRed']=12.5;params['SaturationAdjustmentBlue']=-15
        calls.append({'op':'hsl','params':params});calls.append({'op':'hsl','params':{'target':'global','HueAdjustmentAqua':-100,'LuminanceAdjustmentBlue':100.0}})
        return calls
    def run_profile(self,actor,calls=None,*,reference=False,bank=None,renderer=None,**kwargs):
        options=dict(max_G_queries=6200,max_V_queries=2048,max_fixed_prefix_events=4096,max_V_prefix_events=10300,max_fingerprint_bytes=2**26,
            numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=False));options.update(kwargs)
        bank=bank or memory(role='reference' if reference else 'editor',source=fixtures.RasterTests.source_sha)
        return run_hsl_fixed(actor,bank,renderer or fixtures.RasterTests.renderer,fixtures.RasterTests.source,self.schema,
            fixed_calls=self.calls() if calls is None else calls,**options)
    def test_all24_global_and_local_HSL_values_restore_exact_types_aliases_and_native_pixels(self):
        calls=self.calls();actor=self.actor();seen=[];hook=actor.register_forward_hook(lambda m,args,out:seen.append(args[0]))
        try:actual=self.run_profile(actor,teacher_forced=True)
        finally:hook.remove()
        with torch.no_grad():replay=self.run_profile(frozen_reference(actor),reference=True,replay=actual)
        self.assertEqual(seen,['G','V']);self.assertEqual(actual['V_queries'],29);self.assertEqual(digest(calls),digest(actual['restored_original_calls']))
        self.assertEqual(actual['trace'],replay['trace']);torch.testing.assert_close(actual['scores']['whole_log_prob'],replay['scores']['whole_log_prob'],atol=0,rtol=0)
        a,_=fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(calls);b,_=fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(actual['program']);np.testing.assert_array_equal(a,b)
        self.assertFalse(actual['HSL_selection_scored']);self.assertFalse(actual['S_T_probability_implemented'])
        HSLTests.joint_report={'HSL_global_fields':24,'HSL_local_fields':2,'total_V_queries':29,'G_queries':actual['G_queries'],'passes_per_role':2,
            'exact_original_and_native_pixels':True,'own_reference_LP_delta':0.,'HSL_selection_scored':False,'full_policy_qualified':False}
    def test_literal_HSL_subset_uses24_boolean_features_without_flat_joint_logits(self):
        actor=self.actor();head=actor.config.heads[actor._heads['fixed_hsl_fields']]
        self.assertEqual(head.output_width,24);self.assertEqual(head.feature_width,24);self.assertEqual(head.values,())
        self.assertEqual(actor.output_heads[actor._heads['fixed_hsl_fields']].weight.shape,(24,16))
        actual=self.run_profile(actor,teacher_forced=True);prefix=actual['condition']['literal_prefix'];rows=[p for p in prefix if p['query']['head']=='fixed_hsl_fields']
        self.assertEqual([sum(p['value']) for p in rows],[24,2]);self.assertTrue(all(type(b) is bool for p in rows for b in p['value']))
        self.assertTrue(all(s['stage'] in ('G','V') for s in actual['trace']['steps'] if s['kind']=='event'))
        HSLTests.feature_report={'literal_field_features':24,'categories_of_full_unselected_subset':2**24-1,'conditional_feature_embedding_only':True,
            'HSL_S_outputs_never_queried_or_scored':True,'unactivated_joint_subset_candidate_remains_unactivated':True}
    def test_HSL_values_never_enter_G_or_current_V_features_but_fields_are_committed(self):
        actor=self.actor();a=self.calls();b=copy.deepcopy(a);b[-2]['params']['HueAdjustmentRed']=13.25
        x=self.run_profile(actor,a,teacher_forced=True);y=self.run_profile(actor,b,teacher_forced=True);self.assertEqual(x['condition_sha256'],y['condition_sha256'])
        for key in ('G_raws','V_raws'):
            for left,right in zip(x[key],y[key]):self.assertTrue(torch.equal(left,right))
        self.assertNotEqual(float(x['scores']['whole_log_prob'].detach()),float(y['scores']['whole_log_prob'].detach()))
        c=copy.deepcopy(a);del c[-2]['params']['HueAdjustmentRed'];z=self.run_profile(actor,c,teacher_forced=True);self.assertNotEqual(x['condition_sha256'],z['condition_sha256'])
    def test_native_zero_defaults_are_scored_atoms_and_omissions_have_no_V_query(self):
        actor=self.actor();calls=[{'op':'hsl','params':{'HueAdjustmentRed':0.0}}];actual=self.run_profile(actor,calls,teacher_forced=True)
        self.assertEqual(actual['V_queries'],1);head=actor.config.heads[actor._heads['HueAdjustmentRed']];law=head.distribution(actual['V_raws'][0]);self.assertIn(0,law.atoms)
        self.assertEqual(float(law.log_prob(0).detach()),float(law.atom_log_mass(0).detach()))
        self.assertEqual(head.defaults,(0,));self.assertEqual(set(actual['scores']['stage_nll']),{'V'})
    def test_one_conditional_GV_sample_and_independent_reference_replay_are_exact(self):
        actor=self.actor();actual=self.run_profile(actor,generator=torch.Generator().manual_seed(22))
        with torch.no_grad():replay=self.run_profile(frozen_reference(actor),reference=True,replay=actual)
        self.assertEqual(actual['trace'],replay['trace']);self.assertEqual(digest(actual['program']),digest(replay['program']))
        self.assertEqual(actual['V_queries'],29);self.assertIsNone(actual['restored_original_calls'])
    def test_every_HSL_head_and_literal_subset_embedding_has_live_derivatives_without_updates(self):
        actor=self.actor();bank=memory(grad=True,source=fixtures.RasterTests.source_sha);before=actor.fingerprint(max_tensor_bytes=2**26);actual=self.run_profile(actor,bank=bank,teacher_forced=True)
        names=tuple(_fields(self.schema)[1]['hsl']);weights=[actor.output_heads[actor._heads[name]].weight for name in names]
        cond=actor.value_projection[actor._heads['fixed_hsl_fields']].weight;params=[*weights,cond,bank.hidden_states[0]];grads=torch.autograd.grad(actual['scores']['sft_loss'],params)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in grads));self.assertTrue(all(p.grad is None for p in actor.parameters()));self.assertEqual(before,actor.fingerprint(max_tensor_bytes=2**26))
    def test_complete_caps_and_unsupported_whole_program_hold_before_network_and_RNG(self):
        actor=self.actor();seen=[];hook=actor.register_forward_hook(lambda *unused:seen.append(1));g=torch.Generator().manual_seed(99);state=g.get_state().clone()
        try:
            with self.assertRaises(HSLProfileHeld):self.run_profile(actor,generator=g,max_V_queries=28)
            for call in [{'op':'curves','params':{'ParametricDarks':0}},{'op':'grain','params':{'GrainSeed':0}},
                {'op':'hsl','params':{'HueAdjustmentRed':0,'invented':1}},{'op':'hsl','params':{'target':'missing','HueAdjustmentRed':0}}]:
                with self.assertRaises(ValueError):self.run_profile(actor,self.calls()+[call],teacher_forced=True)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(state,g.get_state()))
    def test_global_only_HSL_has_one_V_pass_and_real_raster_while_empty_has_none(self):
        actor=self.actor();a=self.run_profile(actor,[{'op':'hsl','params':{'HueAdjustmentRed':0}}],teacher_forced=True);b=self.run_profile(actor,[],teacher_forced=True)
        self.assertEqual((a['neural_passes'],a['G_queries'],a['structural_render_invocations']),(1,0,1));self.assertEqual((b['neural_passes'],b['structural_render_invocations']),(0,0))
    def test_full8x1024_HSL_extension_is_meta_only_and_has_finite_head_shapes(self):
        cfg=hsl_fixed_config(self.schema,memory_width=2560,memory_layers=(0,16,32),width=1024,layers=8,attention_heads=16,feedforward_width=4096)
        with torch.device('meta'):actor=SharedDecoder(cfg)
        count=sum(p.numel() for p in actor.parameters());self.assertLess(count,200_000_000);self.assertTrue(all(p.is_meta for p in actor.parameters()))
        HSLTests.meta_report={'parameters':count,'device':'meta','actual_weight_storage_bytes':0,'24field_HSL_conditional_representation_only':True,'flat_joint_HSL_law_not_instantiated':True}
    def test_metered_durable_HSL_one_plus_one_replaces_from_original_and_resume_is_free(self):
        from policy_render_meter_v1 import metered_renderer
        from policy_replace_v1 import DurableReplacementEpisode
        from policy_tools_v4 import ToolsSession,payload
        actor=self.actor();reference=frozen_reference(actor)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);renderer,meter=metered_renderer(root/'meter.sqlite',fixtures.RasterTests.renderer.F,run_id='conditional-HSL-GV-math',max_calls=7,deadline_unix=int(time.time())+3600,create=True,look_catalog={});self.addCleanup(meter.close)
            binding={'policy_identity_sha256':digest({'decoder':actor.fingerprint(max_tensor_bytes=2**26),'meter':renderer.qualification_identity}),
                'request_sha256':digest('mathematical HSL1+1, no semantic label'),'requirement_ids':['mechanical'],
                'assessor_identity_sha256':digest('unused semantic assessor'),'comparison_identity_sha256':digest('no semantic comparison')}
            episode=DurableReplacementEpisode.create(root/'episode.sqlite',ToolsSession.diagnostic(renderer,fixtures.RasterTests.source),**binding);self.addCleanup(episode.close);packets=[]
            def generate(calls):
                def once(ticket):
                    actual=self.run_profile(actor,calls,renderer=renderer,teacher_forced=True)
                    with torch.no_grad():replay=self.run_profile(reference,calls,reference=True,renderer=renderer,replay=actual)
                    self.assertEqual(actual['trace'],replay['trace']);torch.testing.assert_close(actual['scores']['whole_log_prob'],replay['scores']['whole_log_prob'],atol=0,rtol=0)
                    packets.append(actual);return payload(actual['program'])
                return once
            initial=episode.generate_and_execute(generate(self.calls()),policy_identity_sha256=binding['policy_identity_sha256']);self.assertEqual(initial['status'],'valid');self.assertEqual(meter.snapshot()['used_calls'],3);incumbent=episode.image()
            trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':initial['attempt_id'],'output_sha256':initial['output_sha256'],
                'assessor_identity_sha256':binding['assessor_identity_sha256'],'flags':['partial'],'evidence_sha256':digest('synthetic mechanical state-machine fixture, not owner labels')}
            repair_calls=[{'op':'hsl','params':{'HueAdjustmentRed':0}}];repair=episode.generate_and_execute(generate(repair_calls),policy_identity_sha256=binding['policy_identity_sha256'],repair_trigger=trigger);self.assertEqual(repair['status'],'valid');self.assertEqual(meter.snapshot()['used_calls'],6)
            neutral,_=renderer.prepare(fixtures.RasterTests.source).render([]);np.testing.assert_array_equal(episode.image('current'),neutral);np.testing.assert_array_equal(episode.image(),incumbent)
            state=episode.retain_incumbent('Mechanical HSL execution only; no semantic selection');checkpoint=episode.checkpoint();episode.close()
            resumed=DurableReplacementEpisode.resume(root/'episode.sqlite',ToolsSession.diagnostic(renderer,fixtures.RasterTests.source),checkpoint=checkpoint,**binding)
            try:np.testing.assert_array_equal(resumed.image(),incumbent);self.assertEqual(resumed.snapshot()['decision'],state['decision'])
            finally:resumed.close()
            self.assertEqual(meter.snapshot()['used_calls'],7);self.assertEqual(len(packets),2)
            HSLTests.replace_report={'generation_callbacks':2,'actor_reference_structural_renders':4,'final_renders':2,'explicit_neutral_oracles':1,'total_metered_calls':7,'resume_calls':0,'repair_from_original':True,'semantic_comparison_performed':False}
