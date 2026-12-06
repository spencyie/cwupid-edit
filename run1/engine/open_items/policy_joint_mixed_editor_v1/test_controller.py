"""Tiny random coherent mixed22 mechanics; every math render pre-metered."""
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder,frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_joint_editor_v1 import controller as joint
from policy_joint_native_editor_v1 import controller as nineteen
from policy_joint_hsl_editor_v1 import controller as twenty
from policy_joint_hsl_editor_v1 import test_controller as hsl_fixtures
from policy_mixed_values_profile_v1 import controller as mixed
from policy_layout_v1 import FieldSetDomain
from policy_render_meter_v1 import metered_renderer
from policy_replace_v1 import DurableReplacementEpisode
from policy_tools_v4 import ToolsSession,payload
from . import (MixedJointProfile,OPERATIONS,mixed_joint_config,resource_bounds,
               project_teacher,run_joint_mixed_editor)

E=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


class MixedRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.schema=json.loads((E/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']

    def test_exact22_domain_keeps_nonempty_HSL_and_qualified_typed_heads(self):
        p=MixedJointProfile(self.schema)
        self.assertEqual(len(OPERATIONS),22);self.assertEqual(set(OPERATIONS)-set(twenty.OPERATIONS),{'bw','grain'})
        self.assertNotIn('hsl',p.fieldsets);self.assertEqual(len(p.hsl_fields),24)
        self.assertEqual(p.heads['bw__ConvertToGrayscale'].values,(False,True,'False','True'))
        self.assertEqual((p.heads['grain__GrainSeed'].kind,p.heads['grain__GrainSeed'].output_width),('uniform_integer',0))
        self.assertNotEqual(p.value_head('dehaze','amount'),p.value_head('clarity','amount'))
        for name in ('verify','slots','config','project_teacher','resource_bounds','value_head','value_field','fieldset_observed','fieldset_selected'):
            self.assertIs(getattr(p,name).__func__,MixedJointProfile.__dict__[name])

    def test_four_BW_flag_forms_have_distinct_normalized_mass(self):
        p=MixedJointProfile(self.schema);head=p.heads['bw__ConvertToGrayscale']
        law=head.distribution(torch.tensor([-.6,.2,.8,-.1],dtype=torch.float64))
        self.assertAlmostEqual(float(sum(law.log_prob(v).exp() for v in mixed.BOOLEAN_VALUES)),1.,places=13)
        self.assertEqual(len({digest(v) for v in mixed.BOOLEAN_VALUES}),4)
        self.assertNotEqual(float(law.log_prob(True)),float(law.log_prob('True')))
        for value in (0,1,'true',None):self.assertTrue(bool(torch.isneginf(law.log_prob(value))))

    def test_full_integer_seed_support_and_exact_selected_default_atoms(self):
        p=MixedJointProfile(self.schema);head=p.heads['grain__GrainSeed'];law=head.distribution(torch.empty(0,dtype=torch.float64))
        for value in (0,1,2147483647):self.assertAlmostEqual(float(law.log_prob(value)),-math.log(2**31),places=13)
        for value in (-1,2147483648):self.assertTrue(bool(torch.isneginf(law.log_prob(value))))
        for value in (1.0,True):
            with self.assertRaises(ValueError):law.log_prob(value)
        for field,value in (('GrainAmount',0),('GrainSize',25),('GrainFrequency',50)):
            self.assertEqual(p.heads['grain__'+field].defaults,(value,))
        self.assertEqual(p.heads['bw__GrayMixerRed'].defaults,(0,))
        self.assertEqual(p.heads['dehaze__color'].defaults,(1.,));self.assertEqual(p.heads['clarity__amount'].defaults,())

    def test_projection_preserves_flags_integral_float_seed_order_alias_and_omissions(self):
        calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[-0.,0],'full':[1,0]}}},
               {'op':'grain','params':{'GrainSeed':2147483647.0,'target':'global'}},
               {'op':'bw','params':{'ConvertToGrayscale':'False','GrayMixerRed':3}},
               {'op':'hsl','params':{'SaturationAdjustmentBlue':-0.}}]
        projected=project_teacher(calls,self.schema)
        self.assertEqual(digest(joint._restore_teacher(projected['calls'],projected,self.schema)),digest(calls))
        self.assertIs(type(projected['selected'][('grain',0)]['params']['GrainSeed']),int)
        self.assertEqual(projected['selected'][('grain',0)]['fields'],('GrainSeed',))
        for call in ({'op':'bw','params':{'ConvertToGrayscale':1}},
                     {'op':'grain','params':{'GrainSeed':1.25}},
                     {'op':'grain','params':{'GrainSeed':2147483648}},
                     {'op':'look','params':{'name':'Modern 01'}},
                     {'op':'curves','params':{'ParametricDarks':0}}):
            with self.assertRaises(ValueError):project_teacher(calls+[call],self.schema)

    def test_transport_mappings_source_order_and_bad_literal_values(self):
        p=MixedJointProfile(self.schema);fields=(p.hsl_fields[0],p.hsl_fields[-1]);bits=p.fieldset_observed('hsl',fields)
        self.assertEqual(p.fieldset_selected('hsl',list(bits)),fields)
        self.assertEqual(p.fieldset_selected('bw',['ConvertToGrayscale']),('ConvertToGrayscale',))
        for value in ((False,)*24,(True,)*23,(1,)*24,'1'*24):
            with self.assertRaises(ValueError):p.fieldset_selected('hsl',value)
        for value in ([],['GrainSeed','GrainSeed'],['unknown']):
            with self.assertRaises(ValueError):p.fieldset_selected('grain',value)

    def test_typed_source_owner_defaults_and_complete_slot_bounds_are_bound(self):
        p=MixedJointProfile(self.schema);original=mixed._code
        self.assertEqual(p.identity['source_sha256']['mixed/controller.py'],original()['controller.py'])
        self.assertEqual(p.identity['source_sha256']['joint/controller.py'],joint._code()['controller.py'])
        with patch.object(mixed,'_code',lambda:{**original(),'controller.py':'0'*64}):
            with self.assertRaises(ValueError):p.verify(self.schema)
        prior=twenty.resource_bounds(self.schema);bounds=p.resource_bounds(self.schema)
        self.assertEqual(bounds['max_prefix_events']-prior['max_prefix_events'],
            2*(len(p.slots(self.schema,16))-len(twenty.HSLJointProfile(self.schema).slots(self.schema,16))))
        for op in ('local_hue','local_toning'):self.assertNotIn((op,-1),p.slots(self.schema,16))
        p.defaults['grain']['GrainSize']=0
        with self.assertRaises(ValueError):p.verify(self.schema)

    def test_meta_head_registry_avoids_HSL_enumeration_and_allocates_no_seed_output(self):
        hsl=MixedJointProfile(self.schema).hsl_fields;original=FieldSetDomain.categorical_values
        def bounded(domain,**kwargs):
            if domain.fields==hsl:raise AssertionError('exponential HSL table requested')
            return original(domain,**kwargs)
        with patch.object(FieldSetDomain,'categorical_values',bounded):
            cfg=mixed_joint_config(self.schema,memory_width=2560,memory_layers=(8,16,24,32),width=1024,
                layers=8,attention_heads=16,feedforward_width=4096)
            with torch.device('meta'):model=SharedDecoder(cfg)
        self.assertTrue(all(p.is_meta for p in model.parameters()))
        index=model._heads['grain__GrainSeed'];self.assertIs(type(model.output_heads[index]),torch.nn.Identity)
        self.assertEqual(sum(p.numel() for p in model.output_heads[index].parameters()),0)
        self.assertEqual(next(h for h in cfg.heads if h.name=='hsl_fields').feature_width,24)


class MixedJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        MixedRegistryTests.setUpClass.__func__(cls);fixtures.RasterTests.setUpClass();cls.source=fixtures.RasterTests.source
        cls.evidence=Path(os.environ.get('POLICY_JOINT_MIXED_EVIDENCE',tempfile.mkdtemp(prefix='mixed22-math-')))
        cls.evidence.mkdir(parents=True,exist_ok=True)

    def factory(self,cap=8):
        directory=self.evidence/self._testMethodName;index=0
        while (directory/str(index)).exists():index+=1
        directory=directory/str(index);directory.mkdir(parents=True)
        renderer,meter=metered_renderer(directory/'renders.sqlite',fixtures.RasterTests.renderer.F,
            run_id='mixed22-'+self._testMethodName+'-'+str(index),max_calls=cap,
            deadline_unix=int(time.time())+600,create=True,look_catalog={})
        self.addCleanup(meter.close);return renderer,meter,directory

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(4501)
            return SharedDecoder(mixed_joint_config(self.schema,memory_width=12,memory_layers=(0,2),width=16,
                layers=2,attention_heads=4,feedforward_width=64)).double().eval()

    def bank(self,role='editor',grad=False):return memory(role=role,grad=grad,source=fixtures.RasterTests.source_sha)

    def options(self):
        return dict(numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                    **resource_bounds(self.schema),max_fingerprint_bytes=2**26)

    def run_mixed(self,model,renderer,bank,**options):
        return run_joint_mixed_editor(model,bank,renderer,self.source,self.schema,**self.options(),**options)

    def calls(self):
        return hsl_fixtures.HSLJointTests.calls(self)+[
            {'op':'bw','params':{'ConvertToGrayscale':'True','GrayMixerRed':7,'GrayMixerBlue':-4.0}},
            {'op':'grain','params':{'GrainAmount':2.,'GrainSize':25.0,'GrainFrequency':50,'GrainSeed':2147483647.0}},
            {'op':'grain','params':{'GrainSeed':0,'target':'global'}}]

    def force(self,model,choices):
        hsl_fixtures.HSLJointTests.force(self,model,choices)

    def test_coherent22_nested_mixed_program_exact_restore_and_typed_value_queries(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();calls=self.calls()
        actual=self.run_mixed(model,renderer,bank,teacher_calls=calls)
        self.assertEqual(actual['terminal'],'complete');self.assertEqual(actual['V_queries'],43)
        self.assertEqual([p['stage'] for p in actual['plans']],['S','T1','G','V'])
        self.assertEqual(digest(actual['restored_original_calls']),digest(calls))
        self.assertIs(type(actual['restored_original_calls'][-2]['params']['GrainSeed']),float)
        seeds=[c['params']['GrainSeed'] for c in actual['program'] if c['op']=='grain']
        self.assertEqual(sorted(seeds),[0,2147483647]);self.assertTrue(all(type(v) is int for v in seeds))
        self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_JSON_replay_own_reference_and_typed_gradients_without_update(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank(grad=True);b=self.bank('reference')
        self.assertTrue(set(joint._storage((*a.hidden_states,a.attention_mask))).isdisjoint(joint._storage((*b.hidden_states,b.attention_mask))))
        result=self.run_mixed(model,renderer,a,teacher_calls=self.calls());reference=frozen_reference(model)
        transported=json.loads(json.dumps({k:result[k] for k in ('trace','storage_integrity','backbone_component_sha256')}))
        replay=self.run_mixed(reference,renderer,b,replay=transported)
        self.assertEqual(result['trace'],replay['trace']);self.assertEqual(result['program'],replay['program'])
        torch.testing.assert_close(result['scores']['whole_log_prob'].detach(),replay['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        names=('bw_fields','grain_fields','hsl_fields','bw__ConvertToGrayscale','bw__GrayMixerRed','grain__GrainAmount','grain__GrainSize','grain__GrainFrequency')
        variables=tuple(model.output_heads[model._heads[n]].weight for n in names)+(model.raster_projection.weight,a.hidden_states[0],a.hidden_states[2])
        grads=torch.autograd.grad(result['scores']['sft_loss'],variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in grads))
        self.assertTrue(all(p.grad is None for p in model.parameters()));self.assertTrue(all(p.grad is None and not p.requires_grad for p in reference.parameters()))
        self.assertEqual(result['decoder_fingerprint_before'],result['decoder_fingerprint_after']);self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_all_four_flag_presentations_remain_distinct_actual_scored_events(self):
        renderer,meter,_=self.factory(cap=4);model=self.model();bank=self.bank();events=[]
        for value in mixed.BOOLEAN_VALUES:
            result=self.run_mixed(model,renderer,bank,teacher_calls=[{'op':'bw','params':{'ConvertToGrayscale':value}}])
            self.assertEqual(digest(result['restored_original_calls']),digest([{'op':'bw','params':{'ConvertToGrayscale':value}}]))
            step=next(s for s in result['trace']['steps'] if s.get('stage')=='V')
            self.assertTrue(step['scored']);events.append(digest(step['value']))
        self.assertEqual(len(set(events)),4);self.assertEqual(meter.snapshot()['used_calls'],4)

    def test_current_typed_values_never_enter_S_T_G_V_query_features(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();a=self.calls();b=copy.deepcopy(a)
        b[-3]['params']['ConvertToGrayscale']=True;b[-2]['params']['GrainSeed']=7
        left=self.run_mixed(model,renderer,bank,teacher_calls=a);right=self.run_mixed(model,renderer,bank,teacher_calls=b)
        self.assertEqual(left['plans'],right['plans'])
        for stage in ('S','T1','G','V'):
            for x,y in zip(left['stage_raws'][stage],right['stage_raws'][stage]):torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_seed_only_generation_keeps_zero_width_raw_exact_integer_and_reference_law(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference')
        self.force(model,{op+'_presence':False for op in OPERATIONS})
        self.force(model,{'mask_count':0,'grain_presence':True,'grain_fields':('GrainSeed',)})
        result=self.run_mixed(model,renderer,a,generator=torch.Generator().manual_seed(4502))
        replay=self.run_mixed(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['trace'],replay['trace'])
        self.assertEqual(result['V_queries'],1);self.assertEqual(result['stage_raws']['V'][0].shape,(0,))
        seed=result['program'][0]['params']['GrainSeed'];self.assertIs(type(seed),int);self.assertTrue(0<=seed<=2147483647)
        torch.testing.assert_close(result['scores']['stage_nll']['V'],torch.tensor(math.log(2**31),dtype=torch.float64),atol=1e-12,rtol=1e-12)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_omitted_seed_and_continuous_defaults_stay_unscored_or_selected_atoms(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank()
        a=self.run_mixed(model,renderer,bank,teacher_calls=[{'op':'grain','params':{'GrainAmount':0}}])
        b=self.run_mixed(model,renderer,bank,teacher_calls=[{'op':'grain','params':{'GrainAmount':0,'GrainSize':25,'GrainFrequency':50}}])
        self.assertEqual((a['V_queries'],b['V_queries']),(1,3));self.assertNotIn('GrainSeed',b['program'][0]['params'])
        for query,raw in zip(b['plans'][-1]['queries'],b['stage_raws']['V']):
            field=MixedJointProfile(self.schema).value_field('grain',query['head'])
            law=model.config.heads[model._heads[query['head']]].distribution(raw)
            self.assertEqual(float(law.log_prob(b['program'][0]['params'][field]).detach()),float(law.atom_log_mass(b['program'][0]['params'][field]).detach()))
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_old15_19_20_guards_and_fake_subclass_rebound_callback_hold_before_forward(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();seen=[];g=torch.Generator().manual_seed(4503);before=g.get_state().clone()
        for runner in (joint.run_joint_editor,nineteen.run_joint_native_editor,twenty.run_joint_hsl_editor):
            with self.assertRaises(ValueError):runner(model,bank,renderer,self.source,self.schema,**self.options(),teacher_calls=[])
        with self.assertRaises(ValueError):self.run_mixed(model,renderer,bank,teacher_calls=[],_numeric_profile=MixedJointProfile(self.schema))
        class Fake:
            def verify(self,*args):raise AssertionError('fake verify executed')
        class Subclass(MixedJointProfile):pass
        rebound=MixedJointProfile(self.schema);other=MixedJointProfile(self.schema);rebound.value_field=other.value_field
        hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            for profile in (Fake(),Subclass(self.schema),rebound):
                with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,**self.options(),generator=g,_numeric_profile=profile)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(before,g.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_profile_method_or_typed_owner_source_mutation_after_forward_holds_before_RNG(self):
        for kind in ('receiver','source'):
            renderer,meter,_=self.factory();model=self.model();profile=MixedJointProfile(self.schema);other=MixedJointProfile(self.schema)
            bank=self.bank();g=torch.Generator().manual_seed(4504);before=g.get_state().clone();original=mixed._code;state={'changed':False}
            def mutate(*args):
                if kind=='receiver':profile.fieldset_selected=other.fieldset_selected
                else:state['changed']=True
            def code():return {**original(),**({'controller.py':'0'*64} if state['changed'] else {})}
            hook=model.register_forward_hook(mutate)
            try:
                with patch.object(mixed,'_code',code):
                    with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,**self.options(),generator=g,_numeric_profile=profile)
            finally:hook.remove()
            self.assertTrue(torch.equal(before,g.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_bad_whole_typed_action_holds_before_forward_without_partial_admission(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();seen=[]
        hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            for call in ({'op':'bw','params':{'ConvertToGrayscale':1}},
                         {'op':'grain','params':{'GrainSeed':1.25}},
                         {'op':'look','params':{'name':'Modern 01'}},
                         {'op':'curves','params':{'ParametricDarks':0}}):
                with self.assertRaises(ValueError):self.run_mixed(model,renderer,bank,teacher_calls=self.calls()+[call])
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_count_stop_preserves_BW_grain_HSL_selection_likelihood_before_dependent_work(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference')
        self.force(model,{op+'_presence':True for op in OPERATIONS})
        self.force(model,{'mask_count':16,'node_kind':'brush','fields_brush':(),'count_brush':1024,'hsl_fields':(-80.,)*24})
        result=self.run_mixed(model,renderer,a,generator=torch.Generator().manual_seed(4505))
        replay=self.run_mixed(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'stopped');self.assertEqual(result['trace'],replay['trace'])
        names={p.query.head for p in result['literal_prefix']}
        self.assertTrue({'bw_fields','grain_fields','hsl_fields'}<=names)
        self.assertEqual(result['neural_passes'],1);self.assertIsNone(result['program']);self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_durable_one_plus_one_replaces_typed_controls_from_immutable_original(self):
        renderer,meter,directory=self.factory(cap=7);model=self.model();reference=frozen_reference(model)
        a=self.bank();b=self.bank('reference');source_before=digest(self.source.tolist())
        policy=digest({'mixed22':model.fingerprint(max_tensor_bytes=2**26),'meter':renderer.qualification_identity})
        assessor=digest('mechanical neutral-color replacement fixture; no semantic label')
        binding=dict(policy_identity_sha256=policy,request_sha256=digest('neutral replacement mechanical fixture'),requirement_ids=['mechanical'],
            assessor_identity_sha256=assessor,comparison_identity_sha256=digest('no semantic comparison'))
        episode=DurableReplacementEpisode.create(directory/'episode.sqlite',ToolsSession.diagnostic(renderer,self.source),**binding)
        self.addCleanup(episode.close);ordinals=[]
        def generate(calls):
            def once(ticket):
                actor_result=self.run_mixed(model,renderer,a,teacher_calls=calls)
                ref_result=self.run_mixed(reference,renderer,b,replay=actor_result)
                self.assertEqual(actor_result['trace'],ref_result['trace']);ordinals.append(ticket['ordinal'])
                return payload(actor_result['program'])
            return once
        initial=episode.generate_and_execute(generate(self.calls()),policy_identity_sha256=policy)
        self.assertEqual(initial['status'],'valid');incumbent=episode.image()
        trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':initial['attempt_id'],'output_sha256':initial['output_sha256'],
            'assessor_identity_sha256':assessor,'flags':['partial'],'evidence_sha256':digest('mechanical only, no owner/generated label')}
        repair=episode.generate_and_execute(generate([{'op':'grain','params':{'GrainAmount':0,'GrainSeed':0}}]),policy_identity_sha256=policy,repair_trigger=trigger)
        self.assertEqual(repair['status'],'valid');neutral,_=renderer.prepare(self.source).render([])
        np.testing.assert_array_equal(episode.image('current'),neutral);np.testing.assert_array_equal(episode.image(),incumbent)
        self.assertEqual(ordinals,[1,2]);self.assertEqual(meter.snapshot()['used_calls'],7)
        self.assertEqual(source_before,digest(self.source.tolist()))
        (directory/'ONE_PLUS_ONE.json').write_text(json.dumps({'initial':initial,'repair':repair,'meter':meter.snapshot(),
            'source_unchanged':True,'actor_reference_rasters':4,'final_execution_renders':2,'independent_neutral_oracle':1,
            'typed_controls_replaced_from_original':True,'semantic_assessor_qualified':False,'optimizer_steps':0},indent=2)+'\n')


if __name__=='__main__':unittest.main()
