"""Tiny random source-bound native19 tests; every math render pre-metered."""
import copy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder, frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_joint_editor_v1 import controller as joint
from policy_native_numeric_profile_v1 import controller as native
from policy_render_meter_v1 import metered_renderer
from policy_replace_v1 import DurableReplacementEpisode
from policy_tools_v4 import ToolsSession,payload
from . import (NativeJointProfile,OPERATIONS,native_joint_config,resource_bounds,
               project_teacher,run_joint_native_editor)

E=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


class NativeRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema=json.loads((E/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']

    def test_nineteen_exact_families_exclude_HSL_and_keep_native_targets(self):
        p=NativeJointProfile(self.schema)
        self.assertEqual(len(OPERATIONS),19);self.assertNotIn('hsl',OPERATIONS)
        self.assertEqual(set(OPERATIONS)-set(joint.OPERATIONS),set(native.EXTRA))
        for op in ('local_hue','local_toning'):
            self.assertNotIn((op,-1),p.slots(self.schema,16))
            self.assertEqual(sum(name==op for name,slot in p.slots(self.schema,16)),16)
        with self.assertRaises(ValueError):p.project_teacher([{'op':'hsl','params':{'HueAdjustmentRed':1}}],self.schema)

    def test_required_extra_values_have_no_invented_atoms_optional_color_default1(self):
        p=NativeJointProfile(self.schema)
        for op in native.EXTRA:
            for field in p.definitions[op]:
                self.assertEqual(p.heads[p.value_head(op,field)].defaults,(1.,) if (op,field)==('dehaze','color') else ())
        self.assertEqual(len(p.fieldsets['dehaze']),2)
        for op in ('clarity','local_hue','local_toning'):self.assertEqual(len(p.fieldsets[op]),1)
        self.assertNotEqual(p.value_head('dehaze','amount'),p.value_head('clarity','amount'))
        self.assertNotEqual(p.value_head('local_hue','CorrectionAmount'),p.value_head('local_toning','CorrectionAmount'))

    def test_native_projection_preserves_whole_program_names_types_order_and_omissions(self):
        calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[-0.0,0],'full':[1,0]}}},
               {'op':'dehaze','params':{'amount':-.0}},
               {'op':'local_hue','params':{'target':'global','LocalHue':1,'CorrectionAmount':.5}}]
        p=project_teacher(calls,self.schema)
        restored=joint._restore_teacher(p['calls'],p,self.schema)
        self.assertEqual(digest(restored),digest(calls));self.assertNotIn('color',restored[1]['params'])
        self.assertEqual(p['selected'][('local_hue',0)]['fields'],('CorrectionAmount','LocalHue'))

    def test_domains_are_source_and_mutation_bound_and_extra_selection_budgeted(self):
        p=NativeJointProfile(self.schema);old=joint.resource_bounds(self.schema);new=p.resource_bounds(self.schema)
        extra=2*(len(p.slots(self.schema,16))-len(joint._slots(self.schema,16)))
        self.assertEqual(new['max_prefix_events'],old['max_prefix_events']+extra)
        self.assertEqual(new['max_stage_queries'],old['max_stage_queries'])
        p.defaults['dehaze']['color']=0
        with self.assertRaises(ValueError):p.verify(self.schema)

    def test_native_and_joint_controller_sources_are_separately_bound_and_native_drift_held(self):
        p=NativeJointProfile(self.schema);original=native._code
        self.assertEqual(p.identity['source_sha256']['native/controller.py'],original()['controller.py'])
        self.assertEqual(p.identity['source_sha256']['joint/controller.py'],joint._code()['controller.py'])
        self.assertNotEqual(p.identity['source_sha256']['native/controller.py'],p.identity['source_sha256']['joint/controller.py'])
        with patch.object(native,'_code',lambda:{**original(),'controller.py':'0'*64}):
            with self.assertRaises(ValueError):p.verify(self.schema)


class NativeJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        NativeRegistryTests.setUpClass.__func__(cls)
        torch.set_num_threads(1);fixtures.RasterTests.setUpClass()
        cls.source=fixtures.RasterTests.source
        cls.evidence=Path(os.environ.get('POLICY_JOINT_NATIVE_EVIDENCE',tempfile.mkdtemp(prefix='native19-math-')))
        cls.evidence.mkdir(parents=True,exist_ok=True)

    def factory(self,cap=8):
        directory=self.evidence/self._testMethodName
        index=0
        while (directory/str(index)).exists():index+=1
        directory=directory/str(index);directory.mkdir(parents=True)
        renderer,meter=metered_renderer(directory/'renders.sqlite',fixtures.RasterTests.renderer.F,
            run_id='native19-'+self._testMethodName+'-'+str(index),max_calls=cap,
            deadline_unix=int(time.time())+600,create=True,look_catalog={})
        self.addCleanup(meter.close);return renderer,meter,directory

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(4301)
            return SharedDecoder(native_joint_config(self.schema,memory_width=12,memory_layers=(0,2),
                width=16,layers=2,attention_heads=4,feedforward_width=64)).double().eval()

    def bank(self,role='editor',grad=False):return memory(role=role,grad=grad,source=fixtures.RasterTests.source_sha)

    def run_native(self,model,renderer,bank,**options):
        kwargs=dict(numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                    **resource_bounds(self.schema),max_fingerprint_bytes=2**26)
        kwargs.update(options)
        return run_joint_native_editor(model,bank,renderer,self.source,self.schema,**kwargs)

    def calls(self):
        return [{'op':'mask','params':{'name':'global','spec':{'kind':'brush','dabs':[
                    {'point':[.2,.3],'radius':.15},{'point':[.6,.7],'radius':.1,'erase':False}]}}},
                {'op':'exposure','params':{'Exposure2012':.1}},
                {'op':'clarity','params':{'amount':-.2,'target':'global'}},
                {'op':'dehaze','params':{'amount':.15}},
                {'op':'local_hue','params':{'target':'global','LocalHue':.2,'CorrectionAmount':1.25}},
                {'op':'local_toning','params':{'target':'global','LocalToningHue':235,'LocalToningSaturation':.3,'CorrectionAmount':.8}}]

    def force(self,model,choices):
        with torch.no_grad():
            for name,value in choices.items():
                index=model._heads[name];head=model.config.heads[index]
                model.output_heads[index].weight.zero_()
                if head.kind=='presence':model.output_heads[index].bias.fill_(80 if value else -80)
                else:
                    model.output_heads[index].bias.fill_(-80)
                    model.output_heads[index].bias[head.values.index(value)]=80

    def test_complete_nineteen_profile_scores_new_S_selections_and_exact_G_raster_V(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();calls=self.calls()
        result=self.run_native(model,renderer,bank,teacher_calls=calls)
        self.assertEqual(result['terminal'],'complete');self.assertEqual(digest(result['restored_original_calls']),digest(calls))
        self.assertEqual([p['stage'] for p in result['plans']],['S','G','V'])
        self.assertEqual(result['V_queries'],8);self.assertEqual(meter.snapshot()['used_calls'],1)
        self.assertEqual(result['condition']['numeric_operations'],list(OPERATIONS))
        self.assertEqual(result['condition']['numeric_profile']['version'],'coherent-native-mask-nineteen-numeric-editor/1')
        names={p.query.head for p in result['literal_prefix']}
        self.assertTrue(all(op+'_presence' in names and op+'_fields' in names for op in native.EXTRA))

    def test_own_reference_trace_probability_and_all_extra_gradients_without_update(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank(grad=True);other=self.bank('reference')
        result=self.run_native(model,renderer,bank,teacher_calls=self.calls())
        replay=self.run_native(frozen_reference(model),renderer,other,replay=result)
        self.assertEqual(result['trace'],replay['trace']);self.assertEqual(result['program'],replay['program'])
        torch.testing.assert_close(result['scores']['whole_log_prob'].detach(),replay['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        names=['clarity_presence','dehaze_fields','clarity__amount','dehaze__amount','local_hue__LocalHue','local_toning__CorrectionAmount']
        variables=tuple(model.output_heads[model._heads[name]].weight for name in names)+(model.raster_projection.weight,bank.hidden_states[0],bank.hidden_states[2])
        grads=torch.autograd.grad(result['scores']['sft_loss'],variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in grads))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(result['decoder_fingerprint_before'],result['decoder_fingerprint_after']);self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_new_current_value_targets_do_not_enter_S_G_or_V_queries(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();a=self.calls();b=copy.deepcopy(a)
        b[2]['params']['amount']=.4;b[4]['params']['CorrectionAmount']=.5;b[5]['params']['LocalToningHue']=45
        left=self.run_native(model,renderer,bank,teacher_calls=a);right=self.run_native(model,renderer,bank,teacher_calls=b)
        self.assertEqual(left['plans'],right['plans'])
        for stage in ('S','G','V'):
            for x,y in zip(left['stage_raws'][stage],right['stage_raws'][stage]):torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_nested_native_profile_own_reference_scores_T_before_actual_G_raster_V(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference')
        self.assertTrue(set(joint._storage((*a.hidden_states,a.attention_mask))).isdisjoint(
            joint._storage((*b.hidden_states,b.attention_mask))))
        calls=self.calls();brush=calls[0]['params']['spec']
        calls[0]['params']['spec']={'kind':'combine','components':[
            {'mode':'add','spec':brush},
            {'mode':'subtract','spec':{'kind':'linear','zero':[.1,.2],'full':[.8,.7]}}]}
        result=self.run_native(model,renderer,a,teacher_calls=calls)
        reference=self.run_native(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['trace'],reference['trace'])
        self.assertEqual([p['stage'] for p in result['plans']],['S','T1','G','V'])
        self.assertEqual(set(result['scores']['stage_nll']),{'S','T','G','V'})
        self.assertEqual(digest(result['restored_original_calls']),digest(calls))
        torch.testing.assert_close(result['scores']['whole_log_prob'].detach(),
                                   reference['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_optional_dehaze_color_stays_absent_or_scored_native_default_atom(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank()
        a=self.run_native(model,renderer,bank,teacher_calls=[{'op':'dehaze','params':{'amount':.2}}])
        b=self.run_native(model,renderer,bank,teacher_calls=[{'op':'dehaze','params':{'amount':.2,'color':1}}])
        self.assertEqual(a['V_queries'],1);self.assertEqual(b['V_queries'],2)
        self.assertNotIn('color',a['program'][0]['params']);self.assertEqual(b['program'][0]['params']['color'],1)
        queries=b['plans'][-1]['queries'];index=next(i for i,q in enumerate(queries) if q['head']=='dehaze__color')
        head=model.config.heads[model._heads['dehaze__color']];law=head.distribution(b['stage_raws']['V'][index])
        self.assertEqual(float(law.log_prob(1).detach()),float(law.atom_log_mass(1).detach()))
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_old_default_guard_rejects_union_profile_and_native_wrapper_rejects_override(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank()
        options=dict(numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                     **resource_bounds(self.schema),max_fingerprint_bytes=2**26,teacher_calls=[])
        with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,**options)
        with self.assertRaises(ValueError):self.run_native(model,renderer,bank,teacher_calls=[],_numeric_profile=NativeJointProfile(self.schema))
        self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_fake_subclass_and_rebound_receiver_reject_before_forward_or_RNG(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();seen=[]
        class Fake:
            def verify(self,*args):raise AssertionError('unapproved verify executed')
        class Subclass(NativeJointProfile):pass
        rebound=NativeJointProfile(self.schema);other=NativeJointProfile(self.schema);rebound.config=other.config
        gen=torch.Generator().manual_seed(4302);before=gen.get_state().clone()
        hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            for profile in (Fake(),Subclass(self.schema),rebound):
                with self.assertRaises(ValueError):
                    joint.run_joint_editor(model,bank,renderer,self.source,self.schema,_numeric_profile=profile,
                        numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                        **resource_bounds(self.schema),max_fingerprint_bytes=2**26,generator=gen)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(before,gen.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_profile_operation_or_receiver_mutation_after_forward_holds_before_RNG(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();profile=NativeJointProfile(self.schema)
        other=NativeJointProfile(self.schema);gen=torch.Generator().manual_seed(4303);before=gen.get_state().clone()
        def change(m,args,result):profile.slots=other.slots
        hook=model.register_forward_hook(change)
        try:
            with self.assertRaises(ValueError):
                joint.run_joint_editor(model,bank,renderer,self.source,self.schema,_numeric_profile=profile,
                    numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                    **resource_bounds(self.schema),max_fingerprint_bytes=2**26,generator=gen)
        finally:hook.remove()
        self.assertTrue(torch.equal(before,gen.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)
        profile=NativeJointProfile(self.schema);profile.operations=tuple(op for op in OPERATIONS if op!='dehaze')
        with self.assertRaises(ValueError):profile.verify(self.schema)

    def test_count_stop_and_own_reference_preserve_new_operation_selection_prefix(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference')
        self.force(model,{op+'_presence':False for op in OPERATIONS})
        self.force(model,{'mask_count':16,'node_kind':'brush','fields_brush':(),'count_brush':1024})
        result=self.run_native(model,renderer,a,generator=torch.Generator().manual_seed(4304))
        replay=self.run_native(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'stopped');self.assertEqual(result['trace'],replay['trace'])
        self.assertIsNone(result['program']);self.assertEqual(result['neural_passes'],1)
        self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_generated_no_mask_profile_excludes_local_only_selections(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference')
        self.force(model,{op+'_presence':False for op in OPERATIONS});self.force(model,{'mask_count':0,'dehaze_presence':True})
        result=self.run_native(model,renderer,a,generator=torch.Generator().manual_seed(4305))
        replay=self.run_native(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['trace'],replay['trace'])
        self.assertEqual([c['op'] for c in result['program']],['dehaze'])
        self.assertTrue(all(q['operation'] not in ('local_hue','local_toning') or q['target_slot']>=0 for q in result['plans'][0]['queries']))
        self.assertTrue(all(p.query.operation not in ('local_hue','local_toning') for p in result['literal_prefix']))
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_actual_native_initial_and_replace_render_from_immutable_original(self):
        renderer,meter,directory=self.factory(cap=5);model=self.model();bank=self.bank();calls=self.calls()
        policy=digest({'native19':model.fingerprint(max_tensor_bytes=2**26),'meter':renderer.qualification_identity})
        episode=DurableReplacementEpisode.create(directory/'episode.sqlite',ToolsSession.diagnostic(renderer,self.source),
            policy_identity_sha256=policy,request_sha256=digest({'mechanical_empty':digest([])}),requirement_ids=['mechanical'],
            assessor_identity_sha256=digest('native19 mechanical fixture assessor'),comparison_identity_sha256=digest('unused independent comparison'))
        self.addCleanup(episode.close)
        result={}
        def initial(ticket):
            result.update(self.run_native(model,renderer,bank,teacher_calls=calls));return payload(result['program'])
        first=episode.generate_and_execute(initial,policy_identity_sha256=policy)
        self.assertEqual(first['status'],'valid')
        evidence={'actual_program_sha256':digest(first['calls']),'expected_program_sha256':digest([]),'diagnostic_only':True}
        self.assertNotEqual(evidence['actual_program_sha256'],evidence['expected_program_sha256'])
        trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':first['attempt_id'],
                 'output_sha256':first['output_sha256'],'assessor_identity_sha256':digest('native19 mechanical fixture assessor'),
                 'flags':['partial'],'evidence_sha256':digest(evidence)}
        repair=episode.generate_and_execute(lambda ticket:payload(self.run_native(model,renderer,bank,teacher_calls=[])['program']),
            policy_identity_sha256=policy,repair_trigger=trigger)
        expected,_=renderer.prepare(self.source).render([])
        self.assertEqual(repair['status'],'valid');np.testing.assert_array_equal(episode.image('current'),expected)
        self.assertEqual(meter.snapshot()['used_calls'],4)
        (directory/'ONE_PLUS_ONE.json').write_text(json.dumps({'initial':first,'repair':repair,'meter':meter.snapshot(),
            'mechanical_evidence':evidence,'snapshot':episode.snapshot(),'training_updates':0,'neural_assessor_qualified':False},indent=2)+'\n')


if __name__=='__main__':unittest.main()
