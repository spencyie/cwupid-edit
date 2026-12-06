"""Tiny random CPU/native20 mechanics; all math pixels preregistered/metred."""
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
import torch.nn.functional as F
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder, frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_joint_editor_v1 import controller as joint
from policy_joint_native_editor_v1 import controller as nineteen
from policy_native_numeric_profile_v1 import controller as native
from policy_render_meter_v1 import metered_renderer
from policy_replace_v1 import DurableReplacementEpisode
from policy_tools_v4 import ToolsSession, payload
from . import (HSLJointProfile, OPERATIONS, hsl_joint_config, resource_bounds,
               project_teacher, run_joint_hsl_editor)

E=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


class HSLRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema=json.loads((E/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']

    def test_twenty_exact_domain_uses24_logits_and_source_order_without_exponential_table(self):
        p=HSLJointProfile(self.schema);self.assertEqual(len(OPERATIONS),20)
        self.assertEqual(set(OPERATIONS)-set(nineteen.OPERATIONS),{'hsl'});self.assertNotIn('hsl',p.fieldsets)
        cfg=p.config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)
        h=next(h for h in cfg.heads if h.name=='hsl_fields')
        self.assertEqual((h.kind,h.output_width,h.feature_width,h.minimum,h.maximum),('knot_vector',24,24,1,24))
        self.assertEqual(p.hsl_fields,p.layout.subsets['hsl'].fields)
        for name in ('verify','slots','config','project_teacher','resource_bounds','value_head','value_field','fieldset_observed','fieldset_selected'):
            self.assertIs(getattr(p,name).__func__,HSLJointProfile.__dict__[name])
        self.assertEqual(sum(op=='hsl' for op,target in p.slots(self.schema,16)),17)

    def test_hsl_subset_probability_matches_independent_closed_form_and_derivative(self):
        p=HSLJointProfile(self.schema);cfg=p.config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)
        h=next(h for h in cfg.heads if h.name=='hsl_fields');logits=torch.linspace(-2,2,24,dtype=torch.float64,requires_grad=True)
        law=h.distribution(logits);bits=tuple(i%3==0 for i in range(24));mask=torch.tensor(bits)
        normalizer=torch.log(-torch.expm1(F.logsigmoid(-logits).sum()))
        expected=torch.where(mask,F.logsigmoid(logits),F.logsigmoid(-logits)).sum()-normalizer
        torch.testing.assert_close(law.log_normalizer(),normalizer,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(law.log_prob(bits),expected,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(torch.autograd.grad(law.log_prob(bits),logits,retain_graph=True)[0],
                                   torch.autograd.grad(expected,logits)[0],atol=1e-13,rtol=1e-13)
        self.assertEqual(float(law.log_prob((False,)*24).detach()),-float('inf'))
        self.assertTrue(bool(torch.isfinite(law.log_prob((True,)*24))))

    def test_exact_reversible_fields_bit_order_and_invalid_presentations(self):
        p=HSLJointProfile(self.schema);fields=tuple(p.hsl_fields[i] for i in (0,7,16,23))
        bits=p.fieldset_observed('hsl',fields);self.assertEqual(sum(bits),4)
        self.assertEqual(p.fieldset_selected('hsl',bits),fields)
        self.assertEqual(p.fieldset_selected('hsl',list(bits)),fields)
        self.assertEqual(p.fieldset_observed('dehaze',('amount',)),('amount',))
        self.assertEqual(p.fieldset_selected('dehaze',('amount',)),('amount',))
        self.assertEqual(p.fieldset_selected('dehaze',['amount']),('amount',))
        for fields in ((),('unknown',),(p.hsl_fields[0],p.hsl_fields[0]),(p.hsl_fields[1],p.hsl_fields[0])):
            with self.assertRaises(ValueError):p.fieldset_observed('hsl',fields)
        for bits in ((False,)*24,(True,)*23,(1,)*24,'1'*24):
            with self.assertRaises(ValueError):p.fieldset_selected('hsl',bits)

    def test_whole_projection_exact_original_local_targets_types_and_unsupported_holds(self):
        calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[0,0],'full':[1,0]}}},
               {'op':'hsl','params':{'target':'global','HueAdjustmentRed':-0.0,'SaturationAdjustmentBlue':100}},
               {'op':'dehaze','params':{'amount':.2}}]
        p=project_teacher(calls,self.schema);self.assertEqual(digest(joint._restore_teacher(p['calls'],p,self.schema)),digest(calls))
        self.assertIn(('hsl',0),p['selected']);self.assertNotIn(('hsl',-1),p['selected'])
        with self.assertRaises(ValueError):project_teacher(calls+[{'op':'curves','params':{}}],self.schema)

    def test_hsl_domains_default_atoms_and_complete_event_allowance(self):
        p=HSLJointProfile(self.schema);old=nineteen.resource_bounds(self.schema);new=p.resource_bounds(self.schema)
        self.assertEqual(new['max_prefix_events'],old['max_prefix_events']+34)
        for f in p.hsl_fields:
            h=p.heads[p.value_head('hsl',f)]
            self.assertEqual((h.low,h.high,h.defaults),(-100,100,(0,)))
        p.hsl_fields=tuple(reversed(p.hsl_fields))
        with self.assertRaises(ValueError):p.verify(self.schema)

    def test_nested_native_and_joint_source_keys_do_not_collide_and_drift_is_held(self):
        p=HSLJointProfile(self.schema);original=native._code
        self.assertEqual(p.identity['source_sha256']['native/controller.py'],original()['controller.py'])
        self.assertEqual(p.identity['source_sha256']['joint/controller.py'],joint._code()['controller.py'])
        with patch.object(native,'_code',lambda:{**original(),'controller.py':'0'*64}):
            with self.assertRaises(ValueError):p.verify(self.schema)


class HSLJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        HSLRegistryTests.setUpClass.__func__(cls);torch.set_num_threads(1);fixtures.RasterTests.setUpClass()
        cls.source=fixtures.RasterTests.source
        cls.evidence=Path(os.environ.get('POLICY_JOINT_HSL_EVIDENCE',tempfile.mkdtemp(prefix='hsl20-math-')))
        cls.evidence.mkdir(parents=True,exist_ok=True)

    def factory(self,cap=8):
        directory=self.evidence/self._testMethodName;index=0
        while (directory/str(index)).exists():index+=1
        directory=directory/str(index);directory.mkdir(parents=True)
        renderer,meter=metered_renderer(directory/'renders.sqlite',fixtures.RasterTests.renderer.F,
            run_id='hsl20-'+self._testMethodName+'-'+str(index),max_calls=cap,deadline_unix=int(time.time())+600,
            create=True,look_catalog={})
        self.addCleanup(meter.close);return renderer,meter,directory

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(4401)
            return SharedDecoder(hsl_joint_config(self.schema,memory_width=12,memory_layers=(0,2),width=16,
                layers=2,attention_heads=4,feedforward_width=64)).double().eval()

    def bank(self,role='editor',grad=False):return memory(role=role,grad=grad,source=fixtures.RasterTests.source_sha)

    def options(self):
        return dict(numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                    **resource_bounds(self.schema),max_fingerprint_bytes=2**26)

    def run_hsl(self,model,renderer,bank,**options):
        return run_joint_hsl_editor(model,bank,renderer,self.source,self.schema,**self.options(),**options)

    def calls(self):
        p=HSLJointProfile(self.schema)
        return [{'op':'mask','params':{'name':'global','spec':{'kind':'combine','components':[
                    {'mode':'add','spec':{'kind':'brush','dabs':[{'point':[.2,.3],'radius':.15},{'point':[.6,.7],'radius':.1,'erase':False}]}},
                    {'mode':'subtract','spec':{'kind':'linear','zero':[.1,.2],'full':[.8,.7]}}]}}},
                {'op':'hsl','params':{f:(0 if i%3==0 else -100 if i%3==1 else 100) for i,f in enumerate(p.hsl_fields)}},
                {'op':'hsl','params':{'target':'global','HueAdjustmentRed':.25,'LuminanceAdjustmentAqua':-0.,'SaturationAdjustmentBlue':17}},
                {'op':'exposure','params':{'Exposure2012':.1}},
                {'op':'clarity','params':{'amount':-.2,'target':'global'}},
                {'op':'dehaze','params':{'amount':.15}},
                {'op':'local_hue','params':{'target':'global','LocalHue':.2,'CorrectionAmount':1.25}},
                {'op':'local_toning','params':{'target':'global','LocalToningHue':235,'LocalToningSaturation':.3,'CorrectionAmount':.8}}]

    def force(self,model,choices):
        with torch.no_grad():
            for name,value in choices.items():
                index=model._heads[name];head=model.config.heads[index];layer=model.output_heads[index]
                layer.weight.zero_()
                if head.kind=='presence':layer.bias.fill_(80 if value else -80)
                elif head.kind=='knot_vector':layer.bias.copy_(torch.tensor(value,dtype=layer.bias.dtype))
                else:layer.bias.fill_(-80);layer.bias[head.values.index(value)]=80

    def assert_own(self,a,b):
        self.assertTrue(set(joint._storage((*a.hidden_states,a.attention_mask))).isdisjoint(joint._storage((*b.hidden_states,b.attention_mask))))

    def test_dense_global_local_HSL_exact_types_omissions_and_nested_native_execution(self):
        renderer,meter,_=self.factory();result=self.run_hsl(self.model(),renderer,self.bank(),teacher_calls=self.calls())
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['V_queries'],35)
        self.assertEqual([p['stage'] for p in result['plans']],['S','T1','G','V'])
        self.assertEqual(digest(result['restored_original_calls']),digest(self.calls()))
        self.assertEqual(len(result['selected'][('hsl',-1)]),24);self.assertEqual(len(result['selected'][('hsl',0)]),3)
        self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_whole_trace_own_reference_derivatives_without_updates(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank(grad=True);b=self.bank('reference');self.assert_own(a,b)
        result=self.run_hsl(model,renderer,a,teacher_calls=self.calls())
        reference=self.run_hsl(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['trace'],reference['trace']);self.assertEqual(result['program'],reference['program'])
        torch.testing.assert_close(result['scores']['whole_log_prob'].detach(),reference['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        names=('hsl_fields','HueAdjustmentRed','LuminanceAdjustmentAqua','SaturationAdjustmentBlue')
        variables=tuple(model.output_heads[model._heads[n]].weight for n in names)+(model.raster_projection.weight,a.hidden_states[0],a.hidden_states[2])
        grads=torch.autograd.grad(result['scores']['sft_loss'],variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in grads))
        self.assertTrue(all(p.grad is None for p in model.parameters()));self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_current_HSL_values_do_not_leak_into_stage_queries(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();a=self.calls();b=copy.deepcopy(a)
        b[1]['params']['HueAdjustmentRed']=7;b[2]['params']['SaturationAdjustmentBlue']=33
        left=self.run_hsl(model,renderer,bank,teacher_calls=a);right=self.run_hsl(model,renderer,bank,teacher_calls=b)
        self.assertEqual(left['plans'],right['plans'])
        for stage in ('S','T1','G','V'):
            for x,y in zip(left['stage_raws'][stage],right['stage_raws'][stage]):torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_JSON_transported_HSL_and_ordinary_fieldsets_reference_replay_exactly(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference');self.assert_own(a,b)
        result=self.run_hsl(model,renderer,a,teacher_calls=self.calls())
        transported=json.loads(json.dumps({k:result[k] for k in ('trace','storage_integrity','backbone_component_sha256')}))
        events={s['path']:s for s in transported['trace']['steps'] if s['kind']=='event'}
        self.assertTrue(any(type(s['value']) is list and s['value'] and type(s['value'][0]) is bool for s in events.values()))
        self.assertTrue(any(type(s['value']) is list and s['value'] and type(s['value'][0]) is str for s in events.values()))
        reference=self.run_hsl(frozen_reference(model),renderer,b,replay=transported)
        self.assertEqual(result['trace'],reference['trace']);self.assertEqual(result['program'],reference['program'])
        torch.testing.assert_close(result['scores']['whole_log_prob'].detach(),reference['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_actual_subset_changes_V_addresses_and_prior_is_complete24_boolean_vector(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();a=[{'op':'hsl','params':{'HueAdjustmentRed':1}}]
        b=[{'op':'hsl','params':{f:1 for f in HSLJointProfile(self.schema).hsl_fields}}]
        left=self.run_hsl(model,renderer,bank,teacher_calls=a);right=self.run_hsl(model,renderer,bank,teacher_calls=b)
        self.assertEqual(left['plans'][0],right['plans'][0]);self.assertEqual((left['V_queries'],right['V_queries']),(1,24))
        for result,count in ((left,1),(right,24)):
            bit=next(e.value for e in result['literal_prefix'] if e.query.head=='hsl_fields')
            self.assertEqual((len(bit),sum(bit)),(24,count));self.assertTrue(all(type(v) is bool for v in bit))
            self.assertEqual({q['head'] for q in result['plans'][-1]['queries']},set(result['selected'][('hsl',-1)]))
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_generated_all_negative_HSL_logits_sample_nonempty_without_resampling_and_replay(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference');self.assert_own(a,b)
        self.force(model,{op+'_presence':False for op in OPERATIONS});self.force(model,{'mask_count':0,'hsl_presence':True,'hsl_fields':(-80.,)*24})
        result=self.run_hsl(model,renderer,a,generator=torch.Generator().manual_seed(4402))
        reference=self.run_hsl(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['trace'],reference['trace'])
        self.assertEqual([c['op'] for c in result['program']],['hsl']);self.assertEqual(result['V_queries'],1)
        self.assertEqual(sum(e.query.head=='hsl_fields' for e in result['literal_prefix']),1)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_operation_count_stop_keeps_HSL_selection_score_before_dependent_work(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference');self.assert_own(a,b)
        self.force(model,{op+'_presence':True for op in OPERATIONS})
        self.force(model,{'mask_count':16,'node_kind':'brush','fields_brush':(),'count_brush':1024,'hsl_fields':(-80.,)*24})
        result=self.run_hsl(model,renderer,a,generator=torch.Generator().manual_seed(4403))
        reference=self.run_hsl(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'stopped');self.assertEqual(result['trace'],reference['trace'])
        self.assertTrue(any(e.query.head=='hsl_fields' for e in result['literal_prefix']))
        self.assertEqual(result['neural_passes'],1);self.assertIsNone(result['program']);self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_old15_19_guards_wrapper_and_fake_subclass_rebound_callback_hold(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();seen=[];g=torch.Generator().manual_seed(4404);before=g.get_state().clone()
        with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,**self.options(),teacher_calls=[])
        with self.assertRaises(ValueError):nineteen.run_joint_native_editor(model,bank,renderer,self.source,self.schema,**self.options(),teacher_calls=[])
        with self.assertRaises(ValueError):self.run_hsl(model,renderer,bank,teacher_calls=[],_numeric_profile=HSLJointProfile(self.schema))
        class Fake:
            def verify(self,*args):raise AssertionError('fake verify called')
        class Subclass(HSLJointProfile):pass
        rebound=HSLJointProfile(self.schema);other=HSLJointProfile(self.schema);rebound.fieldset_selected=other.fieldset_selected
        hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            for profile in (Fake(),Subclass(self.schema),rebound):
                with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,
                    **self.options(),generator=g,_numeric_profile=profile)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(before,g.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_callback_receiver_mutation_after_forward_holds_before_RNG(self):
        renderer,meter,_=self.factory();model=self.model();profile=HSLJointProfile(self.schema);other=HSLJointProfile(self.schema)
        g=torch.Generator().manual_seed(4405);before=g.get_state().clone()
        hook=model.register_forward_hook(lambda *args:setattr(profile,'fieldset_observed',other.fieldset_observed))
        try:
            with self.assertRaises(ValueError):joint.run_joint_editor(model,self.bank(),renderer,self.source,self.schema,
                **self.options(),generator=g,_numeric_profile=profile)
        finally:hook.remove()
        self.assertTrue(torch.equal(before,g.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_native_owner_code_drift_after_forward_holds_before_RNG(self):
        renderer,meter,_=self.factory();model=self.model();g=torch.Generator().manual_seed(4406);before=g.get_state().clone()
        original=native._code;state={'changed':False}
        def code():return {**original(),**({'controller.py':'0'*64} if state['changed'] else {})}
        hook=model.register_forward_hook(lambda *args:state.update(changed=True))
        try:
            with patch.object(native,'_code',code):
                with self.assertRaises(ValueError):self.run_hsl(model,renderer,self.bank(),generator=g)
        finally:hook.remove()
        self.assertTrue(torch.equal(before,g.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_actual_HSL_native_initial_and_replace_use_immutable_original(self):
        renderer,meter,directory=self.factory(cap=5);model=self.model();bank=self.bank()
        policy=digest({'hsl20':model.fingerprint(max_tensor_bytes=2**26),'meter':renderer.qualification_identity})
        assessor=digest('hsl20 mechanical empty-control diagnostic')
        episode=DurableReplacementEpisode.create(directory/'episode.sqlite',ToolsSession.diagnostic(renderer,self.source),
            policy_identity_sha256=policy,request_sha256=digest({'mechanical_empty':digest([])}),requirement_ids=['mechanical'],
            assessor_identity_sha256=assessor,comparison_identity_sha256=digest('unused comparison'))
        self.addCleanup(episode.close)
        first=episode.generate_and_execute(lambda ticket:payload(self.run_hsl(model,renderer,bank,teacher_calls=self.calls())['program']),policy_identity_sha256=policy)
        self.assertEqual(first['status'],'valid');evidence={'actual':digest(first['calls']),'expected':digest([]),'mechanical_only':True}
        self.assertNotEqual(evidence['actual'],evidence['expected'])
        trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':first['attempt_id'],'output_sha256':first['output_sha256'],
            'assessor_identity_sha256':assessor,'flags':['partial'],'evidence_sha256':digest(evidence)}
        repair=episode.generate_and_execute(lambda ticket:payload(self.run_hsl(model,renderer,bank,teacher_calls=[])['program']),
            policy_identity_sha256=policy,repair_trigger=trigger)
        expected,_=renderer.prepare(self.source).render([])
        self.assertEqual(repair['status'],'valid');np.testing.assert_array_equal(episode.image('current'),expected)
        self.assertEqual(meter.snapshot()['used_calls'],4)
        (directory/'ONE_PLUS_ONE.json').write_text(json.dumps({'initial':first,'repair':repair,'meter':meter.snapshot(),
            'mechanical_evidence':evidence,'snapshot':episode.snapshot(),'training_updates':0,'neural_assessor_qualified':False},indent=2)+'\n')


if __name__=='__main__':unittest.main()
