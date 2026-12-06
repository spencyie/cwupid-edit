"""Tiny random coherent curve fixtures; every math render is durably bounded."""
import copy,json,os,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from action_units_v2 import digest
from policy_decoder_v1 import SharedDecoder,QueryKey,frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_joint_editor_v1 import controller as joint
from policy_joint_mixed_editor_v1 import controller as mixed
from policy_curve_program_events_v1 import events as curves
from policy_parametric_split_events_v1 import SplitNumericalHold
from policy_render_meter_v1 import metered_renderer
from policy_replace_v1 import DurableReplacementEpisode
from policy_tools_v4 import ToolsSession,payload
from . import CurveJointProfile,OPERATIONS,curve_joint_config,resource_bounds,project_teacher,run_joint_curve_editor

E=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


def query(value):
    value=copy.deepcopy(value);value['tree_path']=tuple(value['tree_path']);return QueryKey(**value)


class CurveRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.schema=json.loads((E/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']

    def test_exact23_config_and_curve_neural_domains(self):
        p=CurveJointProfile(self.schema);cfg=p.config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)
        self.assertEqual(len(OPERATIONS),23);self.assertEqual(set(OPERATIONS)-set(mixed.OPERATIONS),{'curves'})
        h={h.name:h for h in cfg.heads};self.assertEqual(len(h['curves_fields'].values),255)
        self.assertEqual(len(h['curves_channels'].values),16);self.assertIn((),h['curves_channels'].values)
        self.assertEqual((h['coverage_curve_x'].size,h['coverage_curve_x'].minimum,h['coverage_curve_x'].maximum),(256,2,64))
        self.assertEqual(len(p.phase_S_queries(self.schema,16)),17)

    def test_full_original_projection_keeps_typed_mixed_and_empty_curves(self):
        calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[0,0],'full':[1,0]}}},
            {'op':'curves','params':{'curves':{},'target':'global'}},
            {'op':'curves','params':{'ParametricShadowSplit':20.5,'ParametricMidtoneSplit':50,'ParametricHighlightSplit':80.25}},
            {'op':'grain','params':{'GrainSeed':2147483647.0}}, {'op':'bw','params':{'ConvertToGrayscale':'False'}}]
        p=project_teacher(calls,self.schema);self.assertEqual(digest(joint._restore_teacher(p['calls'],p,self.schema)),digest(calls))
        with self.assertRaises(ValueError):project_teacher(calls+[{'op':'look','params':{'name':'Modern 01'}}],self.schema)

    def test_curve_minimum_reservation_and_actual14th_vector_stops_without_support_pruning(self):
        p=CurveJointProfile(self.schema);selected={('curves',slot):('curves',) for slot in p.curves.slots}
        selections=[p.curves.selection(('curves',),curves.CHANNELS,target_slot=slot) for slot in p.curves.slots]
        plan=p.phase_G_plan(selections);self.assertEqual(len(plan),68)
        values={entry['event_path']:tuple(i<64 for i in range(256)) for entry in plan[:13]}
        a=p.phase_bound(selected,selections,values,masks=16,noncurve_points=32,limits=joint.LIMITS)
        values[plan[13]['event_path']]=tuple(i<64 for i in range(256))
        b=p.phase_bound(selected,selections,values,masks=16,noncurve_points=32,limits=joint.LIMITS)
        self.assertTrue(a['necessary_count_bounds_fit']);self.assertFalse(b['necessary_count_bounds_fit'])
        self.assertEqual((a['minimum_points'],b['minimum_points']),(974,1036))

    def test_actual_G_addresses_and_native_split_dependency_order(self):
        p=CurveJointProfile(self.schema);fields=tuple(sorted(('curves',*curves.SPLIT_FIELDS)))
        selections=[p.curves.selection(fields,(curves.CHANNELS[0],),target_slot=-1)];g=p.phase_G_plan(selections)[0]
        a={g['event_path']:tuple(i in (0,80,255) for i in range(256))};b={g['event_path']:tuple(i in (0,120,255) for i in range(256))}
        left=p.phase_V_plan(selections,a);right=p.phase_V_plan(selections,b)
        self.assertEqual([e['field'] for e in left if e['kind']=='split'],list(curves.SPLIT_FIELDS))
        self.assertNotEqual([e['event_path'] for e in left],[e['event_path'] for e in right])

    def test_source_receivers_templates_and_registry_mutation_are_held(self):
        p=CurveJointProfile(self.schema);other=CurveJointProfile(self.schema)
        p.numeric.value_head=other.numeric.value_head
        with self.assertRaises(ValueError):p.verify(self.schema)
        p=CurveJointProfile(self.schema);p.curves._split_templates[()]=p.curves._split_templates[(curves.SPLIT_FIELDS[0],)]
        with self.assertRaises(ValueError):p.verify(self.schema)

    def test_complete_domain_bounds_include_S_channels_and_G_vectors(self):
        p=CurveJointProfile(self.schema);old=mixed.resource_bounds(self.schema);new=p.resource_bounds(self.schema)
        self.assertEqual(new['max_prefix_events'],old['max_prefix_events']+7*17)
        self.assertGreaterEqual(new['max_stage_queries'],10240+68)
        for name in ('verify','slots','config','project_teacher','resource_bounds','value_head','value_field','fieldset_observed','fieldset_selected',*p.identity['phase_methods']):
            self.assertIs(getattr(p,name).__func__,CurveJointProfile.__dict__[name])

    def test_prepared_V_context_is_owned_single_use_gradient_live_and_raw_byte_guarded(self):
        p=CurveJointProfile(self.schema);selection=[p.curves.selection(('ParametricDarks',),None,target_slot=-1)]
        plan=p.phase_V_plan(selection,{});entry=plan[0];raw=torch.zeros(4,dtype=torch.float64,requires_grad=True)
        context=p.phase_validate_V(plan,{entry['event_path']:raw},selections=selection,g_values={})
        law=p.phase_V_law(entry,raw,selections=selection,g_values={},previous_values={},context=context)
        gradient=torch.autograd.grad(law.log_prob(0),raw)[0]
        self.assertTrue(bool(torch.isfinite(gradient).all()));self.assertGreater(float(gradient.abs().sum()),0)
        self.assertIsInstance(p.phase_finish_V(context,{entry['event_path']:0}),dict)
        with self.assertRaises(ValueError):p.phase_finish_V(context,{entry['event_path']:0})
        context=p.phase_validate_V(plan,{entry['event_path']:raw},selections=selection,g_values={})
        p.phase_V_law(entry,raw,selections=selection,g_values={},previous_values={},context=context)
        raw.data[0]+=.25
        with self.assertRaises(ValueError):p.phase_finish_V(context,{entry['event_path']:0})
        other=CurveJointProfile(self.schema);raw2=torch.zeros(4,dtype=torch.float64)
        foreign=other.phase_validate_V(plan,{entry['event_path']:raw2},selections=selection,g_values={})
        with self.assertRaises(ValueError):p.phase_V_law(entry,raw2,selections=selection,g_values={},previous_values={},context=foreign)
        p.context_limits['max_raw_bytes']=0
        with self.assertRaises(ValueError):p.verify(self.schema)


class CurveJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        CurveRegistryTests.setUpClass.__func__(cls);torch.set_num_threads(1);fixtures.RasterTests.setUpClass();cls.source=fixtures.RasterTests.source
        cls.evidence=Path(os.environ.get('POLICY_JOINT_CURVE_EVIDENCE',tempfile.mkdtemp(prefix='curve23-math-')));cls.evidence.mkdir(parents=True,exist_ok=True)

    def factory(self,cap=8):
        directory=self.evidence/self._testMethodName;index=0
        while (directory/str(index)).exists():index+=1
        directory=directory/str(index);directory.mkdir(parents=True)
        renderer,meter=metered_renderer(directory/'renders.sqlite',fixtures.RasterTests.renderer.F,run_id='curve23-'+self._testMethodName+'-'+str(index),max_calls=cap,deadline_unix=int(time.time())+900,create=True,look_catalog={})
        self.addCleanup(meter.close);return renderer,meter,directory

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(4601)
            return SharedDecoder(curve_joint_config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)).double().eval()

    def bank(self,role='editor',grad=False):return memory(role=role,grad=grad,source=fixtures.RasterTests.source_sha)

    def run_curve(self,model,renderer,bank,**options):
        return run_joint_curve_editor(model,bank,renderer,self.source,self.schema,numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),**resource_bounds(self.schema),max_fingerprint_bytes=2**26,**options)

    def calls(self):
        return [{'op':'mask','params':{'name':'global','spec':{'kind':'combine','components':[{'mode':'add','spec':{'kind':'brush','dabs':[{'point':[.2,.3],'radius':.15},{'point':[.6,.7],'radius':.1,'erase':False}]}}]}}},
            {'op':'curves','params':{'curves':{curves.CHANNELS[0]:[[0,0],[80,100],[255,255]],curves.CHANNELS[1]:[[0,20],[120,130],[255,240]]},'ParametricDarks':-5,'ParametricHighlights':2,'ParametricLights':3,'ParametricShadows':0,'ParametricShadowSplit':20.5,'ParametricMidtoneSplit':50,'ParametricHighlightSplit':80.25}},
            {'op':'curves','params':{'target':'global','curves':{}}},
            {'op':'exposure','params':{'Exposure2012':.1}}, {'op':'hsl','params':{'HueAdjustmentRed':.2}},
            {'op':'bw','params':{'ConvertToGrayscale':'False','GrayMixerRed':3}}, {'op':'grain','params':{'GrainSeed':2147483647.0,'GrainAmount':0}}]

    def force(self,model,choices):
        with torch.no_grad():
            for name,value in choices.items():
                index=model._heads[name];head=model.config.heads[index];layer=model.output_heads[index];layer.weight.zero_()
                if head.kind=='presence':layer.bias.fill_(80 if value else -80)
                elif head.kind in ('knot_vector','normal'):layer.bias.copy_(torch.tensor(value,dtype=layer.bias.dtype))
                else:layer.bias.fill_(-80);layer.bias[head.values.index(value)]=80

    def assert_own(self,a,b):self.assertTrue(set(joint._storage((*a.hidden_states,a.attention_mask))).isdisjoint(joint._storage((*b.hidden_states,b.attention_mask))))

    def test_complete_native_curve_mixed_and_nested_mask_share_single_stage_bundles(self):
        renderer,meter,_=self.factory();result=self.run_curve(self.model(),renderer,self.bank(),teacher_calls=self.calls())
        self.assertEqual(result['terminal'],'complete');self.assertEqual([p['stage'] for p in result['plans']],['S','T1','G','V'])
        self.assertEqual(result['curve_G_queries'],2);self.assertEqual(result['curve_V_queries'],13)
        self.assertEqual(digest(result['restored_original_calls']),digest(self.calls()));self.assertTrue(all(c['op']=='mask' for c in result['sampled_structural_program']))
        plan=CurveJointProfile(self.schema).phase_V_plan(result['curve_selections'],result['curve_G'])
        expected=[e['event_path'] for e in plan if e['kind']=='split']
        actual=[e['path'] for e in result['trace']['steps'] if e['kind']=='event' and e['path'] in set(expected)]
        self.assertEqual(actual,expected)
        collection=[q['head'] for q in result['plans'][-1]['queries'] if q['head'].endswith('Split')]
        self.assertNotEqual(collection,['coverage_curves_'+f for f in curves.SPLIT_FIELDS])
        self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_JSON_own_reference_whole_probability_and_live_curve_derivatives(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank(grad=True);b=self.bank('reference');self.assert_own(a,b)
        result=self.run_curve(model,renderer,a,teacher_calls=self.calls());packet=json.loads(json.dumps({k:result[k] for k in ('trace','storage_integrity','backbone_component_sha256')}))
        reference=self.run_curve(frozen_reference(model),renderer,b,replay=packet)
        self.assertEqual(result['trace'],reference['trace']);self.assertEqual(result['program'],reference['program'])
        torch.testing.assert_close(result['scores']['whole_log_prob'].detach(),reference['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        names=('coverage_curve_x','coverage_curve_y','coverage_curves_ParametricShadowSplit')
        variables=tuple(model.output_heads[model._heads[n]].weight for n in names)+(model.raster_projection.weight,a.hidden_states[0],a.hidden_states[2])
        grads=torch.autograd.grad(result['scores']['sft_loss'],variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in grads));self.assertTrue(all(p.grad is None for p in model.parameters()));self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_current_curve_values_do_not_leak_into_any_stage_queries(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();a=self.calls();b=copy.deepcopy(a)
        b[1]['params']['curves'][curves.CHANNELS[0]][1][1]=101;b[1]['params']['ParametricShadowSplit']=21.5;b[1]['params']['ParametricLights']=4
        left=self.run_curve(model,renderer,bank,teacher_calls=a);right=self.run_curve(model,renderer,bank,teacher_calls=b)
        self.assertEqual(left['plans'],right['plans'])
        for stage in ('S','T1','G','V'):
            for x,y in zip(left['stage_raws'][stage],right['stage_raws'][stage]):torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_actual_curve_x_changes_V_query_addresses_after_one_shared_G(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();a=self.calls();b=copy.deepcopy(a);b[1]['params']['curves'][curves.CHANNELS[0]][1][0]=90
        left=self.run_curve(model,renderer,bank,teacher_calls=a);right=self.run_curve(model,renderer,bank,teacher_calls=b)
        self.assertEqual(left['plans'][:-1],right['plans'][:-1]);self.assertNotEqual(left['plans'][-1]['queries'],right['plans'][-1]['queries'])
        self.assertEqual(left['raster_observation'],right['raster_observation'])
        for x,y in zip(left['stage_raws']['G'],right['stage_raws']['G']):torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_empty_curve_object_has_scored_channel_event_but_no_G_V_or_raster(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference');self.assert_own(a,b)
        empty=self.run_curve(model,renderer,a,teacher_calls=[{'op':'curves','params':{'curves':{}}}])
        reference=self.run_curve(frozen_reference(model),renderer,b,replay=empty)
        tone=self.run_curve(model,renderer,a,teacher_calls=[{'op':'curves','params':{'ParametricDarks':0}}])
        self.assertEqual(empty['trace'],reference['trace']);self.assertEqual(empty['program'],[{'op':'curves','params':{'curves':{}}}])
        self.assertEqual([p['stage'] for p in empty['plans']],['S']);self.assertTrue(any(p.query.head=='curves_channels' for p in empty['literal_prefix']))
        self.assertFalse(any(p.query.head=='curves_channels' for p in tone['literal_prefix']));self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_sampled_G_count_stop_own_reference_and_no_unrecorded_RNG_or_render(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference');self.assert_own(a,b)
        self.force(model,{op+'_presence':False for op in OPERATIONS})
        self.force(model,{'mask_count':16,'node_kind':'linear','fields_linear':(),'curves_presence':True,'curves_fields':('curves',),'curves_channels':curves.CHANNELS,'coverage_curve_x':tuple(80. if i<64 else -80. for i in range(256))})
        generator=torch.Generator().manual_seed(4602);result=self.run_curve(model,renderer,a,generator=generator)
        reference=self.run_curve(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'stopped');self.assertEqual(result['trace'],reference['trace']);self.assertEqual(len(result['curve_G']),14)
        self.assertEqual([p['stage'] for p in result['plans']],['S','G']);self.assertIsNone(result['program']);self.assertEqual(meter.snapshot()['used_calls'],0)
        raw_by_path={query(q).event_path(p['stage']):(query(q),raw) for p in result['plans'] for q,raw in zip(p['queries'],result['stage_raws'][p['stage']])}
        own=torch.Generator().manual_seed(4602);score=result['scores']['whole_log_prob']*0
        for event in result['trace']['steps']:
            if event['kind']!='event':continue
            q,raw=raw_by_path[event['path']];law=model.config.heads[model._heads[q.head]].distribution(raw);value=law.sample(own)
            self.assertEqual(digest(value),digest(event['value']))
            if event['scored']:score=score+law.log_prob(value)
        self.assertTrue(torch.equal(own.get_state(),generator.get_state()))
        torch.testing.assert_close(score,result['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)

    def test_sampled_complete_curve_has_native_split_order_and_exact_reference(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference');self.assert_own(a,b)
        self.force(model,{op+'_presence':False for op in OPERATIONS})
        fields=tuple(sorted(('curves',*curves.SPLIT_FIELDS)))
        self.force(model,{'mask_count':0,'curves_presence':True,'curves_fields':fields,'curves_channels':(curves.CHANNELS[0],),'coverage_curve_x':tuple(80. if i in (0,255) else -80. for i in range(256))})
        for field,value in zip(curves.SPLIT_FIELDS,(25,50,75)):self.force(model,{'coverage_curves_'+field:(value,0,-80,80)})
        result=self.run_curve(model,renderer,a,generator=torch.Generator().manual_seed(4603));reference=self.run_curve(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['trace'],reference['trace'])
        params=result['program'][0]['params'];self.assertLess(params[curves.SPLIT_FIELDS[0]],params[curves.SPLIT_FIELDS[1]]);self.assertLess(params[curves.SPLIT_FIELDS[1]],params[curves.SPLIT_FIELDS[2]])
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_future_split_overflow_holds_before_any_V_RNG(self):
        renderer,meter,_=self.factory();model=self.model();generator=torch.Generator().manual_seed(4604);states=[]
        self.force(model,{op+'_presence':False for op in OPERATIONS});self.force(model,{'mask_count':0,'curves_presence':True,'curves_fields':tuple(sorted(curves.SPLIT_FIELDS))})
        def corrupt(m,args,out):
            if args[0]=='V':
                states.append(generator.get_state().clone())
                with torch.no_grad():
                    for q,raw in zip(args[1][0],out[0]):
                        if q.head=='coverage_curves_ParametricHighlightSplit':raw[1]=1e308
        hook=model.register_forward_hook(corrupt)
        try:
            with self.assertRaises(SplitNumericalHold):self.run_curve(model,renderer,self.bank(),generator=generator)
        finally:hook.remove()
        self.assertEqual(len(states),1);self.assertTrue(torch.equal(states[0],generator.get_state()));self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_exact_curve_class_phase_receivers_and_old_config_guard_hold(self):
        renderer,meter,_=self.factory();model=self.model();bank=self.bank();g=torch.Generator().manual_seed(4605);before=g.get_state().clone();seen=[]
        options=dict(numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),**resource_bounds(self.schema),max_fingerprint_bytes=2**26,generator=g)
        with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,**options)
        with self.assertRaises(ValueError):self.run_curve(model,renderer,bank,generator=g,_numeric_profile=CurveJointProfile(self.schema))
        class Subclass(CurveJointProfile):pass
        rebound=CurveJointProfile(self.schema);other=CurveJointProfile(self.schema);rebound.phase_G_plan=other.phase_G_plan
        hook=model.register_forward_hook(lambda *args:seen.append(1))
        try:
            for profile in (object(),Subclass(self.schema),rebound):
                with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,**options,_numeric_profile=profile)
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(before,g.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)
        profile=CurveJointProfile(self.schema)
        hook=model.register_forward_hook(lambda *args:setattr(profile,'phase_V_law',other.phase_V_law))
        try:
            with self.assertRaises(ValueError):joint.run_joint_editor(model,bank,renderer,self.source,self.schema,**options,_numeric_profile=profile)
        finally:hook.remove()
        self.assertTrue(torch.equal(before,g.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_invalid_structural_prefix_keeps_curve_G_probability_without_V_or_raster(self):
        renderer,meter,_=self.factory();model=self.model();a=self.bank();b=self.bank('reference');self.assert_own(a,b)
        with patch.object(joint,'definitions',side_effect=ValueError('explicit mechanical fixture rejection')):
            result=self.run_curve(model,renderer,a,teacher_calls=self.calls());reference=self.run_curve(frozen_reference(model),renderer,b,replay=result)
        self.assertEqual(result['terminal'],'invalid');self.assertEqual(result['trace'],reference['trace']);self.assertEqual(len(result['curve_G']),2)
        self.assertEqual(result['V_queries'],0);self.assertIsNone(result['program']);self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_durable_actual_curve_initial_and_replace_execute_from_original(self):
        renderer,meter,directory=self.factory(cap=5);model=self.model();bank=self.bank();policy=digest({'curve23':model.fingerprint(max_tensor_bytes=2**26),'meter':renderer.qualification_identity});assessor=digest('curve23 mechanical empty-control diagnostic')
        episode=DurableReplacementEpisode.create(directory/'episode.sqlite',ToolsSession.diagnostic(renderer,self.source),policy_identity_sha256=policy,request_sha256=digest({'empty':digest([])}),requirement_ids=['mechanical'],assessor_identity_sha256=assessor,comparison_identity_sha256=digest('unused comparison'));self.addCleanup(episode.close)
        first=episode.generate_and_execute(lambda ticket:payload(self.run_curve(model,renderer,bank,teacher_calls=self.calls())['program']),policy_identity_sha256=policy);self.assertEqual(first['status'],'valid')
        evidence={'actual':digest(first['calls']),'expected':digest([]),'mechanical_only':True};self.assertNotEqual(evidence['actual'],evidence['expected'])
        trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':first['attempt_id'],'output_sha256':first['output_sha256'],'assessor_identity_sha256':assessor,'flags':['partial'],'evidence_sha256':digest(evidence)}
        repair=episode.generate_and_execute(lambda ticket:payload(self.run_curve(model,renderer,bank,teacher_calls=[])['program']),policy_identity_sha256=policy,repair_trigger=trigger)
        expected,_=renderer.prepare(self.source).render([]);self.assertEqual(repair['status'],'valid');np.testing.assert_array_equal(episode.image('current'),expected);self.assertEqual(meter.snapshot()['used_calls'],4)
        (directory/'ONE_PLUS_ONE.json').write_text(json.dumps({'initial':first,'repair':repair,'meter':meter.snapshot(),'evidence':evidence,'snapshot':episode.snapshot(),'training_updates':0},indent=2)+'\n')


if __name__=='__main__':unittest.main()
