"""Local exact24-domain tests; authentic cached resource receipts, no pixels."""
import copy,json,os,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from unittest.mock import patch
from action_units_v2 import digest,canonical
from policy_decoder_v1 import SharedDecoder,frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_render_meter_v1 import metered_renderer
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_joint_editor_v1 import controller as joint
from policy_joint_curve_editor_v1 import controller as curve
from policy_curve_program_events_v1 import events as curves
from .controller import ObservedJointProfile,OPERATIONS,NUMERIC_METHODS,PHASE_METHODS,_runtime_equal,metadata_batch,run_joint_observed_editor

E=Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')


class ObservedRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema=json.loads((E/'inputs/v9_tool_contract.json').read_text())['model_tool']['input_schema']
        folder=E/'look_program_events_followup_20261030'
        cls.inventory=json.loads((folder/'RESOURCE_INVENTORY.json').read_text())
        cls.renderer_identity=json.loads((folder/'actual_resource_smoke_v2/ACTUAL_RENDERER_IDENTITY.json').read_text())

    def profile(self):
        return ObservedJointProfile(self.schema,look_inventory=self.inventory,renderer_identity=self.renderer_identity)

    def test_complete24_operations_and25_config_includes_masks(self):
        p=self.profile();cfg=p.config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)
        self.assertEqual(len(OPERATIONS),24);self.assertEqual(set(OPERATIONS)-set(curve.OPERATIONS),{'look'})
        self.assertEqual(len(cfg.operations),25)
        heads={h.name:h for h in cfg.heads}
        self.assertEqual(len(heads['coverage_look_name'].values),59)
        self.assertEqual(len(heads['look_fields'].values),4)
        self.assertEqual(heads['coverage_look_flag'].values,(False,True,'False','True'))
        self.assertEqual((heads['hsl_fields'].size,heads['hsl_fields'].minimum),(24,1))
        self.assertEqual(heads['coverage_curve_x'].size,256)
        self.assertEqual(len(cfg.heads),len({h.name for h in cfg.heads}))

    def test_look_required_name_optional_fields_and_transport(self):
        p=self.profile()
        for fields in (('name',),('amount','name'),('OverrideLookVignette','name'),('OverrideLookVignette','amount','name')):
            self.assertEqual(p.fieldset_observed('look',fields),fields)
            self.assertEqual(p.fieldset_selected('look',list(fields)),fields)
        for fields in ((),('amount',),('name','amount'),('name','name')):
            with self.assertRaises(ValueError):p.fieldset_selected('look',fields)
        self.assertEqual(p.value_field('look',p.value_head('look','name')),'name')
        with self.assertRaises(ValueError):p.value_field('look','other_head')

    def test_typed_look_probabilities_exact_normalization_and_gradient(self):
        p=self.profile();head=p.look.heads['coverage_look_flag'];raw=torch.tensor([-.5,.2,.7,-.1],dtype=torch.float64,requires_grad=True)
        law=head.distribution(raw);prob=torch.stack([law.log_prob(v).exp() for v in head.values])
        self.assertAlmostEqual(float(prob.sum().detach()),1.,places=14)
        gradient=torch.autograd.grad(law.log_prob('True'),raw)[0]
        self.assertTrue(bool(torch.isfinite(gradient).all()));self.assertGreater(float(gradient.abs().sum()),0)
        self.assertNotEqual(float(law.log_prob(False).detach()),float(law.log_prob('False').detach()))

    def test_actual_mask_slots_and_conservative_bounds(self):
        p=self.profile();self.assertEqual([slot for op,slot in p.slots(self.schema,0) if op=='look'],[-1])
        self.assertEqual([slot for op,slot in p.slots(self.schema,2) if op=='look'],[-1,0,1])
        base=p.curve.resource_bounds(self.schema);new=p.resource_bounds(self.schema)
        self.assertEqual(new['max_prefix_events'],base['max_prefix_events']+34)
        self.assertEqual(new['max_stage_queries'],base['max_stage_queries']+51)
        for value in (True,-1,17):
            with self.assertRaises(ValueError):p.slots(self.schema,value)

    def test_real_bound_catalog_identity_and_metadata_only_cannot_swap_runtime(self):
        p=self.profile();actual=SimpleNamespace(identity=self.renderer_identity,look_catalog=self.inventory['catalog'])
        self.assertTrue(_runtime_equal(p,actual))
        wrong=SimpleNamespace(identity=self.renderer_identity,look_catalog={})
        self.assertFalse(_runtime_equal(p,wrong))
        self.assertFalse(_runtime_equal(p,SimpleNamespace()))
        wrong=SimpleNamespace(identity={**self.renderer_identity,'new_runtime':True},look_catalog=self.inventory['catalog'])
        self.assertFalse(_runtime_equal(p,wrong))
        self.assertFalse(p.identity['training_admission'])

    def test_missing_runtime_and_partial_catalog_remain_held(self):
        with self.assertRaises(ValueError):ObservedJointProfile(self.schema,look_inventory=self.inventory,renderer_identity={})
        partial=copy.deepcopy(self.inventory);partial['catalog'].pop(next(iter(partial['catalog'])))
        partial['catalog_sha256']=digest(partial['catalog'])
        partial['inventory_sha256']=digest({k:v for k,v in partial.items() if k!='inventory_sha256'})
        with self.assertRaises(ValueError):ObservedJointProfile(self.schema,look_inventory=partial,renderer_identity={'look_catalog_sha256':partial['catalog_sha256']})

    def test_nested_receiver_source_and_resource_identity_drift_are_held(self):
        p=self.profile();other=self.profile();p.curve.phase_G_plan=other.curve.phase_G_plan
        with self.assertRaises(ValueError):p.verify(self.schema)
        p=self.profile();p.inventory['catalog_sha256']='0'*64
        with self.assertRaises(ValueError):p.verify(self.schema)
        p=self.profile();p._resource_stats={}
        with self.assertRaises(ValueError):p.verify(self.schema)
        p=self.profile();p.look.heads.pop('coverage_look_flag')
        with self.assertRaises(ValueError):p.verify(self.schema)

    def test_reviewed_projection_helper_live_function_swap_is_held(self):
        p=self.profile()
        with patch.object(curve,'project_curve_original',lambda *args,**kwargs: {},create=True):
            with self.assertRaises(ValueError):p.project_teacher([],self.schema)
            if hasattr(curve,'_PROJECT_CURVE_ORIGINAL'):
                with self.assertRaises(ValueError):p.curve.project_teacher([],self.schema)

    def test_all_exact_methods_and_owned_prepared_curve_value_context(self):
        p=self.profile()
        for name in (*NUMERIC_METHODS,*PHASE_METHODS):
            self.assertIs(getattr(p,name).__func__,ObservedJointProfile.__dict__[name])
        selection=[p.curve.curves.selection(('ParametricDarks',),None,target_slot=-1)]
        plan=p.phase_V_plan(selection,{});entry=plan[0];raw=torch.zeros(4,dtype=torch.float64,requires_grad=True)
        context=p.phase_validate_V(plan,{entry['event_path']:raw},selections=selection,g_values={})
        law=p.phase_V_law(entry,raw,selections=selection,g_values={},previous_values={},context=context)
        self.assertTrue(bool(torch.isfinite(law.log_prob(0))))
        self.assertIsInstance(p.phase_finish_V(context,{entry['event_path']:0}),dict)
        with self.assertRaises(ValueError):p.phase_finish_V(context,{entry['event_path']:0})
        other=self.profile();foreign=other.phase_validate_V(plan,{entry['event_path']:raw},selections=selection,g_values={})
        with self.assertRaises(ValueError):p.phase_V_law(entry,raw,selections=selection,g_values={},previous_values={},context=foreign)

    def test_projection_preserves_whole_original_or_explicit_dependency_hold(self):
        p=self.profile();calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[0,0],'full':[1,0]}}},
            {'op':'look','params':{'name':'Modern 01'}},
            {'op':'look','params':{'name':'B&W 01','OverrideLookVignette':'False','amount':0.,'target':'global'}},
            {'op':'curves','params':{'curves':{curves.CHANNELS[0]:[[0,0],[80,100],[255,255]]}}},
            {'op':'bw','params':{'ConvertToGrayscale':False}}, {'op':'grain','params':{'GrainSeed':2147483647.0}}]
        if not hasattr(curve,'project_curve_original'):
            with self.assertRaisesRegex(ValueError,'projection helper not installed'):p.project_teacher(calls,self.schema)
            return
        projected=p.project_teacher(calls,self.schema)
        self.assertEqual(digest(joint._restore_teacher(projected['calls'],projected,self.schema)),digest(calls))
        self.assertEqual(projected['selected'][('look',-1)]['fields'],('name',))
        with self.assertRaises(ValueError):p.project_teacher(calls+[{'op':'future','params':{}}],self.schema)

    def test_exported_shared_projection_helper_rejects_schema_or_domain_swap(self):
        p=self.profile();helper=getattr(curve,'project_curve_original',None)
        if helper is None:
            with self.assertRaisesRegex(ValueError,'projection helper not installed'):p.project_teacher([],self.schema)
            return
        changed=copy.deepcopy(self.schema);changed['description']='synthetic mismatched schema negative fixture'
        with self.assertRaises(ValueError):helper([],changed,p.curve.curves,operations=OPERATIONS)
        with self.assertRaises(ValueError):helper([],self.schema,p.curve.curves,operations=tuple(reversed(OPERATIONS)))
        with self.assertRaises(ValueError):helper([],self.schema,p.curve.curves,operations=(*OPERATIONS,'future'))

    def test_actual_meta_decoder_allocates_no_parameters_or_subset_table(self):
        p=self.profile();cfg=p.config(self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)
        with torch.device('meta'):model=SharedDecoder(cfg)
        self.assertTrue(all(value.is_meta for value in (*model.parameters(),*model.buffers())))
        self.assertGreater(sum(value.numel() for value in model.parameters()),0)

    def test_bounded_metadata_batch_restores_and_matches_public_projection(self):
        p=self.profile();calls=[{'op':'look','params':{'name':'Modern 01'}},
            {'op':'grain','params':{'GrainSeed':2147483647.0}},
            {'op':'curves','params':{'curves':{curves.CHANNELS[0]:[[0,0],[80,90],[255,255]]}}}]
        before=digest(calls)
        batch=metadata_batch(p,[calls,[]],max_records=2,max_input_bytes=2**20,max_total_calls=16,max_total_curve_points=1024)
        self.assertEqual(batch['records_count'],2);self.assertEqual(digest(calls),before)
        projection=batch['records'][0]['projection']
        self.assertEqual(digest(joint._restore_teacher(projection['calls'],projection,self.schema)),before)
        self.assertEqual([row['operation'] for row in batch['records'][0]['ordinary_V_queries']],['grain','look'])
        if hasattr(curve,'project_curve_original'):
            public=p.project_teacher(calls,self.schema)
            for key in projection:
                if key=='selected':self.assertEqual(projection[key],public[key])
                else:self.assertEqual(digest(projection[key]),digest(public[key]))
        self.assertEqual((batch['renderer_calls'],batch['neural_calls'],batch['optimizer_steps']),(0,0,0))

    def test_bounded_metadata_batch_rejects_whole_unsupported_or_cap_overflow(self):
        p=self.profile();limits=dict(max_records=1,max_input_bytes=2**20,max_total_calls=16,max_total_curve_points=1024)
        for calls in ([[],[]],[[{'op':'future','params':{}}]]):
            with self.assertRaises(ValueError):metadata_batch(p,calls,**limits)
        with self.assertRaises(ValueError):metadata_batch(p,[[{'op':'look','params':{'name':'Modern 01'}}]],**{**limits,'max_input_bytes':1})

    def test_metadata_batch_rejects_replaced_exact_class_callbacks_before_use(self):
        limits=dict(max_records=1,max_input_bytes=2**20,max_total_calls=16,max_total_curve_points=1024)
        p=self.profile();invoked=[];p.verify=lambda schema:invoked.append('forged verification')
        with self.assertRaises(ValueError):metadata_batch(p,[[]],**limits)
        self.assertEqual(invoked,[])
        p=self.profile();other=self.profile();p.fieldset_observed=other.fieldset_observed
        with self.assertRaises(ValueError):metadata_batch(p,[[]],**limits)


class ObservedJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ObservedRegistryTests.setUpClass.__func__(cls);torch.set_num_threads(1)
        import cv2,jpath_fast,training_renderer
        cv2.setNumThreads(1);training_renderer._ACTIVE_BUNDLE_SHA=None
        cls.F=jpath_fast.Fast(Path(os.environ['POLICY_TEST_CFG']),Path(os.environ['POLICY_TEST_MODELS']))
        cls.F.models.p['looks']=Path(cls.inventory['directory'])
        with np.load(E/'look_program_events_followup_20261030/actual_resource_smoke_v2/MATH_IMAGES.npz',allow_pickle=False) as packet:
            cls.source=packet['source'].copy()
        cls.source.setflags(write=False);cls.source_sha=pixel_sha256(cls.source)
        cls.evidence=Path(os.environ.get('POLICY_JOINT_OBSERVED_EVIDENCE',tempfile.mkdtemp(prefix='observed24-math-')))
        cls.evidence.mkdir(parents=True,exist_ok=True)

    def factory(self,cap):
        # Native catalog construction reads authentic LUT values. Release only
        # this fixture's prior owned table so two89.25MB arrays cannot overlap.
        self.F.models._cache.pop('looks',None)
        directory=self.evidence/self._testMethodName;index=0
        while (directory/str(index)).exists():index+=1
        directory=directory/str(index);directory.mkdir(parents=True)
        renderer,meter=metered_renderer(directory/'renders.sqlite',self.F,run_id='observed24-'+self._testMethodName+'-'+str(index),max_calls=cap,deadline_unix=int(time.time())+600,create=True)
        self.addCleanup(meter.close);return renderer,meter,directory

    def model(self,identity):
        cfg=ObservedJointProfile(self.schema,look_inventory=self.inventory,renderer_identity=identity).config(
            self.schema,memory_width=12,memory_layers=(0,2),width=16,layers=2,attention_heads=4,feedforward_width=64)
        with torch.random.fork_rng():torch.manual_seed(4801);return SharedDecoder(cfg).double().eval()

    def options(self,identity):
        profile=ObservedJointProfile(self.schema,look_inventory=self.inventory,renderer_identity=identity)
        return dict(numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                    **profile.resource_bounds(self.schema),max_fingerprint_bytes=2**26)

    def test_engine_rejects_metadata_only_catalog_before_forward_RNG_or_render(self):
        renderer,meter,directory=self.factory(1);model=self.model(renderer.identity)
        bank=memory(source=self.source_sha);profile=ObservedJointProfile(self.schema,look_inventory=self.inventory,renderer_identity=renderer.identity)
        generator=torch.Generator().manual_seed(4802);before=generator.get_state().clone();forwards=[]
        hook=model.register_forward_pre_hook(lambda *arguments:forwards.append(True));self.addCleanup(hook.remove)
        catalog=renderer.look_catalog;renderer.look_catalog={}
        try:
            with self.assertRaisesRegex(ValueError,'catalog|look resource'):
                joint.run_joint_editor(model,bank,renderer,self.source,self.schema,_numeric_profile=profile,
                    generator=generator,**self.options(renderer.identity))
        finally:renderer.look_catalog=catalog
        self.assertEqual(forwards,[]);self.assertTrue(torch.equal(before,generator.get_state()))
        self.assertEqual(meter.snapshot()['used_calls'],0)
        (directory/'REPORT.json').write_text(json.dumps({'passed':True,'fixture':'negative actual catalog swap despite individually valid metadata binding',
            'neural_forwards':0,'RNG_unchanged':True,'public_math_render_calls':0,'training_updates':0},indent=2)+'\n')

    def test_actual_catalog_look_curve_own_reference_typed_restoration_and_derivatives(self):
        renderer,meter,directory=self.factory(3);model=self.model(renderer.identity)
        actor_memory=memory(source=self.source_sha,grad=True);reference_memory=memory(role='reference',source=self.source_sha)
        self.assertTrue(set(joint._storage((*actor_memory.hidden_states,actor_memory.attention_mask))).isdisjoint(
            joint._storage((*reference_memory.hidden_states,reference_memory.attention_mask))))
        calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[0,0],'full':[1,1]}}},
            {'op':'look','params':{'name':'Modern 01'}},
            {'op':'look','params':{'name':'B&W 01','amount':0.,'OverrideLookVignette':'True','target':'global'}},
            {'op':'curves','params':{'curves':{curves.CHANNELS[0]:[[0,0],[80,100],[255,255]]},'ParametricDarks':-1}},
            {'op':'bw','params':{'ConvertToGrayscale':False}}, {'op':'grain','params':{'GrainSeed':2147483647.0}}]
        result=run_joint_observed_editor(model,actor_memory,renderer,self.source,self.schema,look_inventory=self.inventory,
            teacher_calls=calls,**self.options(renderer.identity))
        packet=json.loads(json.dumps({key:result[key] for key in ('trace','storage_integrity','backbone_component_sha256')}))
        reference_model=frozen_reference(model)
        reference=run_joint_observed_editor(reference_model,reference_memory,renderer,self.source,self.schema,look_inventory=self.inventory,
            replay=packet,**self.options(renderer.identity))
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['trace'],reference['trace'])
        self.assertEqual(result['program'],reference['program']);self.assertEqual(digest(result['restored_original_calls']),digest(calls))
        torch.testing.assert_close(result['scores']['whole_log_prob'].detach(),reference['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        names=('coverage_look_name','coverage_look_amount','coverage_look_flag')
        variables=tuple(model.output_heads[model._heads[name]].weight for name in names)
        gradients=torch.autograd.grad(result['scores']['sft_loss'],variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in gradients))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        context=renderer.prepare(self.source);image,_=context.render(result['program'])
        self.assertEqual(image.shape,context.frame.canonical_rgb.shape);self.assertTrue(bool(np.isfinite(image).all()))
        self.assertEqual(meter.snapshot()['used_calls'],3);self.assertEqual(pixel_sha256(self.source),self.source_sha)
        self.assertEqual(result['decoder_fingerprint_before'],result['decoder_fingerprint_after'])
        report={'passed':True,'own_actor_reference_memory_retained':True,'whole_logprob_abs_delta':float((result['scores']['whole_log_prob'].detach()-reference['scores']['whole_log_prob']).abs()),
            'exact_original_restoration':True,'actual_catalog_names':len(renderer.look_catalog),'actual_catalog_sha256':digest(renderer.look_catalog),
            'stages':[p['stage'] for p in result['plans']],'typed_look_gradients':{name:float(g.abs().sum()) for name,g in zip(names,gradients)},
            'public_math_render_calls':3,'meter':meter.snapshot(),'training_updates':0,'pretrained_forwards':0,'source_photos':0,'new_paid_spend_usd':0}
        (directory/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n')


class ObservedSidecarTests(unittest.TestCase):

 @classmethod
 def setUpClass(cls):
  ObservedRegistryTests.setUpClass.__func__(cls)
  from . import controller as proposed
  cls.proposed=proposed
  cls.profile=ObservedJointProfile(cls.schema,look_inventory=cls.inventory,renderer_identity=cls.renderer_identity)
  def fixture(name,seed):
   calls=[{'op':'mask','params':{'name':'global','spec':{'kind':'linear','zero':[0,0],'full':[1,1]}}},
    {'op':'look','params':{'name':name,'OverrideLookVignette':'False','target':'global'}},{'op':'grain','params':{'GrainSeed':seed}}]
   p=cls.profile.project_teacher(calls,cls.schema)
   sidecars={'transport':p['transport'],'symbols':p['symbols'],'bound_calls':p['calls']}
   return calls,{'original_sha256':digest(calls),'restored_calls':copy.deepcopy(calls),
    'bound_calls_sha256':digest(p['calls']),'sidecars':sidecars,'sidecars_sha256':digest(sidecars)}
  cls.A,cls.IA=fixture('Modern 01',1.0);cls.B,cls.IB=fixture('Modern 02',2.0)
  cls.ceilings=[2,2**20,256,8192]
  cls.packet=cls.profile.curve.curves.metadata_batch([cls.A,cls.B],max_records=2,max_input_bytes=2**20,max_total_calls=256,max_total_curve_points=8192)

 def check_receipt(self,value):
  return self.proposed._metadata_batch_receipt(value,[self.A,self.B],registry_sha256=self.profile.curve.curves._sha,
   schema_name=self.profile.curve.curves.identity['schema']+'/metadata_batch',ceilings=self.ceilings)


 def test_producer_batch_exact_complete_shape(self):
  self.assertIs(self.check_receipt(self.packet),self.packet['records'])
 def test_short_extra_or_wrong_input_complete_receipt_holds(self):
  for mode in ('short','extra','wrongcount','input','extraschema','tuple','incomplete'):
   forged=copy.deepcopy(self.packet)
   if mode=='short':forged['records'].pop();forged['records_count']=1
   elif mode=='extra':forged['records'].append(copy.deepcopy(forged['records'][0]));forged['records_count']=3
   elif mode=='wrongcount':forged['records_count']=True
   elif mode=='input':forged['input_sha256']='0'*64
   elif mode=='extraschema':forged['extra']=1
   elif mode=='tuple':forged['records']=tuple(forged['records'])
   else:forged['complete']=False
   with self.assertRaises(ValueError):self.check_receipt(forged)

 def check(self,item,original=None,remaining=2**26):return self.proposed._metadata_sidecars(item,self.A if original is None else original,self.schema,remaining_bytes=remaining)
 def test_positive_exact_owned_objects(self):
  t,s,b,n=self.check(self.IA);self.assertIs(t,self.IA['sidecars']['transport']);self.assertIs(s,self.IA['sidecars']['symbols']);self.assertIs(b,self.IA['sidecars']['bound_calls']);self.assertEqual(n,len(canonical(self.IA['sidecars'])))
 def test_byte_caps_literal_and_too_small(self):
  for cap in (-1,True,1):
   with self.assertRaises(ValueError):self.check(self.IA,remaining=cap)
 def test_whole_other_row_valid_receipts(self):
  with self.assertRaises(ValueError):self.check(self.IB)
 def test_each_valid_sidecar_row_swap_is_held(self):
  for field in ('transport','symbols','bound_calls'):
   item=copy.deepcopy(self.IA);item['sidecars'][field]=copy.deepcopy(self.IB['sidecars'][field]);item['sidecars_sha256']=digest(item['sidecars'])
   with self.assertRaises(ValueError):self.check(item)
 def test_sidecar_body_mutation_overall_rehash_is_held(self):
  item=copy.deepcopy(self.IA);item['sidecars']['transport']['integer_float_representations']=[];item['sidecars_sha256']=digest(item['sidecars'])
  with self.assertRaises(ValueError):self.check(item)
 def test_restored_output_swap_is_held(self):
  item=copy.deepcopy(self.IA);item['restored_calls']=copy.deepcopy(self.B)
  with self.assertRaises(ValueError):self.check(item)
 def test_shape_or_hash_mismatch_is_held(self):
  for mutation in ('extra','missing','hash'):
   item=copy.deepcopy(self.IA)
   if mutation=='extra':item['sidecars']['extra']=0
   elif mutation=='missing':item['sidecars'].pop('symbols')
   else:item['sidecars_sha256']='0'*64
   with self.assertRaises(ValueError):self.check(item)
 def test_public_metadata_cap_and_live_helper_swap_cannot_publish(self):
  p=ObservedJointProfile(self.schema,look_inventory=self.inventory,renderer_identity=self.renderer_identity)
  limits=dict(max_records=2,max_input_bytes=2**20,max_total_calls=256,max_total_curve_points=8192)
  before=digest([self.A,self.B])
  with self.assertRaises(ValueError):metadata_batch(p,[self.A,self.B],max_owned_sidecar_bytes=1,**limits)
  self.assertEqual(digest([self.A,self.B]),before)
  for name in ('_metadata_sidecars','_metadata_batch_receipt'):
   invoked=[]
   with patch.object(self.proposed,name,lambda *a,**kw:invoked.append(True)):
    with self.assertRaises(ValueError):metadata_batch(p,[self.A,self.B],**limits)
   self.assertEqual(invoked,[])


if __name__=='__main__':unittest.main()
