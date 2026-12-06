"""Tiny random CPU/mathematical RGB mechanics; no updates or source photos.

Every public native render, including nested structural observations, has a
FULL-synchronous bounded journal before pixels. Preserve journals under the
caller-selected POLICY_JOINT_EVIDENCE directory for independent readback.
"""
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
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_decoder_v1 import MemoryBank, SharedDecoder, frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_global_numeric_profile_v1.controller import OPERATIONS
from policy_mask_geometry_events_v1.geometry import prototypes
from policy_mask_structure_events_v1 import project_structure
from policy_probability_v1 import TraceSession
from policy_render_meter_v1 import metered_renderer
from policy_replace_v1 import DurableReplacementEpisode
from policy_tools_v4 import ToolsSession, payload
from . import (JointEditorHeld, joint_config, project_teacher, resource_bounds,
               run_joint_editor, structure_scaffolds)


class JointEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        fixtures.RasterTests.setUpClass()
        e = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema = json.loads((e/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']
        cls.source = fixtures.RasterTests.source
        cls.evidence = Path(os.environ.get('POLICY_JOINT_EVIDENCE', tempfile.mkdtemp(prefix='joint-native-editor-')))
        cls.evidence.mkdir(parents=True, exist_ok=True)

    def factory(self, cap=8):
        directory = self.evidence/self._testMethodName
        index = 0
        while (directory/str(index)).exists(): index += 1
        directory = directory/str(index); directory.mkdir(parents=True)
        renderer, meter = metered_renderer(directory/'renders.sqlite', fixtures.RasterTests.renderer.F,
            run_id='joint-editor-'+self._testMethodName+'-'+str(index), max_calls=cap,
            deadline_unix=int(time.time())+3600, create=True, look_catalog={})
        self.addCleanup(meter.close)
        return renderer, meter, directory

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(4101)
            return SharedDecoder(joint_config(self.schema, memory_width=12, memory_layers=(0,2),
                width=16, layers=2, attention_heads=4, feedforward_width=64)).double().eval()

    def run_model(self, decoder, renderer, bank=None, **options):
        supplied = dict(numerical_profile=DecoderNumericalProfile(
            mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
            **resource_bounds(self.schema), max_fingerprint_bytes=2**25)
        supplied.update(options)
        return run_joint_editor(decoder, memory(source=fixtures.RasterTests.source_sha) if bank is None else bank,
                                renderer, self.source, self.schema, **supplied)

    def calls(self, specs=None):
        specs = [prototypes()[0]] if specs is None else specs
        calls = [{'op':'mask','params':{'name':'z original '+str(i),'spec':copy.deepcopy(spec)}} for i,spec in enumerate(specs)]
        calls.append({'op':'exposure','params':{'Exposure2012':.25}})
        if specs: calls.append({'op':'contrast','params':{'target':'z original 0','Contrast2012':-7}})
        return calls

    def force(self, model, choices):
        with torch.no_grad():
            for name, value in choices.items():
                index = model._heads[name]; head = model.config.heads[index]
                model.output_heads[index].weight.zero_()
                if head.kind == 'presence': model.output_heads[index].bias.fill_(80. if value else -80.)
                else:
                    model.output_heads[index].bias.fill_(-80.)
                    model.output_heads[index].bias[head.values.index(value)] = 80.

    def absent(self, model):
        self.force(model, {op+'_presence':False for op in OPERATIONS})

    def test_one_coherent_controller_scores_selection_structure_geometry_and_values(self):
        renderer, meter, _ = self.factory()
        calls = self.calls(); before = digest(calls)
        result = self.run_model(self.model(), renderer, teacher_calls=calls)
        self.assertEqual(result['terminal'], 'complete')
        self.assertTrue(result['whole_action_policy_implemented_within_declared_scope'])
        self.assertEqual(result['restored_original_calls'], calls)
        self.assertEqual(digest(calls), before)
        self.assertEqual([p['stage'] for p in result['plans']], ['S','G','V'])
        self.assertEqual(set(result['scores']['stage_nll']), {'S','G','V'})
        self.assertEqual(result['G_queries'], 5)
        self.assertEqual(result['V_queries'], 2)
        self.assertEqual(meter.snapshot()['used_calls'], 1)
        events = [e for e in result['trace']['steps'] if e['kind']=='event']
        self.assertTrue(any(e['path']==p.query.event_path('S') for e in events for p in result['literal_prefix']
                            if p.query.head=='exposure_presence'))

    def test_all_native_kinds_and_exact_numeric_types_names_omissions_restore(self):
        renderer, meter, _ = self.factory()
        calls = self.calls(prototypes())
        # Deliberately unusual original symbol/order and int-vs-float observations.
        calls[-2:] = [calls[-1], calls[-2]]
        calls[0]['params']['spec']['zero'] = [-0.0, 0]
        result = self.run_model(self.model(), renderer, teacher_calls=calls)
        self.assertEqual(result['restored_original_calls'], calls)
        self.assertEqual(digest(result['restored_original_calls']), digest(calls))
        self.assertEqual(result['structure'], project_structure([c['params']['spec'] for c in calls if c['op']=='mask'],self.schema))
        self.assertEqual([p['stage'] for p in result['plans']], ['S','T1','G','V'])
        self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_every_fifteen_operation_and_native_global_local_permission(self):
        from policy_global_numeric_profile_v1.controller import _fields
        renderer,meter,_=self.factory();layout,fields,defaults=_fields(self.schema)
        calls=self.calls()[:1]
        for op in OPERATIONS:
            for target in (*((-1,) if (op,-1) in layout.slots else ()),*((0,) if (op,0) in layout.slots else ())):
                params={f:defaults[op][f] for f in fields[op]}
                if target==0:params['target']='z original 0'
                calls.append({'op':op,'params':params})
        result=self.run_model(self.model(),renderer,teacher_calls=calls)
        self.assertEqual(result['terminal'],'complete');self.assertEqual(result['restored_original_calls'],calls)
        self.assertEqual(set(c['op'] for c in result['program'])-{'mask'},set(OPERATIONS))
        self.assertEqual(result['normalized_execution_program'],renderer.normalize(result['program']))
        self.assertTrue(result['full_program_legality_checked_within_declared_scope'])
        self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_depth_four_and_variable_dab_records_pool_T_and_G_once(self):
        renderer, meter, _ = self.factory()
        leaf = {'kind':'brush','dabs':[{'point':[.1,.2],'radius':.1},
                {'point':[.7,.6],'radius':.05,'opacity':.3,'erase':True}]}
        spec = leaf
        for mode in ('add','subtract','intersect','add'):
            spec = {'kind':'combine','components':[{'mode':mode,'spec':spec}],'opacity':.75}
        result = self.run_model(self.model(),renderer,teacher_calls=self.calls([spec]))
        self.assertEqual([p['stage'] for p in result['plans']], ['S','T1','T2','T3','T4','G','V'])
        self.assertEqual(result['neural_passes'],7)
        self.assertEqual(result['physical_points'],2)
        self.assertEqual(set(result['scores']['stage_nll']),{'S','T','G','V'})
        self.assertEqual(meter.snapshot()['used_calls'],1)

    def test_S_plan_and_outputs_do_not_see_structure_selection_or_values(self):
        renderer, _, _ = self.factory()
        model = self.model(); bank = memory(source=fixtures.RasterTests.source_sha)
        a = self.run_model(model,renderer,bank,teacher_calls=[])
        b = self.run_model(model,renderer,bank,teacher_calls=self.calls(prototypes()[:3]))
        self.assertEqual(a['plans'][0],b['plans'][0])
        self.assertEqual(a['plans'][0]['prior_events'],[])
        for x,y in zip(a['stage_raws']['S'],b['stage_raws']['S']):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        changed = self.calls(prototypes()[:3]); changed[0]['params']['spec']['full']=[.37,.92]
        changed[-2]['params']['Exposure2012']=-.1
        c = self.run_model(model,renderer,bank,teacher_calls=changed)
        self.assertEqual(b['plans'][1],c['plans'][1])
        for x,y in zip(b['stage_raws']['G'],c['stage_raws']['G']):
            torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_actual_geometry_rasters_precede_and_change_V_but_not_G(self):
        renderer, meter, _ = self.factory()
        model = self.model(); calls = self.calls(); other = copy.deepcopy(calls)
        other[0]['params']['spec']['full']=[0,1]
        a = self.run_model(model,renderer,teacher_calls=calls)
        b = self.run_model(model,renderer,teacher_calls=other)
        self.assertNotEqual(a['raster_observation']['masks'][0]['canonical_mask_sha256'],
                            b['raster_observation']['masks'][0]['canonical_mask_sha256'])
        for x,y in zip(a['stage_raws']['G'],b['stage_raws']['G']): torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertGreater(max(float((x-y).detach().abs().max()) for x,y in zip(a['stage_raws']['V'],b['stage_raws']['V'])),1e-8)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_own_reference_replays_every_event_with_live_actor_derivatives(self):
        renderer, meter, _ = self.factory()
        model = self.model(); bank = memory(grad=True,source=fixtures.RasterTests.source_sha)
        actual = self.run_model(model,renderer,bank,teacher_calls=self.calls(prototypes()[:3]))
        reference = frozen_reference(model)
        own = memory(role='reference',states=tuple(t.detach().clone() for t in bank.hidden_states),source=fixtures.RasterTests.source_sha)
        replay = self.run_model(reference,renderer,own,replay=actual)
        self.assertEqual(actual['trace'],replay['trace']); self.assertEqual(actual['program'],replay['program'])
        torch.testing.assert_close(actual['scores']['whole_log_prob'].detach(),replay['scores']['whole_log_prob'],atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(actual['scores']['sft_loss'],sum(actual['scores']['stage_nll'].values()),atol=0,rtol=0)
        variables = (model.blocks[0].cross_attention.in_proj_weight,
                     model.output_heads[model._heads['node_kind']].weight,
                     model.output_heads[model._heads['exposure_presence']].weight,
                     model.output_heads[model._heads['mask_brush_dab_point']].weight,
                     model.output_heads[model._heads['Exposure2012']].weight,
                     model.raster_projection.weight,bank.hidden_states[0],bank.hidden_states[2])
        derivatives = torch.autograd.grad(actual['scores']['sft_loss'],variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum())>0 for g in derivatives))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(model.fingerprint(max_tensor_bytes=2**25),actual['decoder_fingerprint_before'])
        self.assertFalse(replay['scores']['whole_log_prob'].requires_grad)
        self.assertEqual(meter.snapshot()['used_calls'],2)

    def test_nonempty_sample_uses_actual_sampled_G_before_V_and_reference_replay(self):
        renderer,meter,directory=self.factory();model=self.model();self.absent(model)
        self.force(model,{'mask_count':1,'node_kind':'brush','fields_brush':(),
                          'count_brush':2,'dab_fields':(),'exposure_presence':True})
        actor_bank=memory(source=fixtures.RasterTests.source_sha)
        reference_bank=memory(role='reference',source=fixtures.RasterTests.source_sha)
        self.assertIsNot(actor_bank,reference_bank)
        self.assertTrue({t.untyped_storage().data_ptr() for t in (*actor_bank.hidden_states,actor_bank.attention_mask)}.isdisjoint(
            {t.untyped_storage().data_ptr() for t in (*reference_bank.hidden_states,reference_bank.attention_mask)}))
        actual=self.run_model(model,renderer,actor_bank,generator=torch.Generator().manual_seed(4107))
        replay=self.run_model(frozen_reference(model),renderer,reference_bank,replay=actual)
        self.assertEqual(actual['terminal'],'complete');self.assertTrue(actual['executable'])
        self.assertEqual(actual['trace'],replay['trace']);self.assertEqual(actual['program'],replay['program'])
        self.assertEqual(actual['G_queries'],6);self.assertEqual(actual['V_queries'],2)
        self.assertEqual(meter.snapshot()['used_calls'],2)
        summary={'mode':'nonempty generated action, tiny random decoder, synthetic memory, mathematical image',
                 'program':actual['program'],'trace':actual['trace'],'reference_trace':replay['trace'],
                 'whole_log_prob':float(actual['scores']['whole_log_prob'].detach()),
                 'reference_whole_log_prob':float(replay['scores']['whole_log_prob']),
                 'absolute_log_probability_delta':float((actual['scores']['whole_log_prob'].detach()-replay['scores']['whole_log_prob']).abs()),
                 'stage_event_counts':actual['scores']['stage_event_counts'],
                 'stage_nll':{k:float(v.detach()) for k,v in actual['scores']['stage_nll'].items()},
                 'G_queries':actual['G_queries'],'V_queries':actual['V_queries'],
                 'neural_passes':actual['neural_passes'],'condition':actual['condition'],
                 'actual_raster':actual['raster_observation'],'meter':meter.snapshot(),
                 'decoder_before':actual['decoder_fingerprint_before'],'decoder_after':actual['decoder_fingerprint_after'],
                 'training_updates':0,'pretrained_model_qualified':False}
        (directory/'NONEMPTY_SAMPLE.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')

    def test_deterministic_post_G_failure_keeps_scored_prefix_and_never_renders(self):
        renderer,meter,_=self.factory();model=self.model()
        with patch('policy_joint_editor_v1.controller.definitions',side_effect=ValueError('explicit test payload rejection')):
            result=self.run_model(model,renderer,teacher_calls=self.calls())
        self.assertEqual(result['terminal'],'invalid');self.assertFalse(result['executable'])
        self.assertIsNone(result['program']);self.assertEqual(result['V_queries'],0)
        self.assertEqual(result['trace']['status'],'complete')
        self.assertEqual(set(result['scores']['stage_nll']),{'S','G'})
        self.assertGreater(result['scores']['scored_events'],0);self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_mutation_after_forward_holds_before_any_RNG(self):
        renderer,meter,_=self.factory();model=self.model();bank=memory(source=fixtures.RasterTests.source_sha)
        gen=torch.Generator().manual_seed(4108);before=gen.get_state().clone()
        def mutate(m,args,out):
            bank.hidden_states[0].add_(.01)
        hook=model.register_forward_hook(mutate)
        try:
            with self.assertRaises(ValueError):self.run_model(model,renderer,bank,generator=gen)
        finally:hook.remove()
        self.assertTrue(torch.equal(before,gen.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_zero_masks_empty_program_and_empty_fieldsets_reject(self):
        renderer,meter,_=self.factory()
        model=self.model(); self.absent(model); self.force(model,{'mask_count':0})
        empty=self.run_model(model,renderer,generator=torch.Generator().manual_seed(4102))
        self.assertEqual(empty['program'],[]); self.assertEqual(empty['scores']['stage_event_counts'],{'S':16})
        self.assertEqual(meter.snapshot()['used_calls'],0)
        with self.assertRaises(ValueError):
            self.run_model(self.model(),renderer,teacher_calls=[{'op':'exposure','params':{}}])
        self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_sampled_count_stop_before_dab_fields_G_raster_or_V_and_own_replay(self):
        renderer,meter,_=self.factory()
        model=self.model();self.absent(model)
        self.force(model,{'mask_count':16,'node_kind':'brush','fields_brush':(),'count_brush':1024})
        actor_bank=memory(source=fixtures.RasterTests.source_sha)
        reference_bank=memory(role='reference',source=fixtures.RasterTests.source_sha)
        self.assertIsNot(actor_bank,reference_bank)
        self.assertTrue({t.untyped_storage().data_ptr() for t in (*actor_bank.hidden_states,actor_bank.attention_mask)}.isdisjoint(
            {t.untyped_storage().data_ptr() for t in (*reference_bank.hidden_states,reference_bank.attention_mask)}))
        actual=self.run_model(model,renderer,actor_bank,generator=torch.Generator().manual_seed(4103))
        replay=self.run_model(frozen_reference(model),renderer,reference_bank,replay=actual)
        self.assertEqual(actual['terminal'],'stopped');self.assertFalse(actual['executable'])
        self.assertIsNone(actual['program']);self.assertEqual(actual['neural_passes'],1)
        self.assertEqual(actual['trace'],replay['trace']);self.assertEqual(meter.snapshot()['used_calls'],0)
        self.assertTrue(all(r['dab_fields']==[] for r in actual['structure']['nodes']))
        self.assertTrue(actual['scores']['whole_log_prob'].requires_grad)

    def test_sampled_operation_count_stops_without_resampling(self):
        renderer,meter,_=self.factory();model=self.model()
        self.force(model,{'mask_count':16,'node_kind':'linear','fields_linear':()})
        self.force(model,{op+'_presence':True for op in OPERATIONS})
        gen=torch.Generator().manual_seed(4104)
        actual=self.run_model(model,renderer,generator=gen)
        self.assertEqual(actual['terminal'],'stopped')
        self.assertGreater(actual['trace']['steps'][-1]['packet']['minimum_calls'],128)
        self.assertEqual(actual['G_queries'],0);self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_new_scope_does_not_weaken_old_config_guards(self):
        renderer,_,_=self.factory();model=self.model()
        from policy_mask_structure_decoder_v1 import run_structure_decoder,resource_bounds as structural_bounds
        with self.assertRaises(ValueError):
            run_structure_decoder(model,memory(source=fixtures.RasterTests.source_sha),self.schema,
                expected_source_sha256=fixtures.RasterTests.source_sha,**structural_bounds(self.schema),
                max_fingerprint_bytes=2**25,numerical_profile=DecoderNumericalProfile(
                mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),teacher_specs=[])

    def test_bounds_and_unsupported_originals_hold_before_forward_rng_pixels(self):
        renderer,meter,_=self.factory();model=self.model();seen=[]
        hook=model.register_forward_hook(lambda *args:seen.append(1));gen=torch.Generator().manual_seed(4105)
        state=gen.get_state().clone()
        try:
            with self.assertRaises(JointEditorHeld):self.run_model(model,renderer,generator=gen,max_stage_queries=1)
            with self.assertRaises(JointEditorHeld):self.run_model(model,renderer,generator=gen,max_prefix_events=1)
            with self.assertRaises(JointEditorHeld):self.run_model(model,renderer,teacher_calls=[{'op':'look','params':{'name':'x'}}])
        finally:hook.remove()
        self.assertEqual(seen,[]);self.assertTrue(torch.equal(state,gen.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_unselected_nonfinite_potential_head_holds_before_RNG(self):
        renderer,meter,_=self.factory();model=self.model();gen=torch.Generator().manual_seed(4106)
        state=gen.get_state().clone()
        def corrupt(m,args,out):
            rows=list(out[0]);rows[-1]=rows[-1]*float('nan');return(tuple(rows),)
        hook=model.register_forward_hook(corrupt)
        try:
            with self.assertRaises(JointEditorHeld):self.run_model(model,renderer,generator=gen)
        finally:hook.remove()
        self.assertTrue(torch.equal(state,gen.get_state()));self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_reference_borrowing_source_context_and_mode_drift_hold(self):
        renderer,meter,_=self.factory();model=self.model();bank=memory(source=fixtures.RasterTests.source_sha)
        actual=self.run_model(model,renderer,bank,teacher_calls=[]);reference=frozen_reference(model)
        borrowed=memory(role='reference',states=bank.hidden_states,source=fixtures.RasterTests.source_sha)
        with self.assertRaises(JointEditorHeld):self.run_model(reference,renderer,borrowed,replay=actual)
        with self.assertRaises(JointEditorHeld):self.run_model(model,renderer,memory(),teacher_calls=[])
        bad=memory(source=fixtures.RasterTests.source_sha);bad.context_sha256=digest('drift')
        with self.assertRaises(ValueError):self.run_model(model,renderer,bad,teacher_calls=[])
        model.train()
        with self.assertRaises(JointEditorHeld):self.run_model(model,renderer,teacher_calls=[])
        self.assertEqual(meter.snapshot()['used_calls'],0)

    def test_shape_scaffolds_never_use_teacher_numerical_values(self):
        a=project_structure(prototypes(),self.schema);b=copy.deepcopy(prototypes())
        b[0]['zero']=[.19,.81];b[2]['dabs'][0]['radius']=.017
        self.assertEqual(a,project_structure(b,self.schema))
        scaffolds=structure_scaffolds(a,self.schema)
        self.assertEqual(scaffolds,structure_scaffolds(project_structure(b,self.schema),self.schema))
        self.assertNotEqual(scaffolds,prototypes())
        self.assertEqual(project_structure(scaffolds,self.schema),a)

    def test_durable_initial_and_replacement_both_use_immutable_original(self):
        renderer,meter,directory=self.factory(cap=6);model=self.model();calls=self.calls()
        policy=digest({'joint':model.fingerprint(max_tensor_bytes=2**25),'meter':renderer.qualification_identity})
        episode=DurableReplacementEpisode.create(directory/'episode.sqlite',ToolsSession.diagnostic(renderer,self.source),
            policy_identity_sha256=policy,request_sha256=digest('joint mechanical expected empty'),
            requirement_ids=['mechanical'],assessor_identity_sha256=digest('mechanical fixture assessor'),
            comparison_identity_sha256=digest('independent unused comparison'))
        self.addCleanup(episode.close)
        result={}
        def once(ticket):
            result.update(self.run_model(model,renderer,teacher_calls=calls));return payload(result['program'])
        row=episode.generate_and_execute(once,policy_identity_sha256=policy)
        self.assertEqual(row['status'],'valid');self.assertEqual(meter.snapshot()['used_calls'],2)
        self.assertEqual(result['restored_original_calls'],calls)
        self.assertEqual(episode.snapshot()['binding']['source_sha256'],fixtures.RasterTests.source_sha)
        # Mechanical fixture authority: the request explicitly asks for an
        # empty program. This actual nonempty initial program differs, giving a
        # bound diagnostic partial flag; no owner/photographic label is created.
        evidence={'request_expected_program_sha256':digest([]),'initial_program_sha256':digest(row['calls']),
                  'mechanical_match':digest(row['calls'])==digest([]),'diagnostic_only':True}
        self.assertFalse(evidence['mechanical_match'])
        trigger={'episode_id':episode.snapshot()['episode_id'],'attempt_id':row['attempt_id'],
                 'output_sha256':row['output_sha256'],'assessor_identity_sha256':digest('mechanical fixture assessor'),
                 'flags':['partial'],'evidence_sha256':digest(evidence)}
        repaired={}
        def repair_once(ticket):
            repaired.update(self.run_model(model,renderer,teacher_calls=[]));return payload(repaired['program'])
        repair=episode.generate_and_execute(repair_once,policy_identity_sha256=policy,repair_trigger=trigger)
        self.assertEqual(repair['status'],'valid');self.assertEqual(repair['calls'],[])
        expected,_=renderer.prepare(self.source).render([])
        np.testing.assert_array_equal(episode.image('current'),expected)
        self.assertNotEqual(row['output_sha256'],repair['output_sha256'])
        self.assertEqual(meter.snapshot()['used_calls'],4)
        self.assertEqual(episode.snapshot()['attempts_used'],2)
        saved={'initial':row,'repair':repair,'snapshot':episode.snapshot(),'checkpoint':episode.checkpoint(),
               'mechanical_evidence':evidence,'trigger':trigger,'meter':meter.snapshot(),
               'reference_empty_output_sha256':pixel_sha256(expected),'training_updates':0,
               'assessor_neural_generation_qualified':False}
        (directory/'ONE_PLUS_ONE.json').write_text(json.dumps(saved,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':unittest.main()
