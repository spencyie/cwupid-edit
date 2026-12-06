"""Genuine four-root math collection; no SFT rows, pretrained model or update.

The inherited tiny decoder's unit distribution is fixed before independent
reference freezing: seeds21/23 select stopped/valid branches. Every actual draw
is retained. Random mathematical own-role banks replace a pretrained backbone
only in this explicitly declared transport fixture, never as provenance proof.
"""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import sys
import time
import unittest

import torch
from action_units_v2 import digest
from policy_decoder_v1 import MemoryBank,frozen_reference
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_decoder_batch_identity_v1 import DecoderBatchIdentity,BatchIdentityHeld
from policy_joint_batch_prepare_v1 import load_generated_physical_batch
from policy_joint_batch_prepare_v1.prepare import BatchPrepareHeld
from policy_joint_collection_v1 import run_collection,CollectionLimits,CollectionHeld
from policy_joint_continuation_v1 import continuation as core
from policy_joint_continuation_v1.test_support import engine
from policy_native_render_budget_v1.test_scored_failure import ScoredFailureTests
from policy_native_render_budget_v1 import budget as native
from policy_replace_v1 import DurableReplacementEpisode
from policy_tools_v4 import ToolsSession
from . import transport as g
from .estimator import root_loss


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GeneratedTransportTests(ScoredFailureTests):
    @classmethod
    def setUpClass(cls):
        from policy_original_batch_plan_v1 import planner
        from policy_original_row_cache_v1 import cache
        from policy_joint_batch_prepare_v1 import prepare
        cls.sft_bodies={f.__code__:f.__qualname__ for f in (planner.index_manifest,planner.plan_first_pass,
            cache.build_row_cache,cache.open_row_cache,prepare.load_physical_batch,prepare.load_cached_physical_batch)}
        cls.sft_counts={name:0 for name in cls.sft_bodies.values()}
        cls.sft_tool=next(i for i in range(6) if sys.monitoring.get_tool(i) is None)
        sys.monitoring.use_tool_id(cls.sft_tool,'generated transport forbids SFT loader bodies')
        def refuse(code,offset):
            cls.sft_counts[cls.sft_bodies[code]]+=1
            raise AssertionError('generated fixture attempted original-action SFT source transport')
        sys.monitoring.register_callback(cls.sft_tool,sys.monitoring.events.PY_START,refuse)
        for code in cls.sft_bodies:sys.monitoring.set_local_events(cls.sft_tool,code,sys.monitoring.events.PY_START)
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
            (cls.evidence/'SFT_LOADER_BODY_FENCE.json').write_text(json.dumps(cls.sft_counts,indent=2)+'\n')
            assert not any(cls.sft_counts.values()),cls.sft_counts
        finally:
            for code in cls.sft_bodies:sys.monitoring.set_local_events(cls.sft_tool,code,sys.monitoring.events.NO_EVENTS)
            sys.monitoring.register_callback(cls.sft_tool,sys.monitoring.events.PY_START,None);sys.monitoring.free_tool_id(cls.sft_tool)

    def setUp(self):
        super().setUp()
        # Reuse only the declared source/decoder/renderer unit fixture; discard
        # its unused one-episode authority. No inherited SFT batch helper runs.
        self.budget.close();self.episode.close()
        self.collections=[];self.groups=[];self.episodes=[];self.tickets={};self.banks={};self.origins={}
        self.native_limits=replace(self.native_limits,max_episodes=4,max_owned_attempts=16,max_collection_rows=4)
        deadline=int(time.time())+900
        self.pending=replace(self.pending,deadline_unix=deadline)
        self.limits=replace(self.limits,max_batch_records=4,max_total_queries=400000,max_prefix_events=400000,
            max_input_tensor_bytes=2**26,max_output_tensor_bytes=2**28,deadline_unix=deadline)
        self.rasters=replace(self.rasters,max_observations_per_collection=4,max_total_source_pixels=1024,
            max_collection_payload_bytes=2**27,deadline_unix=deadline)
        self.component={role:digest(['math component',role]) for role in ('editor','reference')}
        self.request='Mechanical mathematical source editing; transport qualification only.'
        self.binding.update(policy_identity_sha256=self.component['editor'],request_sha256=digest(self.request))
        body={'schema':'native-budget-registration/1','meter_identity_sha256':self.meter.identity_sha256,
            'renderer_sha256':self.meter.identity['renderer_sha256'],'max_calls':64,'deadline_unix':self.deadline,
            'max_episodes':4,'reference_component_sha256':self.component['reference'],
            'editor_component_sha256':self.component['editor'],'policy_identity_sha256':self.component['editor']}
        path=self.directory/'G4_NATIVE_REGISTRATION.json';path.write_text(json.dumps(body,sort_keys=True,separators=(',',':')))
        self.budget=native.NativeBudget.open_registered(self.meter,native.read_registration(path,sha(path),limits=self.native_limits),limits=self.native_limits)
        for index in range(4):
            episode=DurableReplacementEpisode.create(self.directory/f'CANDIDATE_{index}.sqlite',
                ToolsSession.diagnostic(self.renderer,self.source,source_id='g4-actual-mathematical-source'),**self.binding)
            self.episodes.append(episode);self.tickets[(index,0)]=episode.reserve_attempt(export=True)
        qualification={'schema':'mathematical-source-qualification-fixture/1','source_sha256':self.source_sha,
            'human_original_actions':False,'training_admitted':False}
        path=self.directory/'MATH_SOURCE_QUALIFICATION.json';path.write_text(json.dumps(qualification,sort_keys=True))
        self.request_body={'schema':'generated-group-source-request/1','group_id':'actual-unit-group-'+self._testMethodName,
            'source_id':'g4-actual-mathematical-source','pair_id':'preserved-real-pair-id-unit',
            'family_id':'preserved-real-family-id-unit','source_record_sha256':digest(qualification),
            'source_qualification_receipt_sha256':sha(path),'source_sha256':self.source_sha,
            'request':self.request,'request_sha256':digest(self.request),
            'candidate_ids':['actual-root-slot-'+str(i) for i in range(4)],'source_kind':'mathematical_transport_only'}
        self.manifest=self.directory/'GROUP_REQUEST.json';self.manifest.write_text(json.dumps(self.request_body,sort_keys=True))
        self.transport_limits=g.GeneratedTransportLimits(2**20,2**16,2**24,1000000,128,4,16,16,256,deadline)
        self.group=g.read_generated_group(self.manifest,sha(self.manifest),component_sha256_by_role=self.component,limits=self.transport_limits)
        self.groups.append(self.group);self.used_before=self.meter.snapshot()['used_calls']

    def dispose(self):
        # Also runs safely if parent setUp failed before generated fields exist.
        if not hasattr(self,'groups'):return super().dispose()
        errors=[]
        for collection in self.collections:
            try:collection.close()
            except BaseException as error:errors.append({'collection':repr(error)})
        for owner in self.owners:
            try:owner.close()
            except BaseException as error:errors.append({'owner':repr(error)})
        for group in self.groups:
            try:group.close()
            except BaseException as error:errors.append({'group':repr(error)})
        try:self.budget.close()
        except BaseException as error:errors.append({'budget':repr(error)})
        for episode in self.episodes:
            try:episode.close()
            except BaseException as error:errors.append({'episode':repr(error)})
        self.__class__.expected_calls+=self.meter.snapshot()['used_calls']-self.used_before
        self.cleanup.append({'test':self._testMethodName,'errors':errors});self.assertFalse(errors,errors)

    def observe(self,index,role,ordinal=0):
        episode=self.episodes[index];packet=episode.observation_packet()
        context=digest({'mathematical_actual_context':True,'request_sha256':digest(self.request),
            'source_sha256':self.source_sha,'native_ordinal':ordinal,'actual_output_sha256':packet['output_sha256']})
        with torch.random.fork_rng():
            torch.manual_seed(901+ordinal)
            states=tuple(torch.randn((1,3,12),dtype=torch.float64,requires_grad=role=='editor') for _ in range(3))
        bank=MemoryBank(states,torch.ones((1,3),dtype=torch.bool),role=role,component_sha256=self.component[role],
            context_sha256=context,source_sha256=self.source_sha)
        origin=self.group.observe(index,episode,self.tickets[(index,ordinal)],bank,
            upstream_receipt_sha256=digest({'declared_math_observation':context,'role':role}))
        self.banks[(index,role,ordinal)]=bank;self.origins[(index,role,ordinal)]=origin
        return origin

    def construct(self,role,indices=(0,1,2,3),ordinal=0,seeds=(21,23,21,23)):
        origins=tuple(self.observe(i,role,ordinal) for i in indices)
        batch=load_generated_physical_batch(origins,limits=self.limits);owners=[];authorities=[]
        for i,origin in zip(indices,origins):
            owner=core.JointAttempt.from_generated(origin,self.actor if role=='editor' else self.reference,
                self.banks[(i,role,ordinal)],self.renderer,self.source.copy(),copy.deepcopy(self.schema),
                generator=torch.Generator().manual_seed(seeds[i]) if role=='editor' else None,
                limits=self.pending,raster_limits=self.rasters,
                numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                **engine.resource_bounds(self.schema),max_fingerprint_bytes=2**24)
            self.assertIsNone(owner.original_program_sha256);self.owners.append(owner)
            authority=self.budget.bind_attempt(owner,self.episodes[i],ordinal);owner.bind_native_attempt(authority)
            owners.append(owner);authorities.append(authority)
        return batch,tuple(owners),tuple(authorities)

    def collect(self,batch,owners):
        limits=CollectionLimits(max_records=len(owners),max_live_owners=16,max_rounds=8,
            max_total_memory_tensor_bytes=2**27,max_total_result_tensor_bytes=2**28,
            max_total_result_storage_bytes=2**29,max_total_result_payload_bytes=2**28,
            max_total_result_nodes=4000001,max_result_depth=129,max_round_receipt_bytes=2**20,
            deadline_unix=self.pending.deadline_unix)
        collection=run_collection(batch,owners,preparation_limits=self.limits,raster_limits=self.rasters,limits=limits)
        self.collections.append(collection);return collection.readback()

    def genuine_roots(self):
        batch,actors,authorities=self.construct('editor');actual,actor_receipt=self.collect(batch,actors)
        with torch.no_grad():
            ref_batch,references,ref_authorities=self.construct('reference');replayed,ref_receipt=self.collect(ref_batch,references)
        outcomes=[]
        for i,(actor,reference,authority,result,scored) in enumerate(zip(actors,references,authorities,actual,replayed)):
            self.assertEqual(result['trace'],scored['trace']);self.assertEqual(result['program'],scored['program'])
            self.assertIsNone(result['restored_original_calls']);self.assertIsNone(scored['restored_original_calls'])
            torch.testing.assert_close(result['scores']['whole_log_prob'],scored['scores']['whole_log_prob'],atol=0,rtol=0)
            delivered=authority.execute_output() if result['executable'] else authority.commit_scored_failure()
            origin=delivered['generated_origin'] if result['executable'] else delivered['scored_failure']['generated_origin']['actor']
            self.assertEqual(origin['candidate_index'],i);self.assertEqual(origin['candidate_id'],self.request_body['candidate_ids'][i])
            self.assertEqual(origin['reservation_id'],self.tickets[(i,0)]['reservation_id'])
            self.assertEqual(self.episodes[i].snapshot()['attempts_used'],1)
            outcomes.append({'index':i,'terminal':result['terminal'],'executable':result['executable'],'origin':origin})
        self.assertEqual([r['terminal'] for r in actual],['stopped','complete','stopped','complete'])
        self.assertEqual(len({id(a.memory) for a in (*actors,*references)}),8)
        self.assertEqual(len({a.memory.context_sha256 for a in (*actors,*references)}),1)
        return actors,references,outcomes,actor_receipt,ref_receipt

    def test_real_four_root_collection_own_replay_failure_delivery_and_raw_loo_backward(self):
        before=self.actor.fingerprint(max_tensor_bytes=2**24)
        actors,references,outcomes,a_receipt,r_receipt=self.genuine_roots()
        packet=self.group.root_scores();self.assertEqual(packet['candidate_ids'],self.request_body['candidate_ids'])
        utility=torch.tensor([[0.,1.4,0.,1.4]],dtype=torch.float64)
        loss,credit=root_loss(packet['actor_whole_log_prob'][None],packet['reference_whole_log_prob'][None],utility,
            statuses=[['stopped','valid_lower_band','stopped','valid_lower_band']],beta=.3)
        loss.backward()
        gradients=[p.grad for p in self.actor.parameters() if p.grad is not None]
        self.assertTrue(gradients);self.assertTrue(all(bool(torch.isfinite(x).all()) for x in gradients))
        self.assertGreater(sum(float(x.abs().sum()) for x in gradients),0.)
        self.assertTrue(all(p.grad is None for p in self.reference.parameters()))
        self.assertEqual(self.actor.fingerprint(max_tensor_bytes=2**24),before)
        (self.directory/'ACTUAL_GENERATED_G4.json').write_text(json.dumps({'group':self.group.receipt(),
            'outcomes':outcomes,'actor_collection':a_receipt,'reference_collection':r_receipt,
            'actor_whole_logp':packet['actor_whole_log_prob'].detach().tolist(),
            'reference_whole_logp':packet['reference_whole_log_prob'].detach().tolist(),
            'q':credit['q'].tolist(),'baseline':credit['sibling_baseline'].tolist(),'advantage':credit['advantage'].tolist(),
            'loss':float(loss.detach()),'gradient_abs_sum':sum(float(x.abs().sum()) for x in gradients),
            'weights_unchanged':True,'optimizer_steps':0,'original_human_programs':0},indent=2)+'\n')
        self.actor.zero_grad(set_to_none=True)

    def test_private_registry_constructors_limits_and_manifest_hash_cannot_self_certify(self):
        fake=object.__new__(g.GeneratedGroup)
        for call in (lambda:g._READ(self.group,'group'),lambda:g._ENROLL(fake,'group',{}),lambda:g._RELEASE(self.group),
                lambda:g.GeneratedGroup(self.manifest,sha(self.manifest),self.request_body,self.component,self.transport_limits,_construct=g._TOKEN)):
            with self.assertRaises(g.GeneratedTransportHeld):call()
        original=self.transport_limits.max_live_origins
        try:
            object.__setattr__(self.transport_limits,'max_live_origins',10000)
            with self.assertRaises(g.GeneratedTransportHeld):self.group.verify()
        finally:object.__setattr__(self.transport_limits,'max_live_origins',original)
        raw=self.manifest.read_bytes();old=self.group._manifest_sha
        try:
            changed=copy.deepcopy(self.request_body);changed['candidate_ids'][0]='foreign-slot'
            self.manifest.write_text(json.dumps(changed));self.group._manifest_sha=sha(self.manifest)
            with self.assertRaises(g.GeneratedTransportHeld):self.group.verify()
        finally:self.manifest.write_bytes(raw);self.group._manifest_sha=old

    def test_healthy_generated_per_role_cached_collections_keep_own_reference_and_full_publication(self):
        ordinary=self.collect;scopes=[]
        def scoped(batch,owners):
            decoder=owners[0].decoder
            with DecoderBatchIdentity(decoder,max_tensor_bytes=2**24) as scope:
                result=ordinary(batch,owners)
            receipt=scope.receipt();self.assertTrue(receipt['closed']);self.assertFalse(receipt['held'])
            scopes.append({'role':owners[0].memory.role,'receipt':receipt})
            return result
        self.collect=scoped
        before=self.actor.fingerprint(max_tensor_bytes=2**24)
        actors,references,outcomes,actor_receipt,ref_receipt=self.genuine_roots()
        packet=self.group.root_scores()
        loss,credit=root_loss(packet['actor_whole_log_prob'][None],packet['reference_whole_log_prob'][None],
            torch.tensor([[0.,1.4,0.,1.4]],dtype=torch.float64),
            statuses=[['stopped','valid_lower_band','stopped','valid_lower_band']],beta=.3)
        loss.backward()
        gradients=[p.grad for p in self.actor.parameters() if p.grad is not None]
        self.assertTrue(gradients);self.assertTrue(all(bool(torch.isfinite(v).all()) for v in gradients))
        self.assertGreater(sum(float(v.abs().sum()) for v in gradients),0.)
        self.assertTrue(all(p.grad is None for p in self.reference.parameters()))
        self.assertEqual(self.actor.fingerprint(max_tensor_bytes=2**24),before)
        self.assertEqual([entry['role'] for entry in scopes],['editor','reference'])
        (self.directory/'ACTUAL_PER_ROLE_SCOPED_G4.json').write_text(json.dumps({'scopes':scopes,
            'outcomes':outcomes,'actor_collection':actor_receipt,'reference_collection':ref_receipt,
            'actor_whole_logp':packet['actor_whole_log_prob'].detach().tolist(),
            'reference_whole_logp':packet['reference_whole_log_prob'].detach().tolist(),
            'loss':float(loss.detach()),'q':credit['q'].tolist(),'baseline':credit['sibling_baseline'].tolist(),
            'advantage':credit['advantage'].tolist(),'gradient_abs_sum':sum(float(v.abs().sum()) for v in gradients),
            'actor_fingerprint':before,'weights_unchanged':True,'optimizer_steps':0,
            'scope':'collection only per-role caches; native/failure publication after both scopes exits retains full checkpoints'},indent=2)+'\n')
        self.actor.zero_grad(set_to_none=True)

    def test_missing_duplicate_reordered_and_equal_looking_foreign_owners_refuse_before_rng(self):
        origins=tuple(self.observe(i,'editor') for i in range(4))
        with self.assertRaises(g.GeneratedTransportHeld):self.observe(0,'editor')
        for bad in (origins[:3],(origins[1],origins[0],*origins[2:]),(origins[0],)*4):
            with self.assertRaises(BatchPrepareHeld):load_generated_physical_batch(bad,limits=self.limits)
        # Same real source/pair/request/context and equal tensor bytes cannot
        # turn one root into its sibling at an exact owning collection join.
        owners=[]
        for i,origin in enumerate(origins):
            bank=self.banks[(i,'editor',0)]
            owner=core.JointAttempt.from_generated(origin,self.actor,bank,self.renderer,self.source.copy(),copy.deepcopy(self.schema),
                generator=torch.Generator().manual_seed((21,23,21,23)[i]),limits=self.pending,raster_limits=self.rasters,
                numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
                **engine.resource_bounds(self.schema),max_fingerprint_bytes=2**24)
            self.owners.append(owner);authority=self.budget.bind_attempt(owner,self.episodes[i],0);owner.bind_native_attempt(authority);owners.append(owner)
        batch=load_generated_physical_batch(origins,limits=self.limits)
        from policy_joint_batch_prepare_v1 import prepare
        fake=tuple(prepare.StageWork(o._body['pair_id'],None,'S',(),(),o._memory,
            o._body['source_sha256'],o._body['context_sha256'],generated_origin=o.receipt()) for o in origins)
        with self.assertRaises(BatchPrepareHeld):prepare.prepare_stage_batch(batch,fake,self.actor.config,limits=self.limits)
        with self.assertRaises(BatchPrepareHeld):prepare._prepare_closed_generated_batch(batch,fake,(),self.actor.config,limits=self.limits)
        with self.assertRaises(BatchPrepareHeld):prepare.PreparedStageBatch(batch,fake,self.actor.config,self.limits,
            _construct=prepare._CONSTRUCT,_generated_closed=True)
        before=self.meter.snapshot();states=[o._generator.get_state().clone() for o in owners]
        with self.assertRaises(BatchPrepareHeld):self.collect(batch,(owners[1],owners[0],*owners[2:]))
        self.assertEqual(self.meter.snapshot(),before)
        for owner,state in zip(owners,states):torch.testing.assert_close(owner._generator.get_state(),state,atol=0,rtol=0)
        self.assertTrue(all(o._status=='new' for o in owners))

    def test_declared_proper_repair_subset_retains_same_four_roots(self):
        self.genuine_roots()
        selection=self.group.declare_repairs((0,3),digest('unit explicit two-of-four mechanical repair selection'))
        with self.assertRaises(g.GeneratedTransportHeld):self.group.declare_repairs((1,),digest('foreign redeclaration'))
        for index in (0,3):
            first=self.episodes[index].snapshot()['attempts'][0];trigger=None
            if first['status']=='valid':
                assessment={'episode_id':self.episodes[index].snapshot()['episode_id'],'attempt_id':first['attempt_id'],
                    'output_sha256':first['output_sha256'],'assessor_identity_sha256':self.binding['assessor_identity_sha256'],
                    'flags':['partial'],'text':'Mechanical unit transport repair, no semantic judgment.'}
                trigger={**assessment,'evidence_sha256':digest(assessment)}
            self.tickets[(index,1)]=self.episodes[index].reserve_attempt(export=True,repair_trigger=trigger)
        batch,actors,authorities=self.construct('editor',(0,3),1,seeds=(23,23,21,21))
        actual,receipt=self.collect(batch,actors)
        with torch.no_grad():
            ref_batch,references,_=self.construct('reference',(0,3),1);replayed,ref_receipt=self.collect(ref_batch,references)
        self.assertEqual([x['terminal'] for x in actual],['complete','stopped'])
        for index,authority,result,scored in zip((0,3),authorities,actual,replayed):
            self.assertEqual(result['trace'],scored['trace'])
            delivered=authority.execute_output() if result['executable'] else authority.commit_scored_failure()
            origin=delivered['generated_origin'] if result['executable'] else delivered['scored_failure']['generated_origin']['actor']
            self.assertEqual(origin['candidate_index'],index);self.assertEqual(origin['native_ordinal'],1)
        self.assertEqual([e.snapshot()['attempts_used'] for e in self.episodes],[2,1,1,2])
        root=self.group.root_scores();self.assertEqual(root['root_population'],4)
        self.assertEqual(root['candidate_ids'],self.request_body['candidate_ids'])
        self.assertEqual([o._body['candidate_index'] for o in batch._generated_source],[0,3])
        with self.assertRaises(BatchPrepareHeld):load_generated_physical_batch(batch._generated_source[:1],limits=self.limits)
        (self.directory/'ACTUAL_PROPER_REPAIR_SUBSET.json').write_text(json.dumps({'selection':selection,
            'root_candidate_ids':root['candidate_ids'],'policy_attempts':[e.snapshot()['attempts_used'] for e in self.episodes],
            'repair_collection':receipt,'reference_collection':ref_receipt},indent=2)+'\n')

    def test_strict_origin_removal_refuses_both_failure_and_native_output_before_side_effect(self):
        batch,actors,authorities=self.construct('editor');actual,_=self.collect(batch,actors)
        with torch.no_grad():
            ref_batch,references,_=self.construct('reference');self.collect(ref_batch,references)
        before=self.meter.snapshot();states=[e.snapshot() for e in self.episodes]
        for index in (0,1):
            owner=actors[index];saved=owner._generated_origin
            try:
                owner._generated_origin=None
                with self.assertRaises(g.GeneratedTransportHeld):
                    (authorities[index].execute_output if actual[index]['executable'] else authorities[index].commit_scored_failure)()
            finally:owner._generated_origin=saved
        self.assertEqual(self.meter.snapshot(),before)
        self.assertEqual([e.snapshot() for e in self.episodes],states)
        for index in (0,1):
            with self.assertRaises(g.GeneratedTransportHeld):core.JointAttempt._verify(actors[index])
        (self.directory/'STRICT_ORIGIN_REMOVAL_REFUSALS.json').write_text(json.dumps({'meter_before':before,
            'meter_after':self.meter.snapshot(),'policy_states_unchanged':True,'output_delivery_bodies':0,
            'restored_for_disposal_only':True},indent=2)+'\n')

    def test_cached_origin_mutation_at_failure_publication_holds_before_journal_or_charge(self):
        with self.assertRaises(g.GeneratedTransportHeld):
            with DecoderBatchIdentity(self.actor,max_tensor_bytes=2**24) as scope:
                batch,actors,authorities=self.construct('editor');self.collect(batch,actors)
                with torch.no_grad():
                    ref_batch,references,_=self.construct('reference');self.collect(ref_batch,references)
                before=self.meter.snapshot();saved=actors[0]._generated_origin;observed=[]
                code=native.NativeAttemptBudget._failure_publication_checkpoint.__code__
                tool=next(i for i in range(6) if sys.monitoring.get_tool(i) is None)
                sys.monitoring.use_tool_id(tool,'generated-origin publication fault')
                def inject(code,offset):observed.append(True);actors[0]._generated_origin=None
                sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,inject)
                sys.monitoring.set_local_events(tool,code,sys.monitoring.events.PY_START)
                try:
                    with self.assertRaises(g.GeneratedTransportHeld):authorities[0].commit_scored_failure()
                finally:
                    sys.monitoring.set_local_events(tool,code,sys.monitoring.events.NO_EVENTS)
                    sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,None);sys.monitoring.free_tool_id(tool)
                    actors[0]._generated_origin=saved
                self.assertEqual(observed,[True]);self.assertEqual(self.meter.snapshot(),before)
                self.assertEqual(authorities[0]._state,'held')
                with closing(sqlite3.connect(self.directory/'CANDIDATE_0.sqlite')) as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE kind='attempt_completed'").fetchone()[0],0)
                (self.directory/'CACHED_ORIGIN_PUBLICATION_REFUSAL.json').write_text(json.dumps({'meter_before':before,
                    'meter_after':self.meter.snapshot(),'journal_completions':0,'observed_injections':len(observed),
                    'scope':scope.receipt()},indent=2)+'\n')
        self.assertTrue(scope.receipt()['closed']);self.assertTrue(scope.receipt()['held'])

    def test_genuine_all_invalid_group_retains_four_whole_traces_and_zero_utility(self):
        self.actor=copy.deepcopy(self.actor)
        with torch.no_grad():
            for name,value in (('mask_count',1),('count_brush',512)):
                index=self.actor._heads[name];head=self.actor.config.heads[index];layer=self.actor.output_heads[index]
                layer.weight.zero_();layer.bias.fill_(-80.);layer.bias[head.values.index(value)]=80.
            for index,head in enumerate(self.actor.config.heads):
                if head.kind=='normal' and 'G' in head.stages:
                    layer=self.actor.output_heads[index];layer.weight.zero_();layer.bias.fill_(-80.)
                    layer.bias[0]=.234567891234567;layer.bias[1]=-10.
                    if len(layer.bias)>2:layer.bias[2]=80.
        self.reference=frozen_reference(self.actor)
        batch,actors,authorities=self.construct('editor');actual,receipt=self.collect(batch,actors)
        with torch.no_grad():
            ref_batch,references,_=self.construct('reference');replayed,ref_receipt=self.collect(ref_batch,references)
        for index,(authority,result,scored) in enumerate(zip(authorities,actual,replayed)):
            self.assertEqual(result['terminal'],'invalid');self.assertFalse(result['executable'])
            self.assertEqual(result['trace'],scored['trace']);self.assertEqual(result['invalid_reason'],scored['invalid_reason'])
            delivered=authority.commit_scored_failure()
            self.assertEqual(delivered['scored_failure']['generated_origin']['actor']['candidate_index'],index)
        packet=self.group.root_scores();loss,credit=root_loss(packet['actor_whole_log_prob'][None],
            packet['reference_whole_log_prob'][None],torch.zeros((1,4),dtype=torch.float64),
            statuses=[['invalid']*4],beta=.3)
        self.assertTrue(bool(torch.isfinite(loss)));self.assertEqual(packet['root_population'],4)
        (self.directory/'ACTUAL_ALL_INVALID_G4.json').write_text(json.dumps({'group':self.group.receipt(),
            'terminals':[x['terminal'] for x in actual],'reasons':[x['invalid_reason'] for x in actual],
            'actor_collection':receipt,'reference_collection':ref_receipt,'q':credit['q'].tolist(),
            'whole_trace_counts':[x['scores']['scored_events'] for x in actual],
            'dropped_candidates':0,'optimizer_steps':0},indent=2)+'\n')

    def test_expired_corrupted_group_cleanup_releases_only_owned_references(self):
        self.group.close();self.groups.remove(self.group)
        self.transport_limits=replace(self.transport_limits,deadline_unix=int(time.time())+3)
        self.group=g.read_generated_group(self.manifest,sha(self.manifest),component_sha256_by_role=self.component,limits=self.transport_limits)
        self.groups.append(self.group);origin=self.observe(0,'editor');bank=origin._memory
        # Actual clock expiry, with a bounded<=3s unit wait, not a refreshed
        # identity or widened deadline. Cleanup publishes no scientific result.
        time.sleep(max(0,self.transport_limits.deadline_unix-time.time()+.02))
        self.manifest.write_text('{corrupted source input after allocation')
        with self.assertRaises(g.GeneratedTransportHeld):self.group.verify()
        self.group.close();self.groups.remove(self.group)
        self.assertIsNone(origin._memory);self.assertIsNone(origin._episode)
        with self.assertRaises(g.GeneratedTransportHeld):origin.receipt()
        self.assertIsNotNone(bank)  # The caller's own reference is not revoked.

    def test_foreign_ticket_source_component_context_and_caller_replay_refuse(self):
        origin=self.observe(0,'editor');bank=self.banks[(0,'editor',0)];before=self.meter.snapshot()
        bad_ticket=copy.deepcopy(self.tickets[(0,0)]);bad_ticket['reservation_id']=self.tickets[(1,0)]['reservation_id']
        with self.assertRaisesRegex(g.GeneratedTransportHeld,'current pre-generation ticket'):
            self.group.observe(0,self.episodes[0],bad_ticket,bank,upstream_receipt_sha256=digest('unit context'))
        for field in ('source','component','context'):
            role='reference' if field=='context' else 'editor'
            foreign=MemoryBank(tuple(x.detach().clone() for x in bank.hidden_states),bank.attention_mask.clone(),role=role,
                component_sha256=digest('foreign component') if field=='component' else self.component[role],
                source_sha256=digest('foreign source') if field=='source' else self.source_sha,
                context_sha256=digest('foreign context') if field=='context' else bank.context_sha256)
            with self.assertRaises(g.GeneratedTransportHeld):
                self.group.observe(0,self.episodes[0],self.tickets[(0,0)],foreign,upstream_receipt_sha256=digest('unit foreign context'))
        wrong=copy.deepcopy(self.request_body);wrong['request_sha256']='0'*64
        path=self.directory/'BAD_REQUEST.json';path.write_text(json.dumps(wrong))
        with self.assertRaisesRegex(g.GeneratedTransportHeld,'actual request hash'):
            g.read_generated_group(path,sha(path),component_sha256_by_role=self.component,limits=self.transport_limits)
        with self.assertRaises(g.GeneratedTransportHeld):origin.prepare_owner(bank,256,torch.Generator().manual_seed(21))
        with self.assertRaises(g.GeneratedTransportHeld):g.GeneratedObservation(self.group,self.episodes[0],
            self.tickets[(0,0)],bank,origin.receipt(),_construct=g._TOKEN)
        reference=self.observe(0,'reference')
        with self.assertRaises(core.ContinuationHeld):core.JointAttempt.from_generated(reference,self.reference,
            self.banks[(0,'reference',0)],self.renderer,self.source.copy(),self.schema,replay={'foreign':'sample'})
        with self.assertRaises(core.ContinuationHeld):core.JointAttempt.from_generated(origin,self.actor,
            bank,self.renderer,self.source.copy(),self.schema,teacher_calls=[])
        self.assertEqual(self.meter.snapshot(),before)

    def test_foreign_dependency_getters_guardians_and_exports_never_invoke_callbacks(self):
        from policy_joint_continuation_v1 import terminal
        import policy_joint_continuation_v1 as core_public
        import policy_native_render_budget_v1 as native_public
        calls=[]
        def bad(*args,**kwargs):calls.append(True);raise AssertionError('foreign callback invoked')
        cases=((terminal,'_core_binding',g._core),(native,'_module_verify',g._native),
            (native_public,'NativeBudget',g._native),(core_public,'JointAttempt',g._core),
            (g,'GeneratedGroup',g.source_binding),(g.MemoryBank,'verify',g.source_binding),
            (g,'digest',g.source_binding))
        for module,name,entry in cases:
            present=name in module.__dict__;old=module.__dict__.get(name)
            try:
                setattr(module,name,bad)
                with self.assertRaises(g.GeneratedTransportHeld):entry()
            finally:
                if present:setattr(module,name,old)
                else:delattr(module,name)
        self.assertEqual(calls,[])
        class Foreign:
            def __hash__(self):calls.append(True);raise AssertionError('foreign hash callback')
        with self.assertRaises(g.GeneratedTransportHeld):g.GeneratedObservation.verify(Foreign())
        self.assertEqual(calls,[])
        class ForeignEquality:
            def __eq__(self,other):calls.append(True);raise AssertionError('foreign namespace equality callback')
            def __ne__(self,other):calls.append(True);raise AssertionError('foreign namespace inequality callback')
        metadata=((terminal,'__file__',g._core),(native,'__name__',g._native),
            (terminal._module_verify,'__module__',g._core),(core.JointAttempt,'__module__',g._core))
        for receiver,name,entry in metadata:
            old=getattr(receiver,name)
            try:
                setattr(receiver,name,ForeignEquality())
                with self.assertRaises(g.GeneratedTransportHeld):entry()
            finally:setattr(receiver,name,old)
        self.assertEqual(calls,[])


def load_tests(loader,tests,pattern):
    return unittest.TestSuite(GeneratedTransportTests(name) for name in GeneratedTransportTests.__dict__ if name.startswith('test_'))


if __name__=='__main__':unittest.main()
