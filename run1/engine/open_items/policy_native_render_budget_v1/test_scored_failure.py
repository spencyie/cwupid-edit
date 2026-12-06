"""Genuine tiny sampled stopped owners, independent replay and durable failure.

All pixels/states are mathematical. Head shaping and seeds are declared unit
controls before fingerprint/reference freezing, never a policy retry or target.
No pretrained model, photograph, optimizer or training campaign is used.
"""
import copy
from contextlib import closing
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import torch
import jpath_fast
import training_renderer
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_decoder_v1 import MemoryBank,frozen_reference
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_joint_continuation_v1 import continuation as core
from policy_joint_continuation_v1.test_support import JointFixture,engine
from policy_joint_batch_prepare_v1 import PreparationLimits
from policy_replace_v1 import DurableReplacementEpisode,EpisodePending
from policy_replace_v1.journal import Journal
from policy_tools_v4 import ToolsSession
import policy_render_meter_v2 as capacity
from . import budget as native


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ScoredFailureTests(JointFixture,unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence=Path(os.environ['STOPPED_TRACE_TEST_EVIDENCE']).resolve();cls.evidence.mkdir(parents=True,exist_ok=False)
        torch.set_num_threads(1);cv2.setNumThreads(1);cv2.setUseOptimized(False)
        assert training_renderer._ACTIVE_BUNDLE_SHA is None,'run this module in a fresh process'
        cls.schema=json.loads((Path(os.environ['CONTINUATION_TEST_INPUTS'])/'v9_tool_contract.json').read_text())['model_tool']['input_schema']
        y,x=np.mgrid[:16,:16].astype(np.float32);cls.source=np.stack((.18+.35*x/16,.22+.3*y/16,.4+.07*(x+y)/32),-1).astype(np.float32)
        cls.source_sha=pixel_sha256(cls.source)
        cls.deadline=int(time.time())+1200
        cls.meter_limits=capacity.MeterLimits(128,1024,256,4096,2**20,16384,2**25,1000)
        cls.native_limits=native.NativeBudgetLimits(2**20,2**25,1,4,1,1)
        cls.renderer,cls.meter=native.metered_renderer(cls.evidence/'NATIVE.sqlite',
            jpath_fast.Fast(Path(os.environ['POLICY_TEST_CFG']),Path(os.environ['POLICY_TEST_MODELS'])),
            run_id='isolated-genuine-scored-failure-unit-fixture',max_calls=64,deadline_unix=cls.deadline,
            meter_limits=cls.meter_limits,budget_limits=cls.native_limits,look_catalog={})
        # Unit branches are fixed before reference/fingerprints. Seed21 selects
        # sixteen brushes and stops; seed23 selects zero masks and a valid edit.
        helper=object.__new__(cls);helper.schema=cls.schema
        cls.actor=JointFixture.model(helper)
        with torch.no_grad():
            index=cls.actor._heads['mask_count'];head=cls.actor.config.heads[index];layer=cls.actor.output_heads[index]
            layer.bias.fill_(-80.);layer.bias[head.values.index(0)]=80.;layer.bias[head.values.index(16)]=80.
            cls.actor.output_heads[cls.actor._heads['exposure_presence']].bias.fill_(80.)
            index=cls.actor._heads['exposure_fields'];head=cls.actor.config.heads[index];layer=cls.actor.output_heads[index]
            layer.weight.zero_();layer.bias.fill_(-80.);layer.bias[head.values.index(('Exposure2012',))]=80.
            layer=cls.actor.output_heads[cls.actor._heads['Exposure2012']];layer.weight.zero_();layer.bias.fill_(-80.)
            layer.bias[0]=.2;layer.bias[1]=-10.;layer.bias[2]=80.
        cls.reference=frozen_reference(cls.actor)
        cls.expected_calls=0;cls.cleanup=[]

    @classmethod
    def tearDownClass(cls):
        snapshot=cls.meter.snapshot();cls.meter.close()
        assert snapshot['reserved_calls']==0 and snapshot['used_calls']==cls.expected_calls,snapshot
        (cls.evidence/'CLEANUP.json').write_text(json.dumps({'snapshot':snapshot,'cleanup':cls.cleanup,
            'source_photos':0,'pretrained_models':0,'optimizer_steps':0},indent=2)+'\n')

    def setUp(self):
        self.directory=self.evidence/self._testMethodName;self.directory.mkdir()
        self.temp=SimpleNamespace(name=str(self.directory));self.leases=[];self.owners=[]
        self.pending=core.ContinuationLimits(max_pending_count=1,max_pending_payload_bytes=2**24,
            max_queries=100000,max_prefix_events=100000,max_prefix_payload_bytes=2**24,max_output_tensor_bytes=2**26,
            max_retained_raw_tensor_bytes=2**27,max_memory_tensor_bytes=2**24,max_source_bytes=2**24,max_schema_bytes=2**24,
            max_teacher_bytes=2**24,max_terminal_payload_bytes=2**24,max_terminal_tensor_bytes=2**24,
            max_payload_nodes=1000000,max_payload_depth=128,max_fingerprint_bytes=2**24,deadline_unix=int(time.time())+300)
        self.limits=PreparationLimits(max_manifest_bytes=2**22,max_scan_bytes=2**24,max_row_bytes=2**20,max_batch_records=1,
            max_batch_json_bytes=2**24,max_program_calls=256,max_groups=7,max_queries_per_record=100000,max_total_queries=100000,
            max_prefix_events=100000,max_prefix_json_bytes=2**24,max_input_tensor_bytes=2**24,max_packed_tensor_bytes=2**24,
            max_output_tensor_bytes=2**26,max_decoder_tensor_bytes=2**24,deadline_unix=self.pending.deadline_unix)
        self.rasters=core.RasterLimits(max_observations_per_collection=1,max_total_source_pixels=256,
            max_structural_payload_bytes=2**20,max_raster_payload_bytes=2**24,max_collection_payload_bytes=2**25,
            deadline_unix=self.pending.deadline_unix)
        self.binding={'policy_identity_sha256':digest('unit actual generating component'),
            'request_sha256':digest('unit mechanical request'),'requirement_ids':['mechanical'],
            'assessor_identity_sha256':digest('unused unit assessor'),'comparison_identity_sha256':digest('unused independent comparator')}
        self.episode=DurableReplacementEpisode.create(self.directory/'EPISODE.sqlite',
            ToolsSession.diagnostic(self.renderer,self.source,source_id=self._testMethodName),**self.binding)
        body={'schema':'native-budget-registration/1','meter_identity_sha256':self.meter.identity_sha256,
            'renderer_sha256':self.meter.identity['renderer_sha256'],'max_calls':64,'deadline_unix':self.deadline,
            'max_episodes':1,'reference_component_sha256':digest(['math component','reference']),
            'editor_component_sha256':digest(['math component','editor']),'policy_identity_sha256':self.binding['policy_identity_sha256']}
        p=self.directory/'REGISTRATION.json';p.write_text(json.dumps(body,separators=(',',':'),sort_keys=True))
        self.budget=native.NativeBudget.open_registered(self.meter,native.read_registration(p,sha(p),limits=self.native_limits),limits=self.native_limits)
        self.addCleanup(self.dispose)

    def dispose(self):
        errors=[]
        for owner in self.owners:
            try:owner.close()
            except BaseException as error:errors.append({'owner':repr(error)})
        for lease in self.leases:
            try:lease.abort()
            except BaseException as error:errors.append({'lease':repr(error)})
        try:self.budget.close()
        except BaseException as error:errors.append({'budget':repr(error)})
        try:self.episode.close()
        except BaseException as error:errors.append({'episode':repr(error)})
        self.cleanup.append({'test':self._testMethodName,'errors':errors});self.assertFalse(errors,errors);gc.collect()

    def bank(self,role,ordinal):
        with torch.random.fork_rng():
            torch.manual_seed(901+ordinal)
            states=tuple(torch.randn((1,3,12),dtype=torch.float64,requires_grad=role=='editor') for _ in range(3))
        return MemoryBank(states,torch.ones((1,3),dtype=torch.bool),role=role,
            component_sha256=digest(['math component',role]),context_sha256=digest(['math context',ordinal]),source_sha256=self.source_sha)

    def run_role(self,role,ordinal,seed,replay=None):
        bank=self.bank(role,ordinal);batch,banks,lease=self.batch(banks=(bank,),role=role,n=1)
        record=batch._records[0];options={'generator':torch.Generator().manual_seed(seed)} if role=='editor' else {
            'replay':copy.deepcopy({k:replay[k] for k in ('trace','storage_integrity','backbone_component_sha256')})}
        owner=core.JointAttempt(record.pair_id,record.program_sha256,self.actor if role=='editor' else self.reference,
            bank,self.renderer,self.source.copy(),copy.deepcopy(self.schema),limits=self.pending,raster_limits=self.rasters,
            numerical_profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled()),
            **engine.resource_bounds(self.schema),max_fingerprint_bytes=2**24,**options)
        self.owners.append(owner);authority=self.budget.bind_attempt(owner,self.episode,ordinal);owner.bind_native_attempt(authority)
        ready=owner.advance();stages=[]
        while type(ready) is not dict:
            stages.append(ready.stage);self.assertLessEqual(len(stages),7)
            output=core.execute_lanes(batch,(ready,),limits=self.limits,raster_limits=self.rasters)[0];ready=owner.advance(output)
        return owner,authority,ready

    def stopped_pair(self):
        ticket=self.episode.reserve_attempt(export=True)
        actor,authority,result=self.run_role('editor',0,21)
        self.assertEqual(result['terminal'],'stopped');self.assertFalse(result['executable'])
        reference,ref_authority,replayed=self.run_role('reference',0,21,result)
        self.assertEqual(result['trace'],replayed['trace'])
        return ticket,actor,authority,result,reference,ref_authority,replayed

    def test_stopped_failure_counts_once_preserves_scores_images_and_repair_capacity(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair()
        snapshot=self.meter.snapshot();self.assertEqual(snapshot['reserved_calls'],6)
        before_rng=actor._generator.get_state().clone();before_global=torch.random.get_rng_state().clone()
        before_python=random.getstate();before_numpy=np.random.get_state()
        with self.assertRaises(native.NativeBudgetHeld):authority.execute_output()
        with self.assertRaises(native.NativeBudgetHeld):ref_authority.commit_scored_failure()
        with self.assertRaises((native.NativeBudgetHeld,EpisodePending)):self.episode.record_scored_failure(ticket,authority)
        delivered=authority.commit_scored_failure();self.assertEqual(delivered['delivery'],'failure_recorded_once')
        proof=delivered['scored_failure'];self.assertEqual(proof['trace'],result['trace'])
        self.assertEqual(proof['actor_scores']['whole_log_prob']['value'],float(result['scores']['whole_log_prob'].detach()))
        self.assertEqual(proof['reference_scores']['whole_log_prob']['value'],float(replayed['scores']['whole_log_prob'].detach()))
        self.assertEqual(proof['ordinal'],1);self.assertEqual(proof['native_ordinal'],0)
        self.assertEqual(self.episode.snapshot()['attempts_used'],1);self.assertEqual(self.episode.snapshot()['status'],'invalid_initial')
        np.testing.assert_array_equal(self.episode.image('original'),self.source)
        np.testing.assert_array_equal(self.episode.image('current'),self.source)
        after=self.meter.snapshot();self.assertEqual(after['used_calls'],snapshot['used_calls']);self.assertEqual(after['reserved_calls'],3)
        self.assertEqual(delivered['native_cancellation'],{'cancelled_unattempted_slots':3,'actual_attempts_refunded':0})
        duplicate=authority.commit_scored_failure();self.assertEqual(duplicate['delivery'],'saved_failure_receipt')
        self.assertEqual(self.meter.snapshot(),after)
        torch.testing.assert_close(actor._generator.get_state(),before_rng,atol=0,rtol=0)
        torch.testing.assert_close(torch.random.get_rng_state(),before_global,atol=0,rtol=0)
        self.assertEqual(random.getstate(),before_python);self.assertEqual(np.random.get_state()[0],before_numpy[0])
        np.testing.assert_array_equal(np.random.get_state()[1],before_numpy[1])
        with closing(sqlite3.connect(self.directory/'EPISODE.sqlite')) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM images').fetchone()[0],1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE kind='attempt_completed'").fetchone()[0],1)

    def test_duplicate_method_shadow_and_private_receipt_changes_refuse_before_callbacks(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair();authority.commit_scored_failure()
        callbacks=[];original=authority._episode_methods
        def bad(*args,**kwargs):callbacks.append(True)
        try:
            authority._episode_methods=(*original[:3],bad)
            with self.assertRaises(native.NativeBudgetHeld):authority.commit_scored_failure()
        finally:authority._episode_methods=original
        self.assertEqual(callbacks,[])
        for field,bad_value in (('_ordinal',1),('_failure_receipt_sha',digest('foreign receipt'))):
            previous=getattr(authority,field)
            try:
                setattr(authority,field,bad_value)
                with self.assertRaises(native.NativeBudgetHeld):authority.commit_scored_failure()
            finally:setattr(authority,field,previous)
        actor.close();reference.close()
        self.assertEqual(authority.commit_scored_failure()['delivery'],'saved_failure_receipt')

    def test_read_only_ack_survives_resume_and_never_generates_or_renders(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair();row=authority.commit_scored_failure()
        checkpoint=self.episode.checkpoint();before=self.meter.snapshot();self.episode.close()
        self.episode=DurableReplacementEpisode.resume(self.directory/'EPISODE.sqlite',
            ToolsSession.diagnostic(self.renderer,self.source,source_id=self._testMethodName),checkpoint=checkpoint,**self.binding)
        saved=self.episode.scored_failure_receipt(ticket,row['scored_failure_receipt_sha256'])
        self.assertEqual(saved['delivery'],'saved_failure_receipt');self.assertEqual(saved['scored_failure'],row['scored_failure'])
        self.assertEqual(self.meter.snapshot(),before)
        with self.assertRaises(EpisodePending):self.episode.scored_failure_receipt(ticket,digest('not this receipt'))

    def test_invalid_initial_repair_uses_actual_original_observation(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair();authority.commit_scored_failure()
        repair_ticket=self.episode.reserve_attempt(export=True)
        packet=self.episode.observation_packet();self.assertEqual(packet['observation_attempt_id'],'original')
        self.assertEqual(packet['applied_calls'],[]);np.testing.assert_array_equal(packet['observation_rgb'],self.source)
        repair,repair_authority,repaired=self.run_role('editor',1,23)
        own_ref,own_authority,scored=self.run_role('reference',1,23,repaired)
        self.assertEqual(repaired['terminal'],'complete');self.assertEqual(repaired['trace'],scored['trace'])
        with self.assertRaises(native.NativeBudgetHeld):repair_authority.commit_scored_failure()
        before=self.meter.snapshot();delivered=repair_authority.execute_output();self.assertEqual(delivered['delivery'],'executed_once')
        self.assertEqual(self.episode.snapshot()['attempts_used'],2)
        self.assertEqual(self.episode.snapshot()['attempts'][1]['calls'],repaired['normalized_execution_program'])
        np.testing.assert_array_equal(self.episode.image('original'),self.source)
        expected,_=self.renderer.prepare(self.source).render(repaired['normalized_execution_program'],export=True)
        np.testing.assert_array_equal(self.episode.image('current'),expected)
        self.__class__.expected_calls+=4

    def test_append_faults_hold_without_redraw_and_after_commit_is_readable(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair()
        tool=next(i for i in range(6) if sys.monitoring.get_tool(i) is None);sys.monitoring.use_tool_id(tool,'actual journal postcommit fault')
        code=Journal.append.__code__;seen=[]
        def fail_after(code,offset,value):
            frame=sys._getframe(1)
            if frame.f_locals.get('kind')=='attempt_completed':seen.append(True);raise OSError('unit actual postcommit acknowledgement loss')
        sys.monitoring.register_callback(tool,sys.monitoring.events.PY_RETURN,fail_after)
        sys.monitoring.set_local_events(tool,code,sys.monitoring.events.PY_RETURN)
        try:
            with self.assertRaises(EpisodePending):authority.commit_scored_failure()
        finally:
            sys.monitoring.set_local_events(tool,code,sys.monitoring.events.NO_EVENTS);sys.monitoring.register_callback(tool,sys.monitoring.events.PY_RETURN,None);sys.monitoring.free_tool_id(tool)
        self.assertEqual(seen,[True]);self.assertTrue(self.episode._faulted)
        with self.assertRaises((native.NativeBudgetHeld,EpisodePending)):authority.commit_scored_failure()
        checkpoint=self.episode.checkpoint();self.episode.close()
        self.episode=DurableReplacementEpisode.resume(self.directory/'EPISODE.sqlite',
            ToolsSession.diagnostic(self.renderer,self.source,source_id=self._testMethodName),checkpoint=checkpoint,**self.binding)
        row=self.episode.scored_failure_receipt(ticket,authority._failure_receipt_sha)
        self.assertEqual(row['delivery'],'saved_failure_receipt');self.assertEqual(self.episode.snapshot()['attempts_used'],1)


if __name__=='__main__':unittest.main()
