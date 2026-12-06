"""Concurrent/uncertain journal delivery and genuine byte-invalid sampled trace."""
import copy
import json
import sys
import threading
import unittest
from pathlib import Path

import cv2
import torch
import training_renderer
from action_units_v2 import digest
from policy_context_compact_v1 import CompactQwen35Context
from policy_decoder_v1 import frozen_reference
from policy_replace_v1 import DurableReplacementEpisode,EpisodePending
from policy_replace_v1.journal import Journal
from policy_tools_v4 import ToolsSession
from . import budget as native
from .test_scored_failure import ScoredFailureTests


class ExtendedScoredFailureTests(ScoredFailureTests):
    def test_concurrent_commit_keeps_winner_and_records_one_attempt(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair()
        entered=threading.Event();release=threading.Event();outputs=[];errors=[]
        code=DurableReplacementEpisode.record_scored_failure.__code__
        tool=next(i for i in range(6) if sys.monitoring.get_tool(i) is None);sys.monitoring.use_tool_id(tool,'genuine failure publication winner')
        def barrier(code,offset):
            entered.set()
            if not release.wait(20):raise RuntimeError('bounded failure-publication contender barrier')
        sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,barrier)
        sys.monitoring.set_local_events(tool,code,sys.monitoring.events.PY_START)
        def winner():
            try:
                before=training_renderer.effective_configuration(self.renderer.F)
                # The renderer binds actual OpenCV flags. New threads must
                # install the SAME declared numerical mode, never forge an
                # identity or remove the check to enter the publication path.
                expected=self.renderer.identity['bundle_manifest']['effective_configuration']['opencv']
                cv2.setNumThreads(expected['threads']);cv2.setUseOptimized(expected['optimized']);cv2.ocl.setUseOpenCL(expected['opencl'])
                if hasattr(cv2,'ipp'):
                    if hasattr(cv2.ipp,'setUseIPP') and expected['ipp'] is not None:cv2.ipp.setUseIPP(expected['ipp'])
                    if hasattr(cv2.ipp,'setUseIPP_NotExact') and expected['ipp_not_exact'] is not None:cv2.ipp.setUseIPP_NotExact(expected['ipp_not_exact'])
                after=training_renderer.effective_configuration(self.renderer.F)
                (self.directory/'THREAD_NUMERICS.json').write_text(json.dumps({'before':before,'after':after,
                    'expected':self.renderer.identity['bundle_manifest']['effective_configuration']},indent=2)+'\n')
                self.assertEqual(after,self.renderer.identity['bundle_manifest']['effective_configuration'])
                outputs.append(authority.commit_scored_failure())
            except BaseException as error:errors.append(error)
        thread=threading.Thread(target=winner);thread.start()
        try:
            self.assertTrue(entered.wait(20),[repr(e) for e in errors])
            with self.assertRaises((ValueError,native.NativeBudgetHeld)):authority.commit_scored_failure()
            self.assertTrue(actor._advancing);self.assertEqual(authority._output,'reserved')
            self.assertEqual(self.episode.snapshot()['status'],'generation_reserved')
        finally:
            release.set();thread.join(30)
            sys.monitoring.set_local_events(tool,code,sys.monitoring.events.NO_EVENTS)
            sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,None);sys.monitoring.free_tool_id(tool)
        self.assertFalse(thread.is_alive());self.assertFalse(errors,errors);self.assertEqual(len(outputs),1)
        self.assertEqual(outputs[0]['delivery'],'failure_recorded_once')
        self.assertEqual(self.episode.snapshot()['attempts_used'],1)
        self.assertEqual(authority.commit_scored_failure()['delivery'],'saved_failure_receipt')

    def test_before_append_fault_keeps_charged_hold_and_prefix_without_redraw(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair()
        proof=authority._failure_body()
        (self.directory/'ACTUAL_SCORED_PREFIX.json').write_text(json.dumps(proof,indent=2)+'\n')
        before_rng=actor._generator.get_state().clone();before=self.meter.snapshot()
        code=Journal.append.__code__;seen=[]
        tool=next(i for i in range(6) if sys.monitoring.get_tool(i) is None);sys.monitoring.use_tool_id(tool,'genuine before-append failure')
        def fail_before(code,offset):
            frame=sys._getframe(1)
            if frame.f_locals.get('kind')=='attempt_completed':seen.append(True);raise OSError('unit before SQLite append')
        sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,fail_before)
        sys.monitoring.set_local_events(tool,code,sys.monitoring.events.PY_START)
        try:
            with self.assertRaises(EpisodePending):authority.commit_scored_failure()
        finally:
            sys.monitoring.set_local_events(tool,code,sys.monitoring.events.NO_EVENTS)
            sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,None);sys.monitoring.free_tool_id(tool)
        self.assertEqual(seen,[True]);self.assertTrue(self.episode._faulted)
        self.assertEqual(self.meter.snapshot(),before)
        torch.testing.assert_close(actor._generator.get_state(),before_rng,atol=0,rtol=0)
        checkpoint=self.episode.checkpoint();self.episode.close()
        self.episode=DurableReplacementEpisode.resume(self.directory/'EPISODE.sqlite',
            ToolsSession.diagnostic(self.renderer,self.source,source_id=self._testMethodName),checkpoint=checkpoint,**self.binding)
        state=self.episode.snapshot();self.assertEqual(state['attempts_used'],1)
        self.assertEqual(state['status'],'infrastructure_hold');self.assertEqual(state['attempts'],[])
        with self.assertRaises(EpisodePending):self.episode.reserve_attempt(export=True)
        with self.assertRaises(EpisodePending):self.episode.scored_failure_receipt(ticket,proof['receipt_sha256'])

    def test_genuine_sampled_byte_invalid_terminal_commits_without_native_output(self):
        # This separate unit distribution deliberately samples512 nontrivial
        # brush points. It fits point/call counts but exceeds the exact original
        # native program-byte limit. Every actual sampled coordinate is retained.
        self.actor=copy.deepcopy(self.__class__.actor)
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
        ticket=self.episode.reserve_attempt(export=True);before=self.meter.snapshot()
        actor,authority,result=self.run_role('editor',0,21)
        (self.directory/'ACTUAL_INVALID_PREFIX.json').write_text(json.dumps({'terminal':result['terminal'],
            'invalid_reason':result.get('invalid_reason'),'trace':result['trace']},indent=2)+'\n')
        self.assertEqual(result['terminal'],'invalid');self.assertFalse(result['executable'])
        reference,ref_authority,replayed=self.run_role('reference',0,21,result)
        self.assertEqual(result['trace'],replayed['trace']);self.assertEqual(result['invalid_reason'],replayed['invalid_reason'])
        row=authority.commit_scored_failure();self.assertEqual(row['delivery'],'failure_recorded_once')
        self.assertEqual(row['scored_failure']['terminal'],'invalid')
        self.assertEqual(row['scored_failure']['trace']['status'],'complete')
        self.assertFalse(row['scored_failure']['actor_scores']['stopped'])
        self.assertEqual(self.meter.snapshot()['used_calls'],before['used_calls'])
        self.assertEqual(self.episode.snapshot()['status'],'invalid_initial')

    def test_invalid_initial_repair_context_has_only_actual_original_image(self):
        ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair();authority.commit_scored_failure()
        repair_ticket=self.episode.reserve_attempt(export=True)
        pin=Path('/path/to/pt_renderer-editor-integration-20261029/integration_validation_20261029/qwen35_context/pin')
        import hashlib
        provider=CompactQwen35Context(pin,hashlib.sha256((pin/'pin_receipt.json').read_bytes()).hexdigest(),
            role_prompts={'editor':'Mechanical actual repair observation.','assessor':'Unused unit role.'},
            context_limit=4096,min_pixels=4096,max_pixels=4096,assessor_generation_tokens=4,
            state_limits={'max_input_bytes':2**20,'max_nodes':100000,'max_depth':64,'max_visible_bytes':2**20,'max_dag_bytes':2**21})
        prepared=[]
        for role in ('editor','reference'):
            context=provider.prepare(self.episode,'unit mechanical request',role=role,ticket=repair_ticket,
                reference_identity_sha256=digest(['math component','reference']) if role=='reference' else None)
            self.assertEqual(context.receipt['phase'],'replacement')
            self.assertEqual(len(context.receipt['observations']),1)
            self.assertEqual(context.receipt['observations'][0]['role'],'immutable_original')
            self.assertNotIn('applied_state',context.native_body)
            self.assertEqual(context.native_body['policy_invalid_initial'],{'stage':'sampled_trace','reason':'stopped'})
            prepared.append(context)
        self.assertEqual(prepared[0].receipt['conditioning_sha256'],prepared[1].receipt['conditioning_sha256'])
        (self.directory/'ACTUAL_ONE_IMAGE_REPAIR_CONTEXTS.json').write_text(json.dumps([c.receipt for c in prepared],indent=2)+'\n')


def load_tests(loader,tests,pattern):
    # Reuse the normal imported mathematical fixture, execute only new cases.
    return unittest.TestSuite(ExtendedScoredFailureTests(name) for name in ExtendedScoredFailureTests.__dict__ if name.startswith('test_'))


if __name__=='__main__':unittest.main()
