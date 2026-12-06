"""Actual tiny joint S/T/G integration; synthetic cache metadata, zero rendering."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import unittest
from unittest.mock import patch
import torch
from action_units_v2 import digest
from policy_decoder_v1 import QueryKey, PrefixDecision
from policy_joint_batch_prepare_v1 import StageWork
from policy_joint_batch_prepare_v1 import prepare as packer
from . import continuation as c
from . import terminal as t
from .test_support import JointFixture, engine


class TerminalCacheTests(JointFixture, unittest.TestCase):
    def test_cached_terminal_and_active_g_keep_original_positions_and_gradients(self):
        batch,banks,lease,model,owners = self.pair()
        stopped,ready = self.after_s(batch,owners)
        self.assertEqual(stopped['terminal'],'stopped'); self.assertEqual(ready.stage,'G')
        slot = owners[0].terminal_slot()
        output,count = self.forward_count(lambda:c.execute_lanes(batch,(slot,ready),limits=self.limits))
        self.assertEqual(count,1); self.assertIs(type(output[0]),t.TerminalReturn)
        self.assertIs(type(output[1]),c.StageDelivery)
        receipt = output[1]._receipt
        self.assertEqual(receipt['lane_kinds'],['terminal','ready']); self.assertEqual(receipt['dropped_records'],0)
        self.assertEqual(receipt['groups'][0]['original_row_indices'],[1]); self.assertEqual(receipt['counts']['records'],2)
        self.assertEqual(receipt['counts']['terminal_owned_and_readback_tensor_bytes'],16)
        self.assertFalse(receipt['cache_lease_finalized']); self.assertFalse(receipt['training_admitted'])
        score = output[0].score+sum(raw.sum() for raw in output[1]._raws)
        gradients = torch.autograd.grad(score,tuple(model.parameters())+(banks[1].hidden_states[0],),allow_unused=True)
        self.assertIsNotNone(gradients[-1]); self.assertGreater(float(gradients[-1].abs().sum()),0)
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients if value is not None))
        self.assertTrue(all(value.grad is None for value in model.parameters()))
        held = owners[1].advance(output[1]); self.assertIs(type(held),c.BoundaryHold)
        snapshot = held.snapshot(); self.assertFalse(snapshot['complete_policy_trace']); self.assertEqual(snapshot['raster_calls'],0)
        with self.assertRaises(c.AlreadyReserved): held.snapshot()
        self.assertEqual(digest(owners[0]._result['trace']),digest(stopped['trace']))
        self.assertTrue(lease.finish()['complete_first_pass'])

    def test_terminal_cache_all_observation_fields_hold_before_neural_or_reservation(self):
        batch,banks,lease,model,owners = self.pair(); stopped,ready = self.after_s(batch,owners)
        slot = owners[0].terminal_slot()
        for name,bad in (('memory_source_sha256',digest('wrong source')),('context_sha256',digest('wrong context')),
                ('role','reference'),('component_sha256',digest('wrong component'))):
            wrong,_,_ = self.batch(banks=banks,overrides={0:{name:bad}})
            def attempt():
                with self.assertRaisesRegex(ValueError,'terminal memory differs'):
                    c.execute_lanes(wrong,(slot,ready),limits=self.limits)
            _,count = self.forward_count(attempt); self.assertEqual(count,0)
            self.assertEqual(slot._state,'fresh'); self.assertEqual(ready._state,'fresh')
        with self.assertRaises(ValueError): c.execute_lanes(batch,(ready,slot),limits=self.limits)
        self.assertEqual(owners[0]._status,'complete'); self.assertEqual(owners[1]._status,'ready')

    def test_private_engine_entry_requires_real_running_owner_not_public_bridge(self):
        batch,banks,lease,model,owners = self.pair(); owner = owners[0]; ticket = owner.advance()
        with self.assertRaisesRegex(ValueError,'live owning generator'):
            owner._engine_entry(model,banks[0],owner._renderer,owner._source,owner._schema,**owner._options)
        class Fake:
            def _engine_entry(self,*args,**kwargs): pass
            def _engine_ready(self,*args,**kwargs): pass
        fake = Fake()
        with patch.object(c,'JointAttempt',Fake):
            iterator = engine._joint_editor_steps(model,banks[0],self.renderer,self.source.copy(),self.schema,
                _continuation=fake,**owner._options)
            with self.assertRaises(ValueError): next(iterator)
        with patch.object(owner,'_engine_entry',types.MethodType(c.JointAttempt._engine_entry,owners[1])):
            with self.assertRaises(ValueError): owner._verify()
        ticket.verify()

    def test_generated_factory_descriptor_changes_refuse_before_foreign_callbacks(self):
        calls = []
        class Foreign:
            @property
            def __func__(self):
                calls.append('foreign descriptor')
                raise AssertionError('must not inspect a foreign descriptor')
        def foreign(*args, **kwargs):
            calls.append('foreign function')
            raise AssertionError('must not call a foreign factory')
        original = c.JointAttempt.__dict__['from_generated']
        for descriptor in (Foreign(), staticmethod(foreign), property(foreign)):
            try:
                setattr(c.JointAttempt, 'from_generated', descriptor)
                with self.assertRaises(c.ContinuationHeld): c.module_verify()
            finally:
                setattr(c.JointAttempt, 'from_generated', original)
            c.module_verify()  # In-place replacement preserves original key order.
        self.assertEqual(calls, [])
        # Deletion/reinsertion changes class-namespace insertion order, which the
        # strict guardian intentionally seals. A fresh metadata-only process
        # proves deletion refusal without contaminating later scientific tests.
        script = """from policy_joint_continuation_v1 import continuation as c
c.module_verify()
delattr(c.JointAttempt, 'from_generated')
try:
 c.module_verify()
except c.ContinuationHeld:
 print('deleted factory refused')
else:
 raise AssertionError('deleted descriptor accepted')
"""
        child = None; primary = None; cleanup = []; stdout = stderr = b''
        started = time.monotonic(); parent_group = os.getpgrp(); child_group = None
        try:
            child = subprocess.Popen([sys.executable, '-B', '-c', script],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            child_group = os.getpgid(child.pid)
            self.assertEqual(child_group, parent_group)  # Existing owned outer PG.
            stdout, stderr = child.communicate(timeout=30)
        except BaseException as error:
            primary = error
        finally:
            if child is not None:
                if child.poll() is None:
                    try: child.kill()
                    except ProcessLookupError: pass
                    except BaseException as error: cleanup.append(type(error).__name__)
                try: child.wait(timeout=5)
                except BaseException as error: cleanup.append(type(error).__name__)
                for pipe in (child.stdout, child.stderr):
                    try: pipe.close()
                    except BaseException as error: cleanup.append(type(error).__name__)
            absent = False
            if child is not None:
                try: os.kill(child.pid, 0)
                except ProcessLookupError: absent = True
                except BaseException as error: cleanup.append(type(error).__name__)
            receipt = {'scope': 'descriptor deletion metadata subprocess; no owner/model/native requested',
                'child_pid': None if child is None else child.pid, 'child_pgid': child_group,
                'parent_owned_pgid': parent_group, 'detached_session': False,
                'exit_code': None if child is None else child.returncode,
                'child_reaped': child is not None and child.returncode is not None,
                'child_pid_absent': absent, 'seconds': time.monotonic() - started,
                'primary_failure_type': None if primary is None else type(primary).__name__,
                'cleanup_errors': cleanup}
            (Path(os.environ['CONTINUATION_TEST_EVIDENCE']) / 'DELETED_FACTORY_SUBPROCESS.json').write_text(
                json.dumps(receipt, indent=2) + '\n')
        if primary is not None: raise primary
        self.assertFalse(cleanup); self.assertTrue(absent)
        self.assertEqual(child.returncode, 0); self.assertEqual(stdout, b'deleted factory refused\n')
        self.assertEqual(stderr, b'')
        c.module_verify()

    def test_equal_byte_parameter_replacement_and_restore_mutation_hold_before_rng(self):
        for mutation in ('replacement','mutate_restore'):
            with self.subTest(mutation=mutation):
                batch,banks,lease,model,owners = self.pair(); owner = owners[0]; owner.advance()
                rng = owner._generator.get_state().clone()
                if mutation == 'replacement': model.query_head.weight = torch.nn.Parameter(model.query_head.weight.detach().clone())
                else:
                    with torch.no_grad():
                        saved = model.query_head.weight.clone(); model.query_head.weight.add_(1); model.query_head.weight.copy_(saved)
                generator = owner._generator
                with self.assertRaises(ValueError): owner.advance(None)
                torch.testing.assert_close(generator.get_state(),rng,atol=0,rtol=0)
                self.assertEqual(owner._status,'held'); self.assertIsNone(owner._iterator)

    def test_pending_and_payload_caps_reject_before_neural(self):
        batch,banks,lease,model,owners = self.pair()
        for limits in (replace(self.pending,max_pending_count=2),replace(self.pending,max_source_bytes=1),
                replace(self.pending,max_schema_bytes=1),replace(self.pending,max_queries=1)):
            def attempt():
                with self.assertRaises(ValueError): self.owner(batch,banks,model,0,limits=limits)
            _,count = self.forward_count(attempt); self.assertEqual(count,0)
        small = self.owner(batch,banks,model,0,limits=replace(self.pending,max_pending_payload_bytes=1024))
        _,count = self.forward_count(lambda:self.assertRaises(ValueError,small.advance))
        self.assertEqual(count,0); self.assertEqual(small._status,'held')

    def test_wrong_delivery_disposes_owner_and_consumed_raw_storage_is_cleared(self):
        batch,banks,lease,model,owners = self.pair()
        tickets = tuple(owner.advance() for owner in owners)
        outputs = c.execute_lanes(batch,tickets,limits=self.limits)
        with self.assertRaises(ValueError): owners[0].advance(outputs[1])
        self.assertEqual(owners[0]._status,'held'); self.assertIsNone(owners[0]._iterator)
        self.assertEqual(tickets[0]._queries,()); self.assertEqual(outputs[0]._raws,())
        self.assertIsNone(outputs[0]._receipt)
        ready = owners[1].advance(outputs[1]); self.assertEqual(ready.stage,'G')
        self.assertEqual(outputs[1]._raws,()); self.assertIsNone(outputs[1]._receipt)

    def test_reserved_ready_winner_survives_close_advance_and_duplicate_contenders(self):
        batch,banks,lease,model,owners = self.pair()
        ready = tuple(owner.advance() for owner in owners)
        def loser():
            for owner in owners:
                with self.assertRaises(c.AlreadyReserved): owner.close()
                with self.assertRaises(c.AlreadyReserved): owner.advance()
            with self.assertRaises(c.AlreadyReserved): c.execute_lanes(batch,ready,limits=self.limits)
            self.assertTrue(all(lane._state=='reserved' for lane in ready))
        outputs = self.contention(lambda:c.execute_lanes(batch,ready,limits=self.limits),loser)
        self.assertTrue(all(lane._state=='delivered' for lane in ready))
        states = tuple(owner.advance(output) for owner,output in zip(owners,outputs))
        self.assertEqual(states[0]['terminal'],'stopped'); self.assertEqual(states[1].stage,'G')

    def test_raw_two_buffer_cap_exact_boundary_and_atomic_packer_claims(self):
        from policy_joint_batch_prepare_v1.test_prepare import BatchPreparationTests
        helper = BatchPreparationTests(); helper.setUp(); self.addCleanup(helper.doCleanups)
        bytes_needed = 2*8*4*8
        limits = replace(helper.limits,max_output_tensor_bytes=bytes_needed)
        batch,_ = helper.batch(n=8,physical=8,limits=limits)
        works = tuple(StageWork(record.pair_id,record.program_sha256,'G',tuple(QueryKey('geometry','mask',0,record_index=i,component_index=j) for j in range(2)),
            (PrefixDecision('S',QueryKey('kind','mask',0),'linear'),),helper.bank(i),
            helper.bank(i).source_sha256[0],helper.bank(i).context_sha256) for i,record in enumerate(batch._records))
        prepared = packer.prepare_stage_batch(batch,works,helper.cfg,limits=limits)
        self.assertEqual(prepared.receipt()['counts']['raw_output_tensor_bytes'],bytes_needed//2)
        self.assertEqual(prepared.receipt()['counts']['owned_and_readback_output_tensor_bytes'],bytes_needed)
        below = replace(limits,max_output_tensor_bytes=bytes_needed-1)
        helper2 = BatchPreparationTests(); helper2.setUp(); self.addCleanup(helper2.doCleanups)
        smaller,_ = helper2.batch(n=8,physical=8,limits=below)
        with self.assertRaisesRegex(ValueError,'tensor bound'):
            packer.prepare_stage_batch(smaller,works,helper.cfg,limits=below)
        model = helper.model()
        def loser():
            with self.assertRaises(ValueError): prepared.execute(model)
        result = self.contention(lambda:prepared.execute(model),loser)
        def readback_loser():
            with self.assertRaises(ValueError): result.readback()
        rows,receipt = self.contention(result.readback,readback_loser,code=packer.StageBatchResult._snapshot.__code__)
        self.assertEqual(len(rows),8)
        with self.assertRaises(ValueError): result.readback()
        self.assertEqual(receipt['dropped_records'],0)

    def test_all_lanes_stay_reserved_until_later_delivery_construction_finishes(self):
        batch,banks,lease,model,owners = self.pair()
        ready = tuple(owner.advance() for owner in owners)
        def loser():
            self.assertTrue(all(lane._state=='reserved' for lane in ready))
            self.assertIsNone(ready[0]._delivery)
            for owner in owners:
                with self.assertRaises(c.AlreadyReserved): owner.close()
                with self.assertRaises(c.AlreadyReserved): owner.advance()
        output = self.contention(lambda:c.execute_lanes(batch,ready,limits=self.limits),loser,
            code=c.StageDelivery.__init__.__code__,nth=2)
        self.assertTrue(all(lane._state=='delivered' for lane in ready))
        self.assertTrue(all(lane._delivery is item for lane,item in zip(ready,output)))
    def test_one_record_tail_pauses_actual_recursive_t1_through_t4_before_v(self):
        import copy
        from policy_joint_batch_prepare_v1.test_prepare import BatchPreparationTests
        row = BatchPreparationTests.row(self,0)
        spec = copy.deepcopy(row['original_program']['calls'][0]['params']['spec'])
        for mode in ('add','subtract','intersect','add'):
            spec = {'kind':'combine','components':[{'mode':mode,'spec':spec}],'opacity':.75}
        row['original_program']['calls'][0]['params']['spec'] = spec
        row['original_program']['program_sha256'] = digest(row['original_program']['calls'])
        original_sha = digest(row)
        batch,banks,lease = self.batch(rows=[row]); model = self.model()
        owner = self.owner(batch,banks,model,0,mode='teacher'); item = owner.advance(); stages = []
        while type(item) is c.ReadyStage:
            stages.append(item.stage)
            delivered = c.execute_lanes(batch,(item,),limits=self.limits)
            receipt = delivered[0]._receipt
            self.assertEqual(receipt['counts']['records'],1); self.assertEqual(receipt['dropped_records'],0)
            self.assertEqual(receipt['groups'][0]['original_row_indices'],[0])
            item = owner.advance(delivered[0])
        self.assertEqual(stages,['S','T1','T2','T3','T4','G'])
        self.assertIs(type(item),c.BoundaryHold); held = item.snapshot()
        self.assertTrue(any(value['stage']=='T4' for value in held['steps']))
        self.assertFalse(any(value['stage']=='V' for value in held['steps']))
        self.assertEqual(digest(row),original_sha); self.assertTrue(lease.finish()['complete_first_pass'])

    def test_generated_t1_count_stop_closes_real_history_and_transports_without_nn(self):
        batch,banks,lease = self.batch(n=1); model = self.model()
        with torch.no_grad():
            for name,value in {'mask_count':5,'node_kind':'combine','fields_combine':(),
                    'count_combine':16,'edge_mode':'add'}.items():
                index = model._heads[name]; head = model.config.heads[index]
                model.output_heads[index].weight.zero_(); model.output_heads[index].bias.fill_(-80.)
                model.output_heads[index].bias[head.values.index(value)] = 80.
        owner = self.owner(batch,banks,model,0)
        first = owner.advance(); self.assertEqual(first.stage,'S')
        second = owner.advance(c.execute_lanes(batch,(first,),limits=self.limits)[0])
        self.assertEqual(second.stage,'T1')
        result = owner.advance(c.execute_lanes(batch,(second,),limits=self.limits)[0])
        self.assertEqual(result['terminal'],'stopped'); self.assertEqual(result['trace']['steps'][-1]['stage'],'T1')
        closed_trace = digest(result['trace']); slot = owner.terminal_slot()
        output,count = self.forward_count(lambda:c.execute_lanes(batch,(slot,),limits=self.limits))
        self.assertEqual(count,0); self.assertEqual(digest(output[0].trace),closed_trace)
        torch.testing.assert_close(output[0].score,result['scores']['whole_log_prob'],atol=0,rtol=0)
        self.assertTrue(lease.finish()['complete_first_pass'])

    def test_heterogeneous_active_t1_and_g_preserve_rows_prefixes_and_source_banks(self):
        import copy
        from policy_joint_batch_prepare_v1.test_prepare import BatchPreparationTests
        rows = [BatchPreparationTests.row(self,i) for i in range(2)]
        spec = copy.deepcopy(rows[0]['original_program']['calls'][0]['params']['spec'])
        for mode in ('add','subtract','intersect','add'):
            spec = {'kind':'combine','components':[{'mode':mode,'spec':spec}],'opacity':.75}
        rows[0]['original_program']['calls'][0]['params']['spec'] = spec
        rows[0]['original_program']['program_sha256'] = digest(rows[0]['original_program']['calls'])
        originals = digest(rows)
        batch,banks,lease = self.batch(rows=rows); model = self.model()
        owners = tuple(self.owner(batch,banks,model,i,mode='teacher') for i in range(2))
        ready_s = tuple(owner.advance() for owner in owners)
        after_s = tuple(owner.advance(output) for owner,output in zip(owners,c.execute_lanes(batch,ready_s,limits=self.limits)))
        self.assertEqual({item.stage for item in after_s},{'T1','G'})
        prefix_shas = tuple(digest([c._literal_event(value) for value in item._prefixes]) for item in after_s)
        outputs,count = self.forward_count(lambda:c.execute_lanes(batch,after_s,limits=self.limits))
        self.assertEqual(count,2); receipt = outputs[0]._receipt
        self.assertEqual(receipt['decoder_calls'],2); self.assertEqual(receipt['pair_ids'],list(batch.pair_ids))
        self.assertEqual(receipt['counts']['records'],2); self.assertEqual(receipt['dropped_records'],0)
        self.assertEqual({group['stage'] for group in receipt['groups']},{'T1','G'})
        for group in receipt['groups']:
            indices = group['original_row_indices']
            self.assertEqual(indices,[i for i,item in enumerate(after_s) if item.stage==group['stage']])
            self.assertEqual(group['source_contexts'],[{'pair_id':owners[i].pair_id,'context':banks[i].context_sha256,
                'source':banks[i].source_sha256[0]} for i in indices])
        for index,(item,output) in enumerate(zip(after_s,outputs)):
            self.assertEqual(len(output._raws),len(item._queries))
            self.assertEqual(digest([c._literal_event(value) for value in item._prefixes]),prefix_shas[index])
        following = tuple(owner.advance(output) for owner,output in zip(owners,outputs))
        active = [item for item in following if type(item) is c.ReadyStage]
        held = [item for item in following if type(item) is c.BoundaryHold]
        self.assertEqual(len(active),1); self.assertEqual(active[0].stage,'T2'); self.assertEqual(len(held),1)
        def attempt():
            with self.assertRaises(ValueError): c.execute_lanes(batch,following,limits=self.limits)
        _,count = self.forward_count(attempt); self.assertEqual(count,0)
        self.assertEqual(active[0]._state,'fresh'); self.assertFalse(held[0].snapshot()['complete_policy_trace'])
        self.assertEqual(digest(rows),originals); self.assertTrue(lease.finish()['complete_first_pass'])
