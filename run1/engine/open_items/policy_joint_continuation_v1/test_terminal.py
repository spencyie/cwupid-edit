"""Real generated terminal history, exact capabilities and output ownership."""
from dataclasses import replace
import threading
import unittest
from unittest.mock import patch
import torch
from action_units_v2 import digest
from policy_decoder_v1 import frozen_reference, MemoryBank
from . import continuation as c
from . import terminal as t
from .test_support import JointFixture


class TerminalTests(JointFixture, unittest.TestCase):
    def stopped(self):
        batch,banks,lease,model,owners = self.pair(both_stop=True)
        results = self.after_s(batch,owners)
        self.assertTrue(all(result['terminal']=='stopped' for result in results))
        return batch,banks,lease,model,owners,results

    def test_real_closed_trace_two_owned_buffers_and_sequential_carries(self):
        batch,banks,lease,model,owners,results = self.stopped()
        slots = tuple(owner.terminal_slot() for owner in owners)
        self.assertEqual(slots[0].output_bytes(),16)
        output,count = self.forward_count(lambda:c.execute_lanes(batch,slots,limits=self.limits))
        self.assertEqual(count,0)
        for index,(slot,item) in enumerate(zip(slots,output)):
            self.assertIs(type(item),t.TerminalReturn); self.assertEqual(item.trace,results[index]['trace'])
            self.assertIs(item.score,item.score)
            self.assertNotEqual(item.score.data_ptr(),slot._owned_return._score.data_ptr())
            self.assertNotEqual(item.score.data_ptr(),slot._score.data_ptr())
            self.assertEqual(item.score.dtype,torch.float64); self.assertTrue(item.score.requires_grad)
            self.assertFalse(item.snapshot()['terminal_metadata']['new_policy_events_in_this_batch'])
            with self.assertRaises(ValueError): slot._owned_return.clone()
        newslots = tuple(owner.terminal_slot() for owner in owners)
        self.assertEqual(newslots[0].metadata()['transport_issue_ordinal'],2)
        carried = c.execute_lanes(batch,newslots,limits=self.limits)
        self.assertEqual(carried[0].trace,output[0].trace)
        torch.testing.assert_close(carried[0].score,output[0].score,rtol=0,atol=0)
        self.assertTrue(lease.finish()['complete_first_pass'])

    def test_one_outstanding_owner_slot_and_atomic_duplicate_factory(self):
        batch,banks,lease,model,owners,results = self.stopped()
        barrier = threading.Barrier(3); winners = []; errors = []
        def issue():
            barrier.wait()
            try: winners.append(owners[0].terminal_slot())
            except BaseException as exc: errors.append(exc)
        threads = [threading.Thread(target=issue) for _ in range(2)]
        for thread in threads: thread.start()
        barrier.wait()
        for thread in threads: thread.join(20); self.assertFalse(thread.is_alive())
        self.assertEqual(len(winners),1); self.assertEqual(len(errors),1)
        self.assertIsInstance(errors[0],t.TerminalAlreadyReserved); winners[0].verify()
        with self.assertRaises(t.TerminalAlreadyReserved): owners[0].terminal_slot()
        winners[0].reserve(batch._sha,0)
        with self.assertRaises(t.TerminalAlreadyReserved): winners[0].reserve(batch._sha,0)
        with self.assertRaises(c.AlreadyReserved): owners[0].close()
        owned = t.make_terminal_return(winners[0],batch._sha,0); readback = owned.clone()
        with self.assertRaises(t.TerminalHeld): readback.score
        winners[0].validate_consumption(batch._sha,0); winners[0].consume(batch._sha,0)
        self.assertEqual(readback.trace,results[0]['trace'])

    def test_exact_core_class_constructor_receiver_and_trace_mutation_rejected(self):
        batch,banks,lease,model,owners,results = self.stopped()
        for obj,name,value in ((c,'JointAttempt',type('Fake',(),{})),
                (c.JointAttempt,'_verify',lambda self:None),
                (t.TerminalSlot,'__init__',lambda self,*a,**k:None),
                (t,'_construct_slot',lambda owner:None)):
            with self.subTest(name=name),patch.object(obj,name,value):
                with self.assertRaises(ValueError): t.make_terminal_slot(owners[0])
        slot = owners[0].terminal_slot()
        with patch.object(slot,'verify',lambda:None):
            with self.assertRaises(ValueError): t.TerminalSlot.verify(slot)
        owners[0]._result['trace']['status'] = 'complete'
        with self.assertRaises(ValueError): slot.verify()

    def test_terminal_owner_reference_replay_preserves_stopped_score(self):
        batch,banks,lease,model,owners,results = self.stopped()
        actor = c.execute_lanes(batch,tuple(owner.terminal_slot() for owner in owners),limits=self.limits)
        reference = frozen_reference(model)
        refbanks = tuple(MemoryBank(tuple(value.detach().clone() for value in bank.hidden_states),bank.attention_mask.clone(),
            role='reference',component_sha256=digest('independent frozen reference'),context_sha256=bank.context_sha256,
            source_sha256=bank.source_sha256) for bank in banks)
        refbatch,_,reflease = self.batch(banks=refbanks,role='reference')
        refs = tuple(self.owner(refbatch,refbanks,reference,i,replay=result) for i,result in enumerate(results))
        replayed = self.after_s(refbatch,refs)
        outputs = c.execute_lanes(refbatch,tuple(owner.terminal_slot() for owner in refs),limits=self.limits)
        for actual,own,saved in zip(actor,outputs,results):
            self.assertEqual(actual.trace,own.trace); self.assertEqual(own.trace,saved['trace'])
            torch.testing.assert_close(actual.score.detach(),own.score,atol=1e-12,rtol=1e-12)
            self.assertFalse(own.score.requires_grad)
        lease.finish(); reflease.finish()

    def test_terminal_output_mutation_is_detected_and_not_reclassified(self):
        batch,banks,lease,model,owners,results = self.stopped()
        output = c.execute_lanes(batch,tuple(owner.terminal_slot() for owner in owners),limits=self.limits)
        output[0].score.data.add_(1)
        with self.assertRaisesRegex(ValueError,'score|changed'): output[0].snapshot()
