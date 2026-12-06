"""Real sampled failure publication under the optional collection identity cache.

Corruption is injected by Python's observer API after normal cached authority
checks, at entry to the new physical boundary. No source function is replaced.
All models/pixels are the inherited declared mathematical unit distribution.
"""
from contextlib import closing
import json
import sqlite3
import sys
import unittest

import torch
from policy_decoder_batch_identity_v1 import DecoderBatchIdentity, BatchIdentityHeld
from policy_joint_continuation_v1.continuation import ContinuationHeld
from policy_replace_v1 import DurableReplacementEpisode
from . import budget as native
from .test_scored_failure import ScoredFailureTests


class FailureCacheBoundaryTests(ScoredFailureTests):
    def completed_events(self):
        with closing(sqlite3.connect(self.directory/'EPISODE.sqlite')) as db:
            return db.execute("SELECT COUNT(*) FROM events WHERE kind='attempt_completed'").fetchone()[0]

    def mutation_boundary(self,ordinal,mutation):
        with self.assertRaises(BatchIdentityHeld):
            with DecoderBatchIdentity(self.actor,max_tensor_bytes=2**24) as scope:
                if ordinal:
                    ticket,first,first_authority,result,reference,ref_authority,replayed=self.stopped_pair()
                    first_authority.commit_scored_failure()
                    self.assertEqual(self.completed_events(),1)
                    # This is the one declared second policy attempt, not a
                    # repeated sample or a replacement for the failed first.
                    self.episode.reserve_attempt(export=True)
                    actor,authority,result=self.run_role('editor',1,21)
                    reference,ref_authority,replayed=self.run_role('reference',1,21,result)
                else:
                    ticket,actor,authority,result,reference,ref_authority,replayed=self.stopped_pair()
                self.assertEqual(result['terminal'],'stopped')
                before=self.meter.snapshot();state=self.episode.snapshot();events=self.completed_events()
                self.assertEqual(before['reserved_calls'],3 if ordinal else 6)
                parameter=next(self.actor.parameters());saved=parameter.detach().clone();version=parameter._version
                source=actor._source.copy();schema_key='unit_cache_boundary_corruption'
                observed=[];durable_entries=[];cached_accepts=[]
                boundary=native.NativeAttemptBudget._failure_publication_checkpoint.__code__
                durable=DurableReplacementEpisode.record_scored_failure.__code__
                tool=next(i for i in range(6) if sys.monitoring.get_tool(i) is None)
                sys.monitoring.use_tool_id(tool,'same-version failure-publication corruption')
                def inject(code,offset):
                    if code is durable:durable_entries.append(True);return
                    observed.append(True)
                    if mutation=='decoder_data':
                        parameter.data.add_(0.01);self.assertEqual(parameter._version,version)
                    elif mutation=='schema_content':actor._schema[schema_key]='changed in place'
                    elif mutation=='source_content':actor._source.flat[0]+=.01
                    else:raise AssertionError(mutation)
                    # Cached checks intentionally defer these complete mutable
                    # bytes. The immediately following full boundary must hold.
                    native.NativeAttemptBudget.verify(authority,actor);cached_accepts.append(True)
                sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,inject)
                sys.monitoring.set_local_events(tool,boundary,sys.monitoring.events.PY_START)
                sys.monitoring.set_local_events(tool,durable,sys.monitoring.events.PY_START)
                try:
                    with self.assertRaises((BatchIdentityHeld,ContinuationHeld)):
                        authority.commit_scored_failure()
                finally:
                    for code in (boundary,durable):sys.monitoring.set_local_events(tool,code,sys.monitoring.events.NO_EVENTS)
                    sys.monitoring.register_callback(tool,sys.monitoring.events.PY_START,None);sys.monitoring.free_tool_id(tool)
                    # Restore only for disposal. Detection has irreversibly held
                    # this authority/scope; no identity refresh or retry occurs.
                    parameter.data.copy_(saved);actor._source[:]=source;actor._schema.pop(schema_key,None)
                self.assertEqual(observed,[True]);self.assertEqual(cached_accepts,[True]);self.assertEqual(durable_entries,[])
                self.assertEqual(self.completed_events(),events);self.assertEqual(self.episode.snapshot(),state)
                self.assertEqual(self.meter.snapshot(),before);self.assertEqual(authority._state,'held')
                self.assertEqual(authority._output,'held')
                (self.directory/'REFUSAL_BEFORE_PUBLICATION.json').write_text(json.dumps({
                    'mutation':mutation,'native_ordinal':ordinal,'same_decoder_version':parameter._version==version,
                    'cached_verification_accepted':cached_accepts,'durable_entries':durable_entries,
                    'attempt_completed_before':events,'attempt_completed_after':self.completed_events(),
                    'meter_before':before,'meter_after':self.meter.snapshot(),'scope_before_exit':scope.receipt()},indent=2)+'\n')
        self.assertTrue(scope.receipt()['closed']);self.assertTrue(scope.receipt()['held'])

    def test_same_version_decoder_mutation_initial_preserves_both_ordinals(self):
        self.mutation_boundary(0,'decoder_data')

    def test_same_version_decoder_mutation_repair_preserves_remaining_ordinal(self):
        self.mutation_boundary(1,'decoder_data')

    def test_mutable_schema_initial_refuses_before_journal_or_charge(self):
        self.mutation_boundary(0,'schema_content')

    def test_mutable_source_repair_refuses_before_journal_or_charge(self):
        self.mutation_boundary(1,'source_content')

    def test_healthy_scoped_stop_and_actual_valid_repair(self):
        with DecoderBatchIdentity(self.actor,max_tensor_bytes=2**24) as scope:
            # Reuse the genuine strict test assertions: one sampled failure,
            # one actual repair from original, independent own reference states.
            self.test_invalid_initial_repair_uses_actual_original_observation()
        receipt=scope.receipt();self.assertTrue(receipt['closed']);self.assertFalse(receipt['held'])
        self.assertGreaterEqual(receipt['full_byte_checks'],3)
        self.assertGreater(receipt['full_attempt_checks'],0)
        self.assertGreater(receipt['cached_attempt_hits'],0)
        (self.directory/'HEALTHY_SCOPE.json').write_text(json.dumps(receipt,indent=2)+'\n')


def load_tests(loader,tests,pattern):
    return unittest.TestSuite(FailureCacheBoundaryTests(name) for name in FailureCacheBoundaryTests.__dict__ if name.startswith('test_'))


if __name__=='__main__':unittest.main()
