"""Pinned actual processor and explicitly metered mathematical RGB; no weights."""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from action_units_v2 import digest
from policy_context_v2 import test_context as original
from policy_context_candidate_v1 import test_context as fixtures
from policy_render_meter_v1 import metered_renderer
from policy_tools_v4 import payload
from . import CompactQwen35Context, CompactPreparedContext, ContextOverflow
from . import context as implementation


class CompactContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.CandidateContextTests.setUpClass.__func__(cls)
        cls.provider = CompactQwen35Context(cls.pin,cls.pin_sha,state_limits=cls.state_limits,**cls.options)

    def setUp(self):
        fixtures.CandidateContextTests.setUp(self)
        meter_directory = Path(self.temp.name)
        if os.environ.get('POLICY_COMPACT_TEST_EVIDENCE'):
            meter_directory = Path(os.environ['POLICY_COMPACT_TEST_EVIDENCE'])/self._testMethodName
            meter_directory.mkdir(parents=True,exist_ok=False)
        self.renderer,self.meter = metered_renderer(meter_directory/'renders.sqlite',self.renderer.F,
            run_id='compact-context-functional-fixture',max_calls=8,deadline_unix=int(time.time())+300,
            create=True,look_catalog={})
        self.addCleanup(self.meter.close)

    def episode(self,**kw):
        return original.ContextTests.episode(self,**kw)

    def program(self):
        return original.ContextTests.program(self)

    def initial(self,episode):
        return original.ContextTests.initial(self,episode)

    def assessment(self,episode,initial):
        return fixtures.CandidateContextTests.assessment(self,episode,initial)

    def repair(self,*,dense=False):
        episode=self.episode();ticket=episode.reserve_attempt()
        if dense:
            calls=[{'op':'mask','params':{'name':'dense','spec':{'kind':'brush','dabs':[
                {'point':[i/128.,.5],'radius':.1,'hardness':0.,'opacity':.5,'erase':False} for i in range(64)]}}},
                {'op':'exposure','params':{'Exposure2012':0.,'target':'dense'}}]
            first=episode.execute_reserved(ticket,payload(calls))
        else:
            first=episode.execute_reserved(ticket,self.program())
        self.assertEqual(first['status'],'valid')
        ticket=episode.reserve_attempt(repair_trigger=self.assessment(episode,first))
        return episode,first,ticket

    def test_initial_native_input_ids_match_unchanged_provider_and_are_consumed_once(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        old=self.legacy.prepare(episode,self.request,role='editor',ticket=ticket)
        new=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        self.assertIs(type(new),CompactPreparedContext)
        self.assertEqual(new.receipt['state_view_receipt']['mode'],'native_json')
        self.assertEqual(new.receipt['tensor_bindings'],old.receipt['tensor_bindings'])
        self.assertTrue(new.receipt['development_context_enabled'])
        new.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))
        with self.assertRaises(ValueError):
            new.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))

    def test_dense_actual_candidates_select_minimum_and_preserve_complete_native_body(self):
        episode,first,ticket=self.repair(dense=True)
        old=self.candidate.prepare(episode,self.request,role='editor',ticket=ticket)
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        receipt=packet.receipt
        # Compact/decimal bodies can be identical when this mask has no
        # profitable float column. Byte-identical alternatives share one
        # actual processor measurement; all five modes still participate.
        self.assertGreaterEqual(receipt['actual_processor_measurements_count'],3)
        self.assertLessEqual(receipt['actual_processor_measurements_count'],5)
        self.assertEqual(len([c for c in receipt['state_view_receipt']['candidate_input_tokens'].values()
                              if c is not None]),5)
        self.assertTrue(receipt['all_candidate_image_tensor_bindings_equal'])
        self.assertEqual(receipt['input_tokens'],min(c for c in receipt['state_view_receipt']['candidate_input_tokens'].values() if c is not None))
        self.assertLessEqual(receipt['input_tokens'],old.receipt['input_tokens'])
        self.assertEqual(packet.native_body,old.native_body)
        self.assertEqual(packet.native_body['applied_state']['calls'],first['calls'])
        inputs=packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))
        self.assertEqual(inputs['input_ids'].shape[1],receipt['input_tokens'])
        self.assertEqual(self.meter.snapshot()['used_calls'],1)

    def test_reference_repeats_actual_preparation_with_equal_conditioning_and_disjoint_storage(self):
        episode,_,ticket=self.repair();ref_id=digest('own compact reference')
        a=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        b=self.provider.prepare(episode,self.request,role='reference',ticket=ticket,reference_identity_sha256=ref_id)
        self.assertEqual(a.receipt['conditioning_sha256'],b.receipt['conditioning_sha256'])
        aa=a.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))
        bb=b.reference_backbone_inputs(episode,component_identity_sha256=ref_id)
        self.assertEqual(a.receipt['tensor_bindings'],b.receipt['tensor_bindings'])
        for name in ('input_ids','pixel_values','image_grid_thw'):
            self.assertNotEqual(aa[name].untyped_storage().data_ptr(),bb[name].untyped_storage().data_ptr())

    def test_assessment_uses_own_component_and_generation_reserve(self):
        episode=self.episode();self.initial(episode)
        packet=self.provider.prepare(episode,self.request,role='assessor')
        self.assertEqual(packet.receipt['reserved_generation_tokens'],512)
        self.assertEqual(len(packet.receipt['observations']),2)
        values=packet.assessment_inputs(episode,component_identity_sha256=digest('synthetic assessor'))
        self.assertTrue(values['use_cache']);self.assertFalse(values['do_sample'])

    def test_external_actual_count_view_and_receipt_tampering_are_held(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        for field in ('counts','view','receipt'):
            packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
            if field=='counts':
                packet._measured_counts[next(iter(packet._measured_counts))]+=1
            elif field=='view':
                packet._state_view['receipt']['mode']='different'
            else:
                packet._receipt['actual_processor_measurements_count']=-1
            with self.assertRaises(ValueError):
                packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))

    def test_winning_tensor_tamper_and_journal_advance_hold_consumption(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        packet._batch['input_ids'][0,0]+=1
        with self.assertRaises(ValueError):
            packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        episode.execute_reserved(ticket,self.program())
        with self.assertRaises(ValueError):
            packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))

    def test_overflow_uses_actual_winning_count_and_never_truncates(self):
        provider=CompactQwen35Context(self.pin,self.pin_sha,state_limits=self.state_limits,
                                      **{**self.options,'context_limit':1})
        episode=self.episode();ticket=episode.reserve_attempt()
        with self.assertRaises(ContextOverflow) as caught:
            provider.prepare(episode,self.request,role='editor',ticket=ticket)
        r=caught.exception.receipt
        self.assertEqual(r['input_tokens'],min(c for c in r['state_view_receipt']['candidate_input_tokens'].values() if c is not None))
        self.assertFalse(r['messages_truncated']);self.assertFalse(r['observations_dropped'])

    def test_concurrent_consumption_has_one_winner(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        def consume():
            try:
                packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'));return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(lambda _:consume(),range(2))).count(True),1)

    def test_missing_candidate_measurement_or_changed_code_cannot_restore(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        with patch.object(implementation,'_code',return_value={}):
            with self.assertRaises(ValueError):
                packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))

    def test_invalid_initial_preserves_real_error_and_one_observation(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        first=episode.execute_reserved(ticket,{'calls':'bad'})
        ticket=episode.reserve_attempt()
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        self.assertEqual(packet.native_body['policy_invalid_initial']['reason'],first['reason'])
        self.assertNotIn('applied_state',packet.native_body)
        self.assertEqual(len(packet.receipt['observations']),1)

    def test_images_stay_unchanged_and_returned_metadata_has_own_storage(self):
        episode,_,ticket=self.repair()
        before=episode.image('original');current=episode.image('current')
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        view=packet.state_view;view['receipt']['mode']='bad'
        receipt=packet.receipt;receipt['input_tokens']=-1
        native=packet.native_body;native['request']['text']='bad'
        self.assertEqual(packet.native_body['request'],self.request)
        np.testing.assert_array_equal(episode.image('original'),before)
        np.testing.assert_array_equal(episode.image('current'),current)

    def test_cross_format_pixel_drift_rejects_before_a_prepared_packet(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        original_bindings=implementation._tensors;calls=[]
        def altered(batch):
            values=original_bindings(batch);calls.append(1)
            if len(calls)==2:
                values['pixel_values']['sha256']=digest('changed actual image')
            return values
        with patch.object(implementation,'_tensors',side_effect=altered):
            with self.assertRaises(ValueError):
                self.provider.prepare(episode,self.request,role='editor',ticket=ticket)

    def test_initial_prepare_performs_exact_restore_and_canonical_reselection(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        with patch.object(implementation,'restore_view',wraps=implementation.restore_view) as restored:
            with patch.object(implementation.state_source,'select_view',
                              wraps=implementation.state_source.select_view) as reselected:
                packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        self.assertEqual(restored.call_count,1)
        self.assertEqual(reselected.call_count,1)
        self.assertEqual(packet.native_body['request'],self.request)

    def test_native_cache_mutation_holds_readback_and_consumption(self):
        episode=self.episode();ticket=episode.reserve_attempt()
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        packet._native_body['request']['text']='mutated private native cache'
        with self.assertRaises(ValueError):
            _=packet.native_body
        with self.assertRaises(ValueError):
            packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))
        self.assertFalse(packet._consumed)

    def test_cached_readback_and_single_use_handoff_do_not_run_codec_again(self):
        episode,first,ticket=self.repair(dense=True)
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        blocked=AssertionError('codec expansion or reselection repeated after initial verification')
        with patch.object(implementation,'restore_view',side_effect=blocked):
            with patch.object(implementation,'select_view',side_effect=blocked):
                with patch.object(implementation.state_source,'select_view',side_effect=blocked):
                    with patch.object(implementation.state_source,'_unpack',side_effect=blocked):
                        for _ in range(2):
                            self.assertEqual(packet.native_body['applied_state']['calls'],first['calls'])
                        inputs=packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))
                        self.assertEqual(inputs['input_ids'].shape[1],packet.receipt['input_tokens'])
                        with self.assertRaises(ValueError):
                            packet.backbone_inputs(episode,component_identity_sha256=digest('synthetic editor'))

    def test_cached_native_returns_fresh_nested_copies_and_keeps_limit_guards(self):
        episode,first,ticket=self.repair(dense=True)
        packet=self.provider.prepare(episode,self.request,role='editor',ticket=ticket)
        a=packet.native_body;b=packet.native_body
        self.assertIsNot(a,b)
        self.assertIsNot(a['applied_state']['calls'],b['applied_state']['calls'])
        a['applied_state']['calls'][0]['params']['spec']['dabs'][0]['point'][0]=.987
        a['own_assessment']['text']='changed returned copy'
        self.assertEqual(packet.native_body,b)
        self.assertEqual(packet.native_body['applied_state']['calls'],first['calls'])
        prior=self.provider._state_limits['max_nodes']
        try:
            self.provider._state_limits['max_nodes']=prior+1
            with self.assertRaises(ValueError):
                _=packet.native_body
        finally:
            self.provider._state_limits['max_nodes']=prior


if __name__=='__main__':
    unittest.main()
