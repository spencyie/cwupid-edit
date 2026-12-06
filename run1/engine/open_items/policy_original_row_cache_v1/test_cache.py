"""Synthetic original-action metadata only; no neural/render/training work."""
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from action_units_v2 import canonical, digest
from policy_original_batch_plan_v1 import index_manifest, plan_first_pass
from . import CacheLimits, RowCacheHeld, build_row_cache, open_row_cache
from . import cache


class RowCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.source = self.root/'originals.jsonl.gz'; self.target = self.root/'cache'
        self.limits = CacheLimits(max_compressed_bytes=2**20, max_expanded_bytes=2**20, max_row_bytes=2**16,
            max_records=100, max_index_bytes=2**20, max_metadata_bytes=2**16, max_cache_bytes=3*2**20,
            max_record_metadata_bytes=2**20, sqlite_cache_bytes=2**16, max_batch_records=4,
            max_batch_bytes=2**16, max_requests=100, max_total_read_bytes=2**20, max_full_scan_bytes=8*2**20,
            deadline_unix=int(time.time())+120)

    def row(self, number, *, value=.25):
        pair = 'pair'+str(number); family = 'family'+str(number%3)
        calls = [{'op': 'mask', 'params': {'name': 'an exact name', 'spec': {'kind': 'brush',
            'dabs': [{'point': [0.2, 0.3], 'radius': 0.1, 'erase': False}]}}},
            {'op': 'exposure', 'params': {'target': 'an exact name', 'Exposure2012': value}}]
        return {'pair_id': pair, 'family_id': family, 'split': 'train', 'source_record_sha256': digest(['record', number]),
            'training_admitted': number%2 == 0, 'original_program': {'pair_id': pair, 'family_id': family,
                'split': 'train', 'calls': calls, 'program_sha256': digest(calls), 'original_provenance': {
                    'label_semantics': 'original_human_edits', 'conversion_status': 'complete',
                    'optimization_performed': False, 'target_pixels_used_for_action_selection': False}}}

    def plan(self, number=7, *, path=None, value=.25):
        path = path or self.source; rows = [self.row(i, value=value) for i in range(number)]
        with gzip.open(path, 'wb') as stream:
            for index, row in enumerate(rows):
                stream.write((json.dumps(row, separators=(',', ':') if index%2 else (', ', ': '))+'\n').encode())
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        index = index_manifest(path, sha, max_compressed_bytes=2**20, max_expanded_bytes=2**20, max_row_bytes=2**16, max_records=100)
        return plan_first_pass(index, seed='exact-random-access', physical_batch=2, accumulated_batch=4), rows

    def build(self, *, number=7, limits=None):
        plan, rows = self.plan(number); receipt = build_row_cache(plan.index, self.target, limits=limits or self.limits)
        return plan, rows, receipt

    def lease(self, plan, *, limits=None):
        value = open_row_cache(self.target, plan, limits=limits or self.limits); self.addCleanup(value.abort); return value

    def change(self, path, transform):
        path.chmod(0o644); before = path.read_bytes(); path.write_bytes(transform(before))

    def drain(self, lease):
        rows = []; receipts = []
        while True:
            batch = lease.next_batch()
            if batch is None: break
            original, receipt = batch.readback(); rows.extend(original); receipts.append(receipt)
        return rows, receipts, lease.finish()

    def test_exact_raw_source_bytes_and_original_masks_types_omissions_are_preserved(self):
        plan, originals, built = self.build()
        with gzip.open(self.source, 'rb') as stream: self.assertEqual(stream.read(), (self.target/'rows.bin').read_bytes())
        rows, receipts, final = self.drain(self.lease(plan))
        self.assertEqual([digest(row) for row in rows], [plan.index.records[index].row_sha256 for index in plan.order])
        self.assertEqual([row['pair_id'] for row in rows], [plan.index.records[index].pair_id for index in plan.order])
        self.assertEqual([len(receipt['pair_ids']) for receipt in receipts], [2, 2, 2, 1])
        self.assertEqual(rows[0]['original_program']['calls'][0]['params']['name'], 'an exact name')
        self.assertEqual(final['records'], 7); self.assertEqual(final['padding_records'], 0); self.assertEqual(final['dropped_records'], 0)
        self.assertFalse(final['training_admitted']); self.assertFalse(final['training_started'])
        self.assertEqual(final['bytes_read'], built['expanded_bytes'])

    def test_steady_state_does_not_repeat_full_planner_or_cache_validation(self):
        plan, _, _ = self.build(number=17); lease = self.lease(plan)
        self.assertEqual(lease._full_checks, 1); initial_scan = lease._scan_bytes
        rows = []
        while (batch := lease.next_batch()) is not None:
            values, receipt = batch.readback(); rows.extend(values)
            self.assertEqual(receipt['full_validation_passes_so_far'], 1); self.assertEqual(lease._scan_bytes, initial_scan)
        final = lease.finish(); self.assertEqual(final['full_validation_passes'], 2)
        self.assertEqual(len(rows), 17); self.assertEqual(final['owned_full_scan_bytes'], 2*initial_scan)

    def test_true_source_admission_flags_never_release_training(self):
        plan, _, _ = self.build(); _, receipts, final = self.drain(self.lease(plan))
        self.assertEqual(sum(sum(receipt['source_admission_flags']) for receipt in receipts), 4)
        self.assertTrue(all(receipt['training_admitted'] is False and receipt['lease_finalized'] is False for receipt in receipts))
        self.assertFalse(final['training_admitted'])

    def test_no_silent_unread_batch_drop_or_early_complete_pass(self):
        plan, _, _ = self.build(); lease = self.lease(plan); first = lease.next_batch()
        with self.assertRaises(RowCacheHeld): lease.next_batch()
        lease = self.lease(plan)
        with self.assertRaises(RowCacheHeld): lease.finish()
        lease = self.lease(plan); pending = lease.next_batch()
        with self.assertRaises(RowCacheHeld): lease.finish()
        lease = self.lease(plan); batch = lease.next_batch(); batch.readback()
        with self.assertRaises(RowCacheHeld): batch.readback()

    def test_wrong_manifest_plan_reordered_or_dropped_source_index_holds(self):
        plan, _, _ = self.build(); other, _ = self.plan(path=self.root/'other.jsonl.gz', value=.5)
        with self.assertRaises(RowCacheHeld): self.lease(other)
        for changed in (replace(plan, order=plan.order[::-1]), replace(plan, order=plan.order[:-1]),
                replace(plan, index=replace(plan.index, records=plan.index.records[:-1]))):
            with self.assertRaises(RowCacheHeld): self.lease(changed)

    def test_partial_cache_never_has_a_valid_completion_marker_and_is_not_overwritten(self):
        plan, _ = self.plan(); before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        with self.assertRaises(RowCacheHeld): build_row_cache(plan.index, self.target, limits=replace(self.limits, max_row_bytes=10))
        self.assertFalse((self.target/'CACHE.json').exists())
        with self.assertRaises(RowCacheHeld): self.lease(plan)
        with self.assertRaises(RowCacheHeld): build_row_cache(plan.index, self.target, limits=self.limits)
        self.assertEqual(before, hashlib.sha256(self.source.read_bytes()).hexdigest())

    def test_existing_complete_destination_is_preserved_exactly(self):
        plan, _, _ = self.build(); paths = sorted(self.target.iterdir()); before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        with self.assertRaises(RowCacheHeld): build_row_cache(plan.index, self.target, limits=self.limits)
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

    def test_source_blob_index_or_completion_corruption_fails_entry(self):
        for name in ('rows.bin', 'offsets.sqlite', 'CACHE.json'):
            with self.subTest(name=name):
                plan, _ = self.plan(); target = self.root/name.replace('.', '_'); build_row_cache(plan.index, target, limits=self.limits)
                path = target/name; self.change(path, lambda raw: bytes([raw[0]^1])+raw[1:])
                with self.assertRaises(RowCacheHeld): open_row_cache(target, plan, limits=self.limits)
        plan, _, _ = self.build(); self.source.write_bytes(self.source.read_bytes()+b'changed')
        with self.assertRaises(RowCacheHeld): self.lease(plan)

    def test_per_request_stat_and_exact_requested_row_hash_detect_in_lease_corruption(self):
        plan, _, _ = self.build(); lease = self.lease(plan)
        self.change(self.target/'rows.bin', lambda raw: raw[:-1]+b' ')
        with self.assertRaises(RowCacheHeld): lease.next_batch()

    def test_private_immutable_record_order_receiver_and_progress_rebinding_is_held(self):
        plan, _, _ = self.build()
        for attribute, value in (('_order', tuple(reversed(plan.order))), ('_records', ()), ('_cursor', 1), ('_read_bytes', 1)):
            lease = self.lease(plan); setattr(lease, attribute, value)
            with self.subTest(attribute=attribute), self.assertRaises(RowCacheHeld): lease.next_batch()
        lease = self.lease(plan)
        with self.assertRaises(TypeError): lease._records[0][1] = 'rebound'
        lease.abort()

    def test_original_mutable_plan_drift_is_caught_before_final_publication(self):
        plan, _, _ = self.build(); lease = self.lease(plan)
        while (batch := lease.next_batch()) is not None: batch.readback()
        object.__setattr__(plan, 'order', plan.order[::-1])
        with self.assertRaises(ValueError): lease.finish()

    def test_closed_function_rebinding_holds_without_invoking_new_callback(self):
        plan, _, _ = self.build(); lease = self.lease(plan); called = []
        with patch.object(cache, '_code', lambda: called.append(1) or {}):
            with self.assertRaises(RowCacheHeld): lease.next_batch()
        self.assertEqual(called, [])

    def test_build_and_lease_bounds_hold_whole_population_not_trimmed_rows(self):
        plan, _ = self.plan()
        for name, value in [('max_records', 2), ('max_compressed_bytes', 1), ('max_expanded_bytes', 1),
                ('max_index_bytes', 1), ('max_metadata_bytes', 1), ('max_cache_bytes', 1),
                ('max_record_metadata_bytes', 1), ('max_full_scan_bytes', 1)]:
            target = self.root/name
            with self.subTest(name=name), self.assertRaises(RowCacheHeld): build_row_cache(plan.index, target, limits=replace(self.limits, **{name: value}))
            self.assertFalse((target/'CACHE.json').exists())
        build_row_cache(plan.index, self.target, limits=self.limits)
        for name, value in [('max_batch_records', 1), ('max_batch_bytes', 1), ('max_requests', 1),
                ('max_total_read_bytes', 1), ('max_record_metadata_bytes', 1), ('max_full_scan_bytes', 1)]:
            with self.subTest(name=name), self.assertRaises(RowCacheHeld): self.lease(plan, limits=replace(self.limits, **{name: value}))

    def test_corrupted_row_result_cannot_be_read_back_or_allow_final_receipt(self):
        plan, _, _ = self.build(); lease = self.lease(plan); batch = lease.next_batch()
        batch._receipt['pair_ids'].reverse()
        with self.assertRaises(RowCacheHeld): batch.readback()
        with self.assertRaises(RowCacheHeld): lease.finish()

    def test_literal_deadline_bounds_and_expired_open_or_read_hold(self):
        plan, _, _ = self.build()
        for value in (True, 0, -1, 1.5):
            with self.assertRaises(RowCacheHeld): replace(self.limits, max_requests=value).checked()
        with self.assertRaises(RowCacheHeld): self.lease(plan, limits=replace(self.limits, deadline_unix=int(time.time())-1))
        lease = self.lease(plan)
        with patch.object(cache.time, 'time', return_value=self.limits.deadline_unix):
            with self.assertRaises(RowCacheHeld): lease.next_batch()

    def test_direct_fake_cache_lease_or_result_construction_is_rejected(self):
        plan, _, _ = self.build()
        with self.assertRaises(RowCacheHeld): cache.CacheLease(self.target, plan, self.limits)
        with self.assertRaises(RowCacheHeld): cache.CachedRows((), {'complete': True}, None)

    def test_tiny_SQLite_budget_does_not_allocate_a_schema_and_scan_cap_precedes_hashing(self):
        plan, _ = self.plan(); target = self.root/'tiny_index'
        with self.assertRaises(RowCacheHeld): build_row_cache(plan.index, target, limits=replace(self.limits, max_index_bytes=1))
        self.assertLessEqual((target/'offsets.sqlite').stat().st_size, 1)
        target = self.root/'tiny_scan'
        with self.assertRaises(RowCacheHeld): build_row_cache(plan.index, target, limits=replace(self.limits, max_full_scan_bytes=1))
        self.assertFalse(target.exists())

    def test_limits_instance_callback_is_never_invoked_to_self_certify(self):
        plan, _ = self.plan(); called = []; limits = replace(self.limits, max_requests=0)
        object.__setattr__(limits, 'checked', lambda: called.append(1) or limits)
        with self.assertRaises(RowCacheHeld): build_row_cache(plan.index, self.target, limits=limits)
        self.assertEqual(called, [])

    def test_invalid_plan_shapes_hold_before_division_or_owned_order_allocation(self):
        plan, _, _ = self.build()
        for changed in (replace(plan, physical_batch=0), replace(plan, physical_batch=True),
                replace(plan, accumulated_batch=3), replace(plan, order=list(plan.order))):
            with self.assertRaises(RowCacheHeld): self.lease(changed)

    def test_empty_dataclass_index_cannot_self_certify_an_original_population(self):
        plan, _ = self.plan()
        with self.assertRaises(RowCacheHeld): build_row_cache(replace(plan.index, records=()), self.target, limits=self.limits)
        self.assertFalse(self.target.exists())


if __name__ == '__main__': unittest.main()
