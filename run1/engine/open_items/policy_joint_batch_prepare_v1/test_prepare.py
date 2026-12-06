"""Tiny mathematical CPU backbone states and synthetic original metadata only."""
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from action_units_v2 import digest
from policy_decoder_v1 import QueryKey, PrefixDecision, MemoryBank, SharedDecoder, frozen_reference
from policy_decoder_v1.test_core import config
from policy_original_batch_plan_v1 import index_manifest, plan_first_pass
from . import BatchPrepareHeld, PreparationLimits, StageWork, load_physical_batch, prepare_stage_batch
from . import prepare


class BatchPreparationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'originals.jsonl.gz'
        self.limits = PreparationLimits(max_manifest_bytes=2**20, max_scan_bytes=2**20, max_row_bytes=2**16,
            max_batch_records=8, max_batch_json_bytes=2**20, max_program_calls=100, max_groups=7,
            max_queries_per_record=8, max_total_queries=32, max_prefix_events=32, max_prefix_json_bytes=2**16,
            max_input_tensor_bytes=2**20, max_packed_tensor_bytes=2**20, max_output_tensor_bytes=2**20,
            max_decoder_tensor_bytes=2**22, deadline_unix=int(time.time())+180)
        self.cfg = config()

    def row(self, i, *, admitted=False, value=.1):
        calls = [{'op': 'mask', 'params': {'name': 'literal original', 'spec': {'kind': 'brush',
            'dabs': [{'point': [.2, .3], 'radius': 0.25, 'erase': False}]}}},
            {'op': 'exposure', 'params': {'target': 'literal original', 'Exposure2012': value}}]
        pair = 'pair'+str(i); family = 'family'+str(i%3)
        return {'pair_id': pair, 'family_id': family, 'split': 'train', 'source_record_sha256': digest(['record', i]),
            'training_admitted': admitted, 'original_program': {'pair_id': pair, 'family_id': family, 'split': 'train',
                'calls': calls, 'program_sha256': digest(calls), 'original_provenance': {'label_semantics': 'original_human_edits',
                'conversion_status': 'complete', 'optimization_performed': False, 'target_pixels_used_for_action_selection': False}}}

    def batch(self, n=3, *, rows=None, ordinal=0, physical=3, limits=None):
        rows = rows if rows is not None else [self.row(i) for i in range(n)]
        with gzip.open(self.path, 'wt') as stream:
            for row in rows: stream.write(json.dumps(row)+'\n')
        index = index_manifest(self.path, hashlib.sha256(self.path.read_bytes()).hexdigest(), max_compressed_bytes=2**20,
            max_expanded_bytes=2**20, max_row_bytes=2**16, max_records=100)
        plan = plan_first_pass(index, seed='bounded-stage-preparation', physical_batch=physical, accumulated_batch=physical)
        return load_physical_batch(plan, ordinal, limits=limits or self.limits), plan

    def model(self):
        with torch.random.fork_rng():
            torch.manual_seed(771); return SharedDecoder(self.cfg).double().eval()

    def bank(self, index, *, tokens=None, role='editor', grad=False):
        tokens = (3, 6, 4)[index%3] if tokens is None else tokens
        with torch.random.fork_rng():
            torch.manual_seed(881+index)
            states = tuple(torch.randn((1, tokens, 12), dtype=torch.float64, requires_grad=grad) for _ in range(3))
        mask = torch.ones((1, tokens), dtype=torch.bool)
        if tokens > 2: mask[0, 1] = False
        return MemoryBank(states, mask, role=role, component_sha256=digest(['tiny own component', role]),
            context_sha256=digest(['independent context', index]), source_sha256=digest(['original source', index]))

    def works(self, batch, *, mixed=False, grad=False, role='editor'):
        result = []
        for index, record in enumerate(batch._records):
            stage = 'G' if mixed and index != 1 else 'S'
            queries = ((QueryKey('geometry', 'mask', 0, record_index=index),) if stage == 'G' else
                () if index == 1 else (QueryKey('presence', 'exposure', -1), QueryKey('kind', 'mask', 0)))
            prefixes = (PrefixDecision('S', QueryKey('kind', 'mask', 0), 'linear' if index == 0 else 'radial'),) if stage == 'G' else ()
            bank = self.bank(index, grad=grad, role=role)
            result.append(StageWork(record.pair_id, record.program_sha256, stage, queries, prefixes, bank,
                expected_source_sha256=bank.source_sha256[0], expected_context_sha256=bank.context_sha256))
        return tuple(result)

    def packed(self, batch, works, **kwargs):
        return prepare_stage_batch(batch, works, self.cfg, limits=kwargs.get('limits', self.limits))

    def assert_rows(self, first, second):
        self.assertEqual([len(row) for row in first], [len(row) for row in second])
        for left, right in zip(first, second):
            for x, y in zip(left, right): torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)

    def test_selected_whole_original_rows_follow_planner_and_final_partial_batch(self):
        rows = [self.row(i) for i in range(7)]; batch, plan = self.batch(rows=rows, ordinal=2)
        self.assertEqual(batch.pair_ids, tuple(plan.index.records[i].pair_id for i in plan.order[6:]))
        self.assertEqual(len(batch.rows), 1); self.assertEqual(digest(batch.rows[0]), plan.index.records[plan.order[6]].row_sha256)
        self.assertEqual(batch.rows[0]['original_program']['calls'][0]['params']['name'], 'literal original')
        self.assertEqual(batch.receipt()['padding_records'], 0)
        self.assertEqual(batch.receipt()['loader_scan']['rows_scanned'], plan.index.records[plan.order[6]].line)
        self.assertGreater(batch.receipt()['loader_scan']['expanded_bytes_scanned'], 0)
        copy_rows = batch.rows; copy_rows[0]['original_program']['calls'].clear(); self.assertTrue(batch.rows[0]['original_program']['calls'])

    def test_source_admission_flags_remain_literal_without_releasing_training(self):
        batch, _ = self.batch(rows=[self.row(i, admitted=i == 1) for i in range(3)])
        receipt = self.packed(batch, self.works(batch)).receipt()
        self.assertEqual(sum(receipt['source_admission_flags']), 1)
        self.assertFalse(receipt['training_admitted']); self.assertFalse(receipt['training_started'])
        self.assertEqual(receipt['dropped_records'], 0)

    def test_scanning_row_json_call_and_batch_bounds_hold_without_partial_result(self):
        for name, value in [('max_scan_bytes', 1), ('max_row_bytes', 10), ('max_batch_json_bytes', 10),
                ('max_program_calls', 1), ('max_batch_records', 2), ('max_manifest_bytes', 1)]:
            with self.subTest(name=name), self.assertRaises(ValueError): self.batch(limits=replace(self.limits, **{name: value}))
        batch, plan = self.batch()
        for ordinal in (-1, True, 2):
            with self.assertRaises(ValueError): load_physical_batch(plan, ordinal, limits=self.limits)
        self.path.write_bytes(self.path.read_bytes()+b'drift')
        with self.assertRaises(ValueError): batch.receipt()

    def test_record_order_and_whole_program_identity_cannot_be_replaced(self):
        batch, _ = self.batch(); works = self.works(batch)
        for changed in (works[::-1], (replace(works[0], original_program_sha256=digest([])), *works[1:]), works[:-1]):
            with self.assertRaises(ValueError): self.packed(batch, tuple(changed))

    def test_any_held_invalid_or_stopped_record_holds_all_work_without_dropping_it(self):
        batch, _ = self.batch(); works = self.works(batch)
        for status in ('held', 'invalid', 'stopped'):
            changed = (*works[:1], replace(works[1], status=status, reason='explicit synthetic hold', memory=None), works[2])
            prepared = self.packed(batch, changed); receipt = prepared.receipt()
            self.assertEqual(receipt['stage_status'], 'held'); self.assertEqual(receipt['counts']['groups'], 0)
            self.assertEqual(receipt['pair_ids'], list(batch.pair_ids)); self.assertEqual(receipt['dropped_records'], 0)
            with self.assertRaises(ValueError): prepared.execute(self.model())

    def test_actual_ragged_shared_decoder_matches_independent_single_rows(self):
        batch, _ = self.batch(); works = self.works(batch); decoder = self.model(); prepared = self.packed(batch, works)
        packed_bank = prepared._groups[0]['bank']
        self.assertEqual(tuple(packed_bank.attention_mask.shape), (3, 6))
        for index, work in enumerate(works):
            tokens = work.memory.hidden_states[0].shape[1]
            self.assertTrue(torch.equal(packed_bank.attention_mask[index, :tokens], work.memory.attention_mask[0]))
            self.assertFalse(bool(packed_bank.attention_mask[index, tokens:].any()))
            self.assertEqual(packed_bank.source_sha256[index], work.memory.source_sha256[0])
        result = prepared.execute(decoder); rows, receipt = result.readback()
        singles = tuple(decoder(work.stage, (work.queries,), work.memory, prefixes=(work.prefixes,))[0] for work in works)
        self.assert_rows(rows, singles); self.assertEqual(rows[1], ()); self.assertEqual(receipt['decoder_calls'], 1)
        self.assertEqual(receipt['pair_ids'], list(batch.pair_ids)); self.assertEqual(receipt['counts']['queries'], 4)

    def test_actual_fifteen_operation_joint_configuration_uses_existing_batch_interface(self):
        from policy_joint_editor_v1 import joint_config
        schema_path = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646/inputs/v9_tool_contract.json')
        schema = json.loads(schema_path.read_text())['model_tool']['input_schema']
        self.cfg = joint_config(schema, memory_width=12, memory_layers=(0, 2), width=8, layers=1,
            attention_heads=2, feedforward_width=16)
        limits = replace(self.limits, max_batch_json_bytes=2**24, max_output_tensor_bytes=2**24, max_decoder_tensor_bytes=2**25)
        batch, _ = self.batch(limits=limits); works = self.works(batch)
        works = tuple(replace(work, queries=(QueryKey('exposure_presence', 'exposure', -1),
            QueryKey('mask_count', 'mask', 0)) if index != 1 else ()) for index, work in enumerate(works))
        decoder = self.model(); rows, receipt = self.packed(batch, works, limits=limits).execute(decoder).readback()
        singles = tuple(decoder('S', (work.queries,), work.memory, prefixes=((),))[0] for work in works)
        self.assert_rows(rows, singles); self.assertEqual(receipt['decoder_calls'], 1)
        self.assertEqual(len(decoder.config.operations), 16)  # Fifteen numerical families plus masks.

    def test_different_ready_stages_group_then_scatter_in_original_record_order(self):
        batch, _ = self.batch(); works = self.works(batch, mixed=True); decoder = self.model()
        prepared = self.packed(batch, works); before = prepared.receipt()
        self.assertEqual([g['stage'] for g in before['groups']], ['G', 'S'])
        self.assertEqual([g['original_row_indices'] for g in before['groups']], [[0, 2], [1]])
        rows, receipt = prepared.execute(decoder).readback()
        singles = tuple(decoder(work.stage, (work.queries,), work.memory, prefixes=(work.prefixes,))[0] for work in works)
        self.assert_rows(rows, singles); self.assertEqual(receipt['decoder_calls'], 1)  # Empty S row needs no pass.
        self.assertEqual(receipt['event_paths'], [[q.event_path(work.stage) for q in work.queries] for work in works])

    def test_true_tree_stage_ready_row_keeps_its_own_earlier_literal_prefix(self):
        batch, _ = self.batch(); works = self.works(batch, mixed=True); decoder = self.model()
        tree = replace(works[1], stage='T1', queries=(QueryKey('kind', 'mask', 0, tree_path=(0,)),),
            prefixes=(PrefixDecision('S', QueryKey('kind', 'mask', 0), 'combine'),))
        works = (works[0], tree, works[2]); rows, receipt = self.packed(batch, works).execute(decoder).readback()
        singles = tuple(decoder(work.stage, (work.queries,), work.memory, prefixes=(work.prefixes,))[0] for work in works)
        self.assert_rows(rows, singles); self.assertEqual(receipt['decoder_calls'], 2)
        self.assertEqual([group['stage'] for group in receipt['groups']], ['G', 'T1'])

    def test_no_cross_record_attention_or_context_replacement(self):
        batch, _ = self.batch(); works = self.works(batch); decoder = self.model()
        left, receipt = self.packed(batch, works).execute(decoder).readback()
        other = self.bank(2)
        with torch.no_grad():
            for tensor in other.hidden_states: tensor.add_(20)
        other = MemoryBank(other.hidden_states, other.attention_mask, role=other.role, component_sha256=other.component_sha256,
            context_sha256=digest('changed independent input context'), source_sha256=other.source_sha256)
        right, changed = self.packed(batch, (*works[:2], replace(works[2], memory=other,
            expected_context_sha256=other.context_sha256))).execute(decoder).readback()
        self.assert_rows(left[:2], right[:2]); self.assertGreater(float((left[2][0]-right[2][0]).abs().max().detach()), 1e-8)
        self.assertNotEqual(receipt['groups'][0]['source_contexts'][2], changed['groups'][0]['source_contexts'][2])

    def test_graph_preserving_owned_padding_has_live_gradients_without_weight_updates(self):
        batch, _ = self.batch(); works = self.works(batch, mixed=True, grad=True); decoder = self.model()
        before = decoder.fingerprint(max_tensor_bytes=2**22); rows, _ = self.packed(batch, works).execute(decoder).readback()
        loss = sum(raw.square().sum() for row in rows for raw in row)
        variables = (decoder.blocks[0].cross_attention.in_proj_weight, works[0].memory.hidden_states[0], works[2].memory.hidden_states[2])
        grads = torch.autograd.grad(loss, variables)
        self.assertTrue(all(bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0 for g in grads))
        self.assertTrue(all(p.grad is None for p in decoder.parameters())); self.assertTrue(all(t.grad is None for w in works for t in w.memory.hidden_states))
        self.assertEqual(before, decoder.fingerprint(max_tensor_bytes=2**22))
        for group in self.packed(batch, works)._groups:
            original = {t.untyped_storage().data_ptr() for work in works for t in work.memory.hidden_states}
            self.assertTrue(all(t.untyped_storage().data_ptr() not in original for t in group['bank'].hidden_states))

    def test_frozen_reference_batches_use_separate_own_storage_and_match_actor(self):
        batch, _ = self.batch(); actor = self.model(); reference = frozen_reference(actor)
        a = self.works(batch); r = self.works(batch, role='reference')
        for left, right in zip(a, r):
            self.assertTrue(set(t.data_ptr() for t in left.memory.hidden_states).isdisjoint(t.data_ptr() for t in right.memory.hidden_states))
        left, _ = self.packed(batch, a).execute(actor).readback(); right, _ = self.packed(batch, r).execute(reference).readback()
        self.assert_rows(left, right); self.assertTrue(all(not raw.requires_grad for row in right for raw in row))
        with self.assertRaises(ValueError): self.packed(batch, r).execute(actor)

    def test_current_teacher_values_never_enter_queries_prefixes_or_backbone_features(self):
        batch, _ = self.batch(); works = self.works(batch); decoder = self.model()
        left, _ = self.packed(batch, works).execute(decoder).readback()
        rows = [self.row(i, value=.9) for i in range(3)]; other, _ = self.batch(rows=rows)
        changed = tuple(replace(work, pair_id=record.pair_id, original_program_sha256=record.program_sha256)
            for work, record in zip(works, other._records))
        right, _ = self.packed(other, changed).execute(decoder).readback(); self.assert_rows(left, right)
        self.assertNotEqual(batch._sha, other._sha)

    def test_current_or_future_prefixes_duplicate_queries_and_V_hold_before_packing(self):
        batch, _ = self.batch(); works = self.works(batch)
        invalid = [replace(works[0], prefixes=(PrefixDecision('S', works[0].queries[0], True),)),
            replace(works[0], queries=(works[0].queries[0], works[0].queries[0])),
            replace(works[0], stage='V', queries=(QueryKey('amount', 'exposure', -1),)),
            replace(works[0], queries=(QueryKey('presence', 'mask', -1),))]
        for work in invalid:
            with self.assertRaises(ValueError): self.packed(batch, (work, *works[1:]))

    def test_complete_query_prefix_input_padded_and_output_bounds_never_trim_rows(self):
        for name, value, mixed in [('max_queries_per_record', 1, False), ('max_total_queries', 1, False),
                ('max_prefix_events', 1, True), ('max_prefix_json_bytes', 1, True),
                ('max_input_tensor_bytes', 1, False), ('max_packed_tensor_bytes', 1, False),
                ('max_output_tensor_bytes', 1, False), ('max_groups', 1, True)]:
            limits = replace(self.limits, **{name: value}); batch, _ = self.batch(limits=limits)
            with self.subTest(name=name), self.assertRaises(ValueError): self.packed(batch, self.works(batch, mixed=mixed), limits=limits)
        batch, _ = self.batch()
        with self.assertRaises(ValueError): self.packed(batch, self.works(batch), limits=replace(self.limits, max_groups=1))

    def test_source_and_work_metadata_drift_hold_before_decoder(self):
        batch, _ = self.batch(); works = self.works(batch); prepared = self.packed(batch, works)
        with patch.object(prepare, '_code', return_value={'changed': 'source'}):
            with self.assertRaises(ValueError): prepared.execute(self.model())
        prepared = self.packed(batch, works); prepared._groups[0]['queries'] = ((), (), ())
        with self.assertRaises(ValueError): prepared.execute(self.model())

    def test_original_and_owned_memory_data_and_mask_mutations_are_detected(self):
        batch, _ = self.batch()
        for where in ('original', 'owned', 'mask'):
            works = self.works(batch); prepared = self.packed(batch, works)
            if where == 'original': works[0].memory.hidden_states[0].data[0, 0, 0] += .1
            elif where == 'owned': prepared._groups[0]['bank'].hidden_states[0].data[0, 0, 0] += .1
            else: prepared._groups[0]['bank'].attention_mask.data[0, 0] = False
            with self.subTest(where=where), self.assertRaises(ValueError): prepared.execute(self.model())

    def test_independently_expected_source_and_context_hashes_catch_accidental_bank_swaps(self):
        batch, _ = self.batch(); works = self.works(batch)
        for changed in (replace(works[0], memory=works[2].memory),
                replace(works[0], expected_source_sha256=digest('wrong source receipt')),
                replace(works[0], expected_context_sha256=digest('wrong context receipt'))):
            with self.assertRaises(ValueError): self.packed(batch, (changed, *works[1:]))

    def test_nonfinite_exact_width_dtype_and_complete_output_validation(self):
        decoder = self.model(); queries = ((QueryKey('presence', 'exposure', -1),),); anchor = decoder.query_head.weight
        for raw in (torch.tensor([float('nan')], dtype=torch.float64), torch.tensor([float('inf')], dtype=torch.float64),
                torch.zeros(2, dtype=torch.float64), torch.zeros(1, dtype=torch.float32), torch.zeros((1, 1), dtype=torch.float64)):
            with self.assertRaises(ValueError): prepare._validate_outputs(self.cfg, queries, ((raw,),), anchor)
        for rows in ((), ((),), ((torch.zeros(1, dtype=torch.float64),), ())):
            with self.assertRaises(ValueError): prepare._validate_outputs(self.cfg, queries, rows, anchor)
        batch, _ = self.batch(); prepared = self.packed(batch, self.works(batch))
        with torch.no_grad(): decoder.output_heads[decoder._heads['presence']].weight.fill_(1e308)
        before = decoder.fingerprint(max_tensor_bytes=2**22)
        with self.assertRaises(ValueError): prepared.execute(decoder)
        self.assertEqual(before, decoder.fingerprint(max_tensor_bytes=2**22)); self.assertEqual(prepared.receipt()['stage_status'], 'held')

    def test_physical_batches_and_results_cannot_be_directly_self_published(self):
        batch, plan = self.batch()
        with self.assertRaises(ValueError): prepare.PhysicalBatch(plan, 0, batch.rows, batch._records, self.limits, prepare._code(), {})
        with self.assertRaises(ValueError): prepare.StageBatchResult((), {'complete': True}, prepare._code(), self.limits)

    def test_mixed_components_roles_bad_attention_and_receiver_monkeypatches_hold(self):
        batch, _ = self.batch(); works = self.works(batch)
        for field, value in [('component_sha256', digest('different component')), ('role', 'reference')]:
            other = self.bank(1); kwargs = {'role': other.role, 'component_sha256': other.component_sha256,
                'context_sha256': other.context_sha256, 'source_sha256': other.source_sha256}; kwargs[field] = value
            other = MemoryBank(other.hidden_states, other.attention_mask, **kwargs)
            with self.assertRaises(ValueError): self.packed(batch, (works[0], replace(works[1], memory=other), works[2]))
        broken = self.bank(0); broken.verify = self.bank(1).verify
        with self.assertRaises(ValueError): self.packed(batch, (replace(works[0], memory=broken), *works[1:]))
        broken = self.bank(0); broken.attention_mask.zero_()
        with self.assertRaises(ValueError): self.packed(batch, (replace(works[0], memory=broken), *works[1:]))

    def test_closed_decoder_callbacks_receiver_and_weight_bound_hold(self):
        batch, _ = self.batch(); works = self.works(batch); decoder = self.model(); other = self.model()
        decoder.forward = other.forward
        with self.assertRaises(ValueError): self.packed(batch, works).execute(decoder)
        decoder = self.model(); seen = []; hook = decoder.register_forward_hook(lambda *args: seen.append(1))
        try:
            with self.assertRaises(ValueError): self.packed(batch, works).execute(decoder)
        finally: hook.remove()
        self.assertEqual(seen, [])
        limits = replace(self.limits, max_decoder_tensor_bytes=1); batch, _ = self.batch(limits=limits)
        with self.assertRaises(ValueError): self.packed(batch, self.works(batch), limits=limits).execute(self.model())

    def test_expired_limits_and_nonliteral_bounds_hold(self):
        for value in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError): replace(self.limits, max_groups=value).checked()
        expired = replace(self.limits, deadline_unix=int(time.time())-1)
        with self.assertRaises(ValueError): self.batch(limits=expired)
        batch, _ = self.batch(); prepared = self.packed(batch, self.works(batch))
        with patch.object(prepare.time, 'time', return_value=self.limits.deadline_unix):
            with self.assertRaises(ValueError): prepared.execute(self.model())

    def test_empty_rows_add_no_events_or_passes_and_single_use_readback_is_guarded(self):
        batch, _ = self.batch(); works = tuple(replace(work, queries=()) for work in self.works(batch))
        prepared = self.packed(batch, works); result = prepared.execute(self.model()); rows, receipt = result.readback()
        self.assertEqual(rows, ((), (), ())); self.assertEqual(receipt['decoder_calls'], 0); self.assertEqual(receipt['event_paths'], [[], [], []])
        with self.assertRaises(ValueError): result.readback()
        with self.assertRaises(ValueError): prepared.execute(self.model())
        for changed in ('data', 'shape', 'receipt'):
            result = self.packed(batch, self.works(batch)).execute(self.model())
            if changed == 'data': result._rows[0][0].data[0] += .1
            elif changed == 'shape': result._rows[0][0].data = result._rows[0][0].data.reshape(1, 1)
            else: result._receipt['pair_ids'].reverse()
            with self.subTest(changed=changed), self.assertRaises(ValueError): result.readback()


if __name__ == '__main__': unittest.main()
