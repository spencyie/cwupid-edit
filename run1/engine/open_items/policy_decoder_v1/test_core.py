import copy
import unittest
import torch
from action_units_v2 import digest
from . import DecoderConfig, HeadSpec, OperationSpec, QueryKey, PrefixDecision, MemoryBank, SharedDecoder, frozen_reference


def config(**overrides):
    packet = dict(memory_width=12, memory_layers=(0, 2), width=16, layers=2, attention_heads=4, feedforward_width=64,
        operations=(OperationSpec('mask', False, True), OperationSpec('exposure', True, True), OperationSpec('warp', True, False)),
        heads=(HeadSpec('presence', 'presence', ('S',)),
            HeadSpec('kind', 'categorical', ('S', 'T1', 'T2', 'T3'), values=('linear', 'radial', 'combine')),
            HeadSpec('geometry', 'normal', ('G',), low=-2., high=3.),
            HeadSpec('amount', 'normal', ('V',), low=-1., high=1., defaults=(0.,)),
            HeadSpec('knots', 'knot_vector', ('G',), size=8, minimum=2, maximum=4),
            HeadSpec('seed', 'uniform_integer', ('V',), low=0, high=2147483647),
            HeadSpec('leaf', 'categorical', ('T4',), values=('linear', 'radial'))))
    return DecoderConfig(**{**packet, **overrides})


def model():
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(81); return SharedDecoder(config()).double()


def memory(*, role='editor', b=1, grad=False, states=None, mask=None, source=None):
    if states is None:
        with torch.random.fork_rng():
            torch.manual_seed(91)
            states = tuple(torch.randn((b, 5, 12), dtype=torch.float64, requires_grad=grad) for _ in range(3))
    return MemoryBank(states, torch.ones((b, 5), dtype=torch.bool) if mask is None else mask,
        role=role, component_sha256=digest('actual component fixture '+role), context_sha256=digest('synthetic context'),
        source_sha256=source or digest('synthetic source'))


class CoreTests(unittest.TestCase):
    def test_actual_parallel_heads_have_live_backbone_and_trunk_gradients(self):
        decoder = model(); bank = memory(grad=True)
        queries = ((QueryKey('presence', 'exposure', -1), QueryKey('kind', 'mask', 0)),)
        output = decoder('S', queries, bank, prefixes=((),))
        self.assertEqual(tuple(map(len, output[0])), (1, 3))
        loss = sum(decoder.config.heads[decoder._heads[q.head]].distribution(raw).log_prob(value)
            for q, raw, value in zip(queries[0], output[0], (True, 'linear')))
        (-loss).backward()
        for index in (0, 2):
            self.assertGreater(float(bank.hidden_states[index].grad.abs().sum()), 0.)
        self.assertIsNone(bank.hidden_states[1].grad)
        self.assertGreater(float(decoder.blocks[0].cross_attention.in_proj_weight.grad.abs().sum()), 0.)
        self.assertGreater(float(decoder.output_heads[0].weight.grad.abs().sum()), 0.)

    def test_query_permutation_is_equivariant_without_element_network_autoregression(self):
        decoder = model(); bank = memory()
        queries = [QueryKey('presence', 'exposure', -1), QueryKey('kind', 'mask', 1), QueryKey('presence', 'mask', 0)]
        a = decoder('S', (queries,), bank, prefixes=((),))[0]
        order = [2, 0, 1]; b = decoder('S', ([queries[i] for i in order],), bank, prefixes=((),))[0]
        for j, i in enumerate(order): torch.testing.assert_close(a[i], b[j], rtol=1e-12, atol=1e-12)

    def test_ragged_padding_and_empty_record_cannot_create_events_or_change_outputs(self):
        decoder = model(); bank = memory(b=3)
        queries = ((QueryKey('presence', 'exposure', -1),), (),
            (QueryKey('presence', 'mask', 0), QueryKey('kind', 'mask', 1)))
        together = decoder('S', queries, bank, prefixes=((), (), ()))
        self.assertEqual(together[1], ())
        for i in (0, 2):
            separate = memory(states=tuple(t[i:i+1] for t in bank.hidden_states))
            alone = decoder('S', (queries[i],), separate, prefixes=((),))[0]
            for x, y in zip(together[i], alone): torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-12)

    def test_empty_stage_does_not_call_blocks_or_output_heads(self):
        decoder = model(); calls = []
        hooks = [b.register_forward_hook(lambda *args: calls.append(1)) for b in decoder.blocks]
        try: self.assertEqual(decoder('S', ((),), memory(), prefixes=((),)), ((),))
        finally:
            for h in hooks: h.remove()
        self.assertEqual(calls, [])

    def test_one_shared_stack_per_stage_independent_of_query_count(self):
        decoder = model(); calls = []
        hooks = [b.register_forward_hook(lambda *args: calls.append(1)) for b in decoder.blocks]
        try:
            for stage, head in (('S', 'presence'), ('G', 'geometry')):
                decoder(stage, (tuple(QueryKey(head, 'mask', 0, record_index=i) for i in range(9)),), memory(), prefixes=((),))
        finally:
            for h in hooks: h.remove()
        self.assertEqual(len(calls), 2*len(decoder.blocks))

    def test_only_completed_prior_stages_may_supply_literal_features(self):
        decoder = model(); bank = memory()
        query = QueryKey('geometry', 'mask', 0)
        prior = PrefixDecision('S', QueryKey('kind', 'mask', 0), 'linear')
        a = decoder('G', ((query,),), bank, prefixes=((prior,),))[0][0]
        b = decoder('G', ((query,),), bank, prefixes=((PrefixDecision('S', prior.query, 'radial'),),))[0][0]
        self.assertGreater(float((a-b).abs().max().detach()), 0.)
        bad = PrefixDecision('G', query, .2)
        with self.assertRaises(ValueError): decoder('G', ((query,),), bank, prefixes=((bad,),))
        with self.assertRaises(ValueError): decoder('S', ((prior.query,),), bank, prefixes=((prior,),))

    def test_prior_literal_is_detached_but_value_embedding_receives_gradient(self):
        decoder = model(); query = QueryKey('geometry', 'mask', 0)
        prior = PrefixDecision('S', QueryKey('kind', 'mask', 0), 'linear')
        decoder('G', ((query,),), memory(), prefixes=((prior,),))[0][0].sum().backward()
        self.assertGreater(float(decoder.value_projection[1].weight.grad.abs().sum()), 0.)
        self.assertIsNone(decoder.output_heads[1].weight.grad)

    def test_wrong_role_or_mutated_memory_and_identity_are_refused(self):
        decoder = model(); queries = ((QueryKey('presence', 'exposure', -1),),)
        with self.assertRaises(ValueError): decoder('S', queries, memory(role='reference'), prefixes=((),))
        bank = memory(); bank.context_sha256 = digest('different condition')
        with self.assertRaises(ValueError): decoder('S', queries, bank, prefixes=((),))
        bank = memory(); bank.hidden_states[0].add_(1.)
        with self.assertRaises(ValueError): decoder('S', queries, bank, prefixes=((),))

    def test_current_or_future_raster_is_forbidden_before_V(self):
        with self.assertRaises(ValueError): model()('S', ((QueryKey('presence', 'exposure', -1),),), memory(),
            prefixes=((),), rasters=(object(),), structural_program_sha256=(digest([]),))
        with self.assertRaises(ValueError): model()('V', ((QueryKey('amount', 'exposure', -1),),), memory(), prefixes=((),))

    def test_invalid_or_duplicate_query_never_clamps_or_truncates(self):
        decoder = model(); query = QueryKey('presence', 'exposure', -1)
        with self.assertRaises(ValueError): decoder('S', ((query, query),), memory(), prefixes=((),))
        for query, stage in ((QueryKey('presence', 'mask', -1), 'S'), (QueryKey('geometry', 'warp', 0), 'G'),
                (QueryKey('geometry', 'mask', 16), 'G'), (QueryKey('geometry', 'mask', 0, record_index=1024), 'G'),
                (QueryKey('kind', 'mask', 0, tree_path=(0, 1)), 'T1'), (QueryKey('presence', 'mask', 0, tree_path=(0,)), 'S')):
            with self.assertRaises(ValueError): decoder(stage, ((query,),), memory(), prefixes=((),))

    def test_nonfinite_or_wrong_dtype_memory_is_held_before_attention(self):
        decoder = model(); queries = ((QueryKey('presence', 'exposure', -1),),)
        states = tuple(torch.zeros((1, 5, 12)) for _ in range(3))
        with self.assertRaises(ValueError): decoder('S', queries, memory(states=states), prefixes=((),))
        states = tuple(torch.zeros((1, 5, 12), dtype=torch.float64) for _ in range(3)); states[0][0, 0, 0] = float('nan')
        with self.assertRaises(ValueError): decoder('S', queries, memory(states=states), prefixes=((),))
        with self.assertRaises(ValueError): decoder('S', queries, memory(mask=torch.zeros((1, 5), dtype=torch.bool)), prefixes=((),))

    def test_memory_gradient_flag_drift_is_detected_without_tensor_version_change(self):
        for original_flag in (False, True):
            bank = memory(grad=original_flag)
            tensor = bank.hidden_states[0]
            before = (tensor.data_ptr(), tensor._version, tuple(tensor.shape))
            tensor.requires_grad_(not original_flag)
            self.assertEqual(before, (tensor.data_ptr(), tensor._version, tuple(tensor.shape)))
            with self.assertRaises(ValueError): bank.verify()

    def test_memory_gradient_flag_drift_holds_before_attention(self):
        decoder = model(); bank = memory(); bank.hidden_states[2].requires_grad_(True)
        seen = []; hook = decoder.blocks[0].register_forward_hook(lambda *unused: seen.append(1))
        try:
            with self.assertRaises(ValueError): decoder('S', ((QueryKey('presence', 'exposure', -1),),), bank, prefixes=((),))
        finally: hook.remove()
        self.assertEqual(seen, [])

    def test_reference_is_disjoint_frozen_and_uses_own_memory(self):
        actor = model(); reference = frozen_reference(actor); queries = ((QueryKey('presence', 'exposure', -1),),)
        a = actor('S', queries, memory(), prefixes=((),))[0][0]
        r = reference('S', queries, memory(role='reference'), prefixes=((),))[0][0]
        torch.testing.assert_close(a, r, rtol=0, atol=0); self.assertFalse(r.requires_grad)
        before = reference.fingerprint(max_tensor_bytes=2**20)
        with torch.no_grad(): actor.output_heads[0].weight.add_(1.)
        self.assertEqual(before, reference.fingerprint(max_tensor_bytes=2**20))
        with self.assertRaises(ValueError): reference('S', queries, memory(), prefixes=((),))
        reference.requires_grad_(True)
        with self.assertRaises(ValueError): reference('S', queries, memory(role='reference'), prefixes=((),))

    def test_fingerprint_changes_with_actual_heads_and_respects_read_bound(self):
        decoder = model(); before = decoder.fingerprint(max_tensor_bytes=2**20)
        with self.assertRaises(ValueError): decoder.fingerprint(max_tensor_bytes=1)
        with torch.no_grad(): decoder.output_heads[0].bias.add_(.1)
        self.assertNotEqual(before, decoder.fingerprint(max_tensor_bytes=2**20))

    def test_meta_only_reviewed_shape_has_no_allocated_model_storage(self):
        c = config(memory_width=2560, memory_layers=(8, 16, 24, 32), width=1024, layers=8,
            attention_heads=16, feedforward_width=4096)
        with torch.device('meta'): decoder = SharedDecoder(c)
        count = sum(p.numel() for p in decoder.parameters())
        self.assertGreater(count, 134_000_000); self.assertLess(count, 160_000_000)
        self.assertTrue(all(p.device.type == 'meta' for p in decoder.parameters()))
        self.assertTrue(all(b.device.type == 'meta' for b in decoder.buffers()))
        self.assertEqual(len(decoder.blocks), 8)
        with self.assertRaises(ValueError): decoder.fingerprint(max_tensor_bytes=10**12)
        CoreTests.meta_report = {'parameters': count, 'logical_fp16_parameter_bytes': count*2,
            'actual_model_tensor_storage_bytes': 0, 'memory_width': c.memory_width,
            'layer_taps_diagnostic_only': c.memory_layers, 'config': c.to_dict(),
            'production_configuration_selected': False, 'pretrained_weights_loaded': False}
