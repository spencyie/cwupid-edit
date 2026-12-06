import asyncio
import copy
import unittest
import torch
from . import DecoderBatchIdentity, BatchIdentityHeld, checkpoint
from policy_decoder_v1.test_core import model
from policy_joint_continuation_v1 import continuation


class BatchIdentityTests(unittest.TestCase):
    def setUp(self): self.model = model().eval(); self.cap = 2**24

    def test_exact_fingerprint_model_state_cache_and_fresh_exit(self):
        fingerprint = self.model.fingerprint(max_tensor_bytes=self.cap)
        state = continuation._model_state(self.model, self.cap)
        with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap) as seal:
            self.assertEqual(self.model.fingerprint(max_tensor_bytes=self.cap), fingerprint)
            self.assertEqual(continuation._model_state(self.model, self.cap), state)
            self.model.integrity_checkpoint()
        self.assertTrue(seal.receipt()['closed'])
        self.assertFalse(seal.receipt()['held'])
        self.assertGreaterEqual(seal.receipt()['full_byte_checks'], 3)
        self.assertEqual(self.model.fingerprint(max_tensor_bytes=self.cap), fingerprint)
        with self.assertRaises(BatchIdentityHeld): seal.__enter__()

    def test_ordinary_inplace_change_is_refused_on_next_cached_hit(self):
        with self.assertRaises(BatchIdentityHeld):
            with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap):
                with torch.no_grad(): next(self.model.parameters()).add_(0.01)
                self.model.fingerprint(max_tensor_bytes=self.cap)

    def test_same_version_data_write_is_refused_at_full_boundary(self):
        parameter = next(self.model.parameters()); version = parameter._version
        with self.assertRaises(BatchIdentityHeld):
            with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap) as seal:
                parameter.data.add_(0.01)
                self.assertEqual(parameter._version, version)
                self.assertEqual(self.model.fingerprint(max_tensor_bytes=self.cap), seal._fingerprint)
                self.model.integrity_checkpoint()
        self.assertTrue(seal.receipt()['held'])

    def test_unchecked_data_write_is_refused_automatically_on_exit(self):
        with self.assertRaises(BatchIdentityHeld):
            with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap):
                next(self.model.parameters()).data.add_(0.01)

    def test_equal_byte_parameter_replacement_and_grad_flag_change_hold(self):
        for mutate in ('replacement', 'grad'):
            value = copy.deepcopy(self.model)
            with self.assertRaises(BatchIdentityHeld):
                with DecoderBatchIdentity(value, max_tensor_bytes=self.cap):
                    if mutate == 'replacement': value.query_head.weight = torch.nn.Parameter(value.query_head.weight.detach().clone())
                    else: value.query_head.weight.requires_grad_(False)
                    value.fingerprint(max_tensor_bytes=self.cap)

    def test_config_frozen_bypass_mutation_is_refused(self):
        with self.assertRaises(BatchIdentityHeld):
            with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap):
                object.__setattr__(self.model.config, 'width', 32)
                self.model.fingerprint(max_tensor_bytes=self.cap)

    def test_too_small_caps_and_nested_scope_are_rejected(self):
        with self.assertRaises(BatchIdentityHeld):
            with DecoderBatchIdentity(self.model, max_tensor_bytes=1): pass
        with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap):
            with self.assertRaises(BatchIdentityHeld):
                with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap): pass
            with self.assertRaises(BatchIdentityHeld): self.model.fingerprint(max_tensor_bytes=1)

    def test_other_decoder_does_not_share_actor_identity(self):
        other = copy.deepcopy(self.model)
        with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap) as seal:
            with torch.no_grad(): next(other.parameters()).add_(0.01)
            self.assertNotEqual(other.fingerprint(max_tensor_bytes=self.cap), seal._fingerprint)
            self.assertEqual(self.model.fingerprint(max_tensor_bytes=self.cap), seal._fingerprint)

    def test_async_child_cannot_inherit_active_cache(self):
        async def run():
            with self.assertRaises(BatchIdentityHeld):
                with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap):
                    async def child(): self.model.fingerprint(max_tensor_bytes=self.cap)
                    await asyncio.create_task(child())
        asyncio.run(run())

    def test_exception_releases_scope_and_preserves_original_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'original failure'):
            with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap):
                next(self.model.parameters()).data.add_(0.01)
                raise RuntimeError('original failure')
        with DecoderBatchIdentity(self.model, max_tensor_bytes=self.cap): pass
