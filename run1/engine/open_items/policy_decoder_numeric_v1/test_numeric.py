import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from . import DecoderNumericalProfile,DecoderNumericalHeld


class NumericProfileTests(unittest.TestCase):
    def test_explicit_matching_setting_is_read_only_and_stably_bound(self):
        before=torch.backends.mha.get_fastpath_enabled()
        profile=DecoderNumericalProfile(mha_fastpath_enabled=before)
        self.assertEqual(profile.verify()['mha_fastpath_enabled'],before)
        self.assertEqual(torch.backends.mha.get_fastpath_enabled(),before)
        self.assertEqual(profile.sha256,DecoderNumericalProfile(mha_fastpath_enabled=before).sha256)

    def test_wrong_or_implicit_profile_is_not_silently_applied(self):
        before=torch.backends.mha.get_fastpath_enabled()
        with self.assertRaises(DecoderNumericalHeld):DecoderNumericalProfile(mha_fastpath_enabled=not before)
        for value in (None,0,1):
            with self.assertRaises(ValueError):DecoderNumericalProfile(mha_fastpath_enabled=value)
        self.assertEqual(torch.backends.mha.get_fastpath_enabled(),before)

    def test_fastpath_flag_drift_holds_and_original_setting_is_restored(self):
        before=torch.backends.mha.get_fastpath_enabled();profile=DecoderNumericalProfile(mha_fastpath_enabled=before)
        try:
            torch.backends.mha.set_fastpath_enabled(not before)
            with self.assertRaises(DecoderNumericalHeld):profile.verify()
            other=DecoderNumericalProfile(mha_fastpath_enabled=not before)
            self.assertNotEqual(profile.sha256,other.sha256)
        finally:torch.backends.mha.set_fastpath_enabled(before)
        profile.verify()

    def test_other_attention_flags_are_part_of_identity(self):
        before=torch.backends.cuda.math_sdp_enabled()
        profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled())
        try:
            torch.backends.cuda.enable_math_sdp(not before)
            with self.assertRaises(DecoderNumericalHeld):profile.verify()
        finally:torch.backends.cuda.enable_math_sdp(before)
        profile.verify()

    def test_source_or_profile_metadata_mutation_holds(self):
        from . import numeric
        profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled())
        altered=copy.deepcopy(profile.identity);altered['torch_version']='changed'
        with patch.object(numeric,'capture',return_value=altered):
            with self.assertRaises(DecoderNumericalHeld):profile.verify()
        profile.identity['float32_matmul_precision']='changed'
        with self.assertRaises(DecoderNumericalHeld):profile.verify()

    def test_actual_MHA_route_differs_by_gradient_role_without_changing_weights(self):
        before=torch.backends.mha.get_fastpath_enabled();native=torch._native_multi_head_attention
        with torch.random.fork_rng():
            torch.manual_seed(712);actor=torch.nn.MultiheadAttention(8,2,batch_first=True,dropout=0.).double().eval()
        reference=copy.deepcopy(actor).requires_grad_(False).eval()
        x=torch.arange(32,dtype=torch.float64).reshape(1,4,8)/32
        counts={};raws={};role=['editor']
        def called(*args,**kwargs):counts[role[0]]+=1;return native(*args,**kwargs)
        try:
            for enabled in (True,False):
                torch.backends.mha.set_fastpath_enabled(enabled);counts={'editor':0,'reference':0}
                with patch.object(torch,'_native_multi_head_attention',called):
                    role[0]='editor';left=actor(x,x,x,need_weights=False)[0]
                    role[0]='reference'
                    with torch.no_grad():right=reference(x,x,x,need_weights=False)[0]
                raws[enabled]={'counts':dict(counts),'max_difference':float((left-right).detach().abs().max())}
                self.assertEqual(counts,{'editor':0,'reference':1 if enabled else 0})
                if not enabled:torch.testing.assert_close(left,right,atol=1e-14,rtol=1e-14)
        finally:torch.backends.mha.set_fastpath_enabled(before)
        NumericProfileTests.route_report={'scope':'one fixed tiny mathematical CPU MHA fixture',
            'enabled':raws[True],'explicitly_disabled':raws[False],
            'global_flag_restored':True,'prior_pretrained_failure_cause_proven':False,'prior_pretrained_rerun':False}

    def test_autocast_mode_is_bound_even_with_unchanged_MHA_flag(self):
        profile=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled())
        with torch.autocast('cpu',dtype=torch.bfloat16):
            with self.assertRaises(DecoderNumericalHeld):profile.verify()
            other=DecoderNumericalProfile(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled())
            self.assertTrue(other.identity['autocast']['cpu']['enabled'])
            self.assertNotEqual(other.sha256,profile.sha256)
        profile.verify()
