"""Source binding, literal controls, strict guards and actual pixel execution."""
import copy
import hashlib
import os
from pathlib import Path
import unittest
import numpy as np
from policy_training_v3.original_settings import resolve
from policy_training_v3.test_original_settings import native, source
from policy_training_v3.original_local import compile_local
from policy_training_v3.test_original_local import packet, row_for


class SourceTests(unittest.TestCase):
    def test_hdr_requires_explicit_off_and_exact_native_value(self):
        before = native()
        for flag in ('0','False'):
            after = native(HDREditMode=flag, HDRMaxValue=4)
            row = source({'HDRMaxValue':4}, [], before, after); saved = copy.deepcopy(row)
            calls, proof = resolve(row, before_xmp=before, after_xmp=after)
            self.assertEqual(calls, []); self.assertEqual(row, saved)
            self.assertEqual(proof['HDRMaxValue']['HDREditMode'], flag)
        for after in (native(HDREditMode=1,HDRMaxValue=4), native(HDRMaxValue=4),
                      native(HDREditMode=0,HDRMaxValue=5)):
            row = source({'HDRMaxValue':4}, [], before, after)
            with self.assertRaises(ValueError): resolve(row,before_xmp=before,after_xmp=after)
        after = native(HDREditMode=0,HDRMaxValue=4)
        row = source({'HDRMaxValue':4}, [], before, after)
        with self.assertRaises(ValueError): resolve(row,before_xmp=before,after_xmp=after+b' ')

    def test_source_positions_and_parent_amount_are_separate(self):
        raw = packet(controls='crs:LocalHue="-0.724444" crs:LocalToningHue="233.090912" crs:LocalToningSaturation="0.591716"', amount='1.31')
        row=row_for(raw); saved=copy.deepcopy(row)
        masks,calls,proof=compile_local(row,raw,(1000,2000),native_colour=True)
        by_op={c['op']:c['params'] for c in calls}
        self.assertEqual(by_op['local_hue']['LocalHue'],-.724444)
        self.assertEqual(by_op['local_hue']['CorrectionAmount'],1.31)
        self.assertEqual(by_op['local_toning']['LocalToningHue'],233.090912)
        self.assertEqual(by_op['local_toning']['LocalToningSaturation'],.591716)
        self.assertEqual(row,saved)
        with self.assertRaises(ValueError): compile_local(row,raw,(1000,2000))

    def test_zero_saturation_keeps_hue_as_inactive_evidence(self):
        raw=packet(controls='crs:LocalToningHue="240" crs:LocalToningSaturation="0"')
        _,calls,proof=compile_local(row_for(raw),raw,(1000,2000),native_colour=True)
        self.assertFalse(calls)
        self.assertEqual(proof['corrections'][0]['inactive_subcontrols']['LocalToningHue']['value'],240)

    def test_disabled_range_modifier_preserves_all_fields_without_inventing_selection(self):
        raw=packet().replace(b'<crs:CorrectionMasks>',b'<crs:CorrectionRangeMask><rdf:Description crs:Type="0" crs:Version="2" crs:LumMin="0" crs:LumMax="1" crs:ColorAmount="0.5"/></crs:CorrectionRangeMask><crs:CorrectionMasks>')
        masks,calls,proof=compile_local(row_for(raw),raw,(1000,2000),native_colour=True)
        self.assertEqual(masks[0]['params']['spec']['kind'],'linear')
        self.assertEqual(proof['corrections'][0]['inactive_range_modifier']['original_fields']['Type'],0)
        for changed in (raw.replace(b'Type="0"',b'Type="1"'),raw.replace(b'Type="0"',b'Type="0" crs:FutureRange="1"')):
            with self.assertRaises(ValueError):compile_local(row_for(changed),changed,(1000,2000),native_colour=True)


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jpath_fast, training_renderer
        from .runtime import ColourNativeRenderer
        from policy_guarded_v8 import GuardedNativeRenderer
        cfg=Path(os.environ.get('POLICY_TEST_CFG','/path/to/jpath_20261019/cfg_final.json'))
        models=Path(os.environ.get('POLICY_TEST_MODELS','/path/to/jpath_20261019/fast/models_s3g'))
        if not cfg.exists() or not models.exists(): raise unittest.SkipTest('measured numeric bundle absent')
        training_renderer._ACTIVE_BUNDLE_SHA=None
        f=jpath_fast.Fast(cfg,models)
        cls.old=GuardedNativeRenderer(f,look_catalog={})
        cls.renderer=ColourNativeRenderer(f,look_catalog={})

    def test_old_calls_normalize_identically_and_safety_still_rejects(self):
        calls=[{'op':'exposure','params':{'Exposure2012':.3}}]
        self.assertEqual(self.old.normalize(calls),self.renderer.normalize(calls))
        self.assertEqual(self.old.identity['training_safety'],self.renderer.identity['training_safety'])
        bad=[{'op':'curves','params':{'curves':{'ToneCurvePV2012':[[0,255],[255,0]]}}}]
        with self.assertRaises(ValueError):self.renderer.normalize(bad)
        for p in ({'LocalHue':1.001,'CorrectionAmount':1,'target':'m'},
                  {'LocalHue':.2,'CorrectionAmount':2.01,'target':'m'},
                  {'LocalHue':.2,'CorrectionAmount':1,'target':'missing'}):
            with self.assertRaises(ValueError):self.renderer.normalize(self.program(p))

    def program(self,p,opacity=1):
        return [{'op':'mask','params':{'name':'m','spec':{'kind':'linear','zero':[0,0],'full':[1,0],'opacity':opacity}}},
                {'op':'local_hue','params':p}]

    def test_real_pixels_mask_zero_exact_and_tool_schema_match(self):
        from policy_tools_v4 import export_contract,validate_payload
        yy,xx=np.mgrid[:40,:60].astype(np.float32)
        image=np.stack([.15+.6*xx/60,.1+.7*yy/40,.4+.1*xx/60],-1)
        p={'LocalHue':.5,'CorrectionAmount':1,'target':'m'}
        context=self.renderer.prepare(image)
        baseline,_=context.render([])
        output,_=context.render(self.program(p));zero,_=context.render(self.program(p,0))
        self.assertTrue(np.array_equal(zero,baseline));self.assertGreater(float(abs(output-baseline).max()),.001)
        contract=export_contract(self.renderer)
        calls=validate_payload(contract,{'calls':self.program(p)})
        self.assertEqual(self.renderer.normalize(calls),self.renderer.normalize(self.program(p)))
        old_output,_=self.old.prepare(image).render([{'op':'exposure','params':{'Exposure2012':.1}}])
        new_output,_=context.render([{'op':'exposure','params':{'Exposure2012':.1}}])
        self.assertTrue(np.array_equal(old_output,new_output))
        toning=self.program(p)[:1]+[{'op':'local_toning','params':{'LocalToningHue':240,'LocalToningSaturation':.5,'CorrectionAmount':1,'target':'m'}}]
        validate_payload(contract,{'calls':toning})
        toned,_=context.render(toning);self.assertGreater(float(abs(toned-baseline).max()),.001)


if __name__=='__main__':unittest.main()
