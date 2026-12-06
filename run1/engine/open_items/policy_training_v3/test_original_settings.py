"""Recovery keeps real original controls and rejects unsupported active values."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from .original_edits import compile_original
from .original_settings import resolve
from .test_adapter import fixture_source, renderer
from .test_original_local import packet, row_for
from .original_local import compile_local
from . import adapter


def native(**values):
    attrs = ' '.join('crs:'+k+'="'+str(v)+'"' for k, v in values.items())
    return ('<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description '
            'xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" '+attrs+'/></rdf:RDF>').encode()


def source(unrendered, actions, before, after):
    return {'pair_id': 'synthetic-recovery', 'source_domain': 'rendered_proxy',
            'r2': {k: {'sha256': hashlib.sha256(v).hexdigest()} for k,v in
                   [('before_xmp',before),('after_xmp',after)]},
            'label': {'unrendered': unrendered, 'action': actions}}


class RecoveryTests(unittest.TestCase):
    def test_unchanged_source_setting_has_byte_bound_proof_and_changed_setting_fails(self):
        before = native(AutoLateralCA=1); after = native(AutoLateralCA=1)
        row = source({'AutoLateralCA':1}, [], before, after); saved = copy.deepcopy(row)
        calls, proof = resolve(row, before_xmp=before, after_xmp=after)
        self.assertEqual(calls, []); self.assertEqual(proof['AutoLateralCA']['value'], 1)
        self.assertEqual(row, saved)
        changed = native(AutoLateralCA=0)
        row['r2']['before_xmp']['sha256'] = hashlib.sha256(changed).hexdigest()
        with self.assertRaisesRegex(ValueError, 'unresolved original settings'):
            resolve(row, before_xmp=changed, after_xmp=after)
        with self.assertRaisesRegex(ValueError, 'hash-verified'):
            resolve(row, before_xmp=before, after_xmp=after)

    def test_nr_subcontrols_preserve_original_value_and_inactive_proof(self):
        before = native(); after = native(LuminanceSmoothing=30,LuminanceNoiseReductionDetail=31)
        row = source({'LuminanceNoiseReductionDetail':31},
                     [{'op':'nr_luminance','params':{'LuminanceSmoothing':30}}], before, after)
        calls, proof = resolve(row,before_xmp=before,after_xmp=after)
        self.assertEqual(calls[0]['params'], {'LuminanceSmoothing':30,'LuminanceNoiseReductionDetail':31})
        off = native(LuminanceSmoothing=0,LuminanceNoiseReductionDetail=31)
        row = source({'LuminanceNoiseReductionDetail':31}, [], before, off)
        calls, proof = resolve(row,before_xmp=before,after_xmp=off)
        self.assertEqual(calls, []); self.assertTrue(proof['LuminanceNoiseReductionDetail']['amount_zero'])

    def test_missing_native_amount_cannot_drop_an_active_original_nr_subcontrol(self):
        before=native();after=native(LuminanceNoiseReductionDetail=31)
        row=source({'LuminanceNoiseReductionDetail':31},
                   [{'op':'nr_luminance','params':{'LuminanceSmoothing':30}}],before,after)
        calls,proof=resolve(row,before_xmp=before,after_xmp=after)
        self.assertEqual(calls[0]['params']['LuminanceNoiseReductionDetail'],31)
        self.assertEqual(proof['LuminanceNoiseReductionDetail']['status'],'original_control_serialized')
        contradictory=native(LuminanceSmoothing=0,LuminanceNoiseReductionDetail=31)
        row['r2']['after_xmp']['sha256']=hashlib.sha256(contradictory).hexdigest()
        with self.assertRaisesRegex(ValueError,'contradicts'):
            resolve(row,before_xmp=before,after_xmp=contradictory)

    def test_local_detail_uses_source_positions_and_retains_geometry(self):
        raw = packet(controls='crs:LocalSharpness="0.2" crs:LocalLuminanceNoise="0.6"',amount='1')
        masks, calls, proof = compile_local(row_for(raw),raw,(1000,2000))
        self.assertEqual(masks[0]['params']['spec']['full'],[1,0])
        params = {c['op']:c['params'] for c in calls}
        self.assertEqual(params['sharpen']['Sharpness'],20)
        self.assertEqual(params['nr_luminance']['LuminanceSmoothing'],60)

    def test_xml_entities_are_decoded_without_approximating_look_names(self):
        row = {'label':{'action':[{'op':'look','params':{'name':'B&amp;W 04','amount':.8}}]}}
        calls, proof = resolve(row)
        self.assertEqual(calls[0]['params']['name'],'B&W 04')
        self.assertEqual(row['label']['action'][0]['params']['name'],'B&amp;W 04')

    def test_inactive_lens_blur_is_proven_but_active_blur_is_not_discarded(self):
        raw=packet().replace(b'</rdf:Description>', b'<crs:LensBlur crs:Active="true" crs:BlurAmount="0"/></rdf:Description>')
        masks,calls,proof=compile_local(row_for(raw),raw,(1000,2000))
        self.assertIn('LensBlur',proof['inactive_original_elements'])
        active=raw.replace(b'BlurAmount="0"',b'BlurAmount="20"')
        with self.assertRaisesRegex(ValueError,'unsupported original local element'):
            compile_local(row_for(active),active,(1000,2000))

    def test_real_guarded_normalizer_accepts_original_nr_subcontrols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); selection,pid,stage,seal=fixture_source(root/'source')
            sources=adapter.SourceSet(selection,adapter.sources.sha_file(selection),scope_seal=seal)
            runtime=renderer(sources,'v8')
            before=native();after=native(LuminanceSmoothing=30,LuminanceNoiseReductionContrast=23)
            row=source({'LuminanceNoiseReductionContrast':23},
                       [{'op':'nr_luminance','params':{'LuminanceSmoothing':30}}],before,after)
            calls,proof=compile_original(row,runtime,before_xmp=before,after_xmp=after)
            self.assertEqual(calls[0]['params']['LuminanceNoiseReductionContrast'],23)
            self.assertFalse(proof['optimization_performed'])


if __name__ == '__main__': unittest.main()
