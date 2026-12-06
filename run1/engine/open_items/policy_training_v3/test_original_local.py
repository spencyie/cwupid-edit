"""Source geometry, real guarded replay and tamper rejection; no teacher calls."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from action_units_v2 import digest
import recipe_renderer as rr
from .original_edits import compile_original
from .original_local import compile_local
from .test_adapter import fixture_source, renderer
from . import adapter as a


def packet(mask=None, controls='crs:LocalExposure2012="0.25"', amount='.5', extra=''):
    mask = mask or '<rdf:li crs:What="Mask/Gradient" crs:ZeroX="0" crs:ZeroY="0" crs:FullX="1" crs:FullY="0"/>'
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" '+extra+'>'
        '<crs:MaskGroupBasedCorrections><rdf:Seq><rdf:li crs:What="Correction" crs:CorrectionAmount="'+amount+'" '+controls+'>'
        '<crs:CorrectionMasks><rdf:Seq>'+mask+'</rdf:Seq></crs:CorrectionMasks>'
        '</rdf:li></rdf:Seq></crs:MaskGroupBasedCorrections></rdf:Description></rdf:RDF></x:xmpmeta>').encode()


def row_for(raw):
    elements = rr.xmp_elements(raw.decode())
    return {'pair_id':'synthetic-original-local', 'source_domain':'rendered_proxy',
        'flags':{'framing_matches':True,'needs_homography':False},
        'r2':{key:{'sha256':key} for key in ('before_xmp','after_xmp')},
        'label':{'lr_jpeg_xmp_sha256':hashlib.sha256(raw).hexdigest(),
                 'action':[{'op':'local','params':{'elements':elements}}]}}


class LocalRepresentationTests(unittest.TestCase):
    def test_native_slider_positions_and_amount_are_not_search_seeds(self):
        raw = packet(controls='crs:LocalExposure2012="0.25" crs:LocalContrast2012="0.17" crs:LocalClarity2012="-0.3" crs:LocalDehaze="0.8"')
        row = row_for(raw); before = copy.deepcopy(row)
        masks, calls, proof = compile_local(row, raw, (1000,2000))
        values = {call['op']:call['params'] for call in calls}
        self.assertEqual(values['exposure']['Exposure2012'], .5)
        self.assertEqual(values['contrast']['Contrast2012'], 8.5)
        self.assertEqual(values['clarity']['amount'], -.15)
        self.assertEqual(values['dehaze']['amount'], .4)
        self.assertEqual(masks[0]['params']['spec']['full'], [1,0])
        self.assertFalse(proof['raster_approximation_performed'])
        self.assertEqual(row, before)

    def test_rotated_radial_uses_native_aspect_without_radius_clamping(self):
        raw = packet('<rdf:li crs:What="Mask/CircularGradient" crs:Left="0.1" crs:Top="0.2" crs:Right="0.9" crs:Bottom="0.8" crs:Angle="30" crs:Feather="75"/>')
        masks, _, _ = compile_local(row_for(raw), raw, (1000,2000))
        spec = masks[0]['params']['spec']
        self.assertEqual(spec['center'], [.5,.5]); self.assertAlmostEqual(spec['angle'], 30)
        self.assertEqual(spec['feather'], .75)
        self.assertNotEqual(spec['radius'], [.4,.3])
        zero = packet('<rdf:li crs:What="Mask/CircularGradient" crs:Left="0.5" crs:Top="0.5" crs:Right="0.5" crs:Bottom="0.5"/>')
        with self.assertRaises(ValueError): compile_local(row_for(zero), zero, (1000,2000))

    def test_first_subtraction_retains_zero_canvas(self):
        raw = packet('<rdf:li crs:What="Mask/Gradient" crs:MaskBlendMode="1" crs:ZeroX="0" crs:ZeroY="0" crs:FullX="1" crs:FullY="0"/>')
        masks, _, _ = compile_local(row_for(raw), raw, (1000,2000))
        parts = masks[0]['params']['spec']['components']
        self.assertEqual(parts[0]['spec']['opacity'], 0)
        self.assertEqual(parts[1]['mode'], 'subtract')

    def test_brush_dabs_and_erase_are_retained_without_contours(self):
        raw = packet('<rdf:li crs:What="Mask/Paint" crs:Radius="0.02" crs:Flow="0.3" crs:CenterWeight="0.6"><crs:Dabs><rdf:Seq><rdf:li>d 0.2 0.3</rdf:li><rdf:li>r 0.04</rdf:li><rdf:li>d 0.4 0.5</rdf:li></rdf:Seq></crs:Dabs></rdf:li>'
            '<rdf:li crs:What="Mask/Paint" crs:Radius="0.01" crs:MaskValue="0"><crs:Dabs><rdf:Seq><rdf:li>d 0.3 0.4</rdf:li></rdf:Seq></crs:Dabs></rdf:li>')
        masks, _, _ = compile_local(row_for(raw), raw, (1000,2000))
        dabs = masks[0]['params']['spec']['dabs']
        self.assertEqual(len(dabs), 3); self.assertEqual(dabs[1]['radius'], .04)
        self.assertEqual(dabs[0]['opacity'], .3); self.assertTrue(dabs[2]['erase'])

    def test_luminance_range_retains_all_four_boundaries(self):
        raw = packet('<rdf:li crs:What="Mask/RangeMask"><crs:CorrectionRangeMask><rdf:Description crs:Type="2" crs:LumRange="0.1 0.2 0.7 0.9"/></crs:CorrectionRangeMask></rdf:li>')
        masks, _, _ = compile_local(row_for(raw), raw, (1000,2000))
        self.assertEqual(masks[0]['params']['spec']['range'], [.1,.2,.7,.9])

    def test_unrepresentable_originals_are_withheld_intact(self):
        examples = [packet('<rdf:li crs:What="Mask/Image" crs:MaskDigest="original-raster"/>'),
                    packet('<rdf:li crs:What="Mask/Paint"/>'),
                    packet(controls='crs:LocalExposure2012="0.25" crs:LocalMoire="0.2"'),
                    packet(controls='crs:LocalExposure2012="0.25" crs:FutureControl="1"')]
        for raw in examples:
            row = row_for(raw); saved = copy.deepcopy(row)
            with self.assertRaises(ValueError): compile_local(row, raw, (1000,2000))
            self.assertEqual(row, saved)
        raw = packet(); row = row_for(raw)
        with self.assertRaisesRegex(ValueError, 'hash-verified'): compile_local(row, raw+b' ', (1000,2000))
        row['flags']['needs_homography'] = True
        with self.assertRaisesRegex(ValueError, 'alignment'): compile_local(row, raw, (1000,2000))

    def test_disabled_panel_preserves_noop_without_unsupported_conversion(self):
        raw = packet('<rdf:li crs:What="Mask/Image" crs:MaskDigest="original"/>', extra='crs:EnableMaskGroupBasedCorrections="false"')
        masks, calls, proof = compile_local(row_for(raw), raw, (1000,2000))
        self.assertFalse(masks or calls); self.assertFalse(proof['corrections'][0]['panel_enabled'])


class OriginalLocalReplayTests(unittest.TestCase):
    def test_native_header_geometry_matches_exif_transposed_decoder(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); raw = packet(); row = row_for(raw)
            exif = Image.Exif(); exif[274] = 6
            Image.new('RGB',(200,100)).save(root/'before.jpg',exif=exif)
            (root/'translated.xmp').write_bytes(raw)
            row['r2']['before_jpg'] = {'sha256':a.sources.sha_file(root/'before.jpg')}
            class Source:
                def verify(self, pid): return row,root,{}
            class Renderer:
                def normalize(self, calls): return calls
            calls,proof = a._original_program(Source(),row['pair_id'],Renderer())
            self.assertEqual(proof['local_representation']['source_shape'],[200,100])

    def test_real_shared_replay_and_rehashed_mask_replacement_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); raw = packet(controls='crs:LocalExposure2012="0.025" crs:LocalClarity2012="-0.1"', amount='1')
            selection, pair, stage, seal = fixture_source(root/'source',
                original_actions=row_for(raw)['label']['action'], translated_xmp=raw)
            sources = a.SourceSet(selection, a.sources.sha_file(selection), scope_seal=seal)
            runtime = renderer(sources, 'v8')
            with patch('training_relabel.fit', side_effect=AssertionError('original masks cannot be fitted')):
                result = a.build_original_candidate(sources, pair, runtime, root/'candidate')
            loaded = a.load_candidate(sources, pair, runtime, root/'candidate')
            self.assertEqual(loaded['candidate']['schema'], a.ORIGINAL_SCHEMA)
            self.assertFalse(a.read(root/'candidate/original_edits.json')['local_representation']['raster_approximation_performed'])
            record = a.read(root/'candidate/candidate.json'); record['calls'][0]['params']['spec']['full'] = [.5,.5]
            record['episode'][0]['calls'] = copy.deepcopy(record['calls'])
            record['program_sha256'] = digest(record['calls']); record['episode_sha256'] = digest(record['episode'])
            record.pop('candidate_sha256'); record['candidate_sha256'] = digest(record)
            a.write(root/'candidate/candidate.json', record)
            with self.assertRaisesRegex(ValueError, 'original source edits'):
                a.load_candidate(sources, pair, runtime, root/'candidate')


if __name__ == '__main__': unittest.main()
