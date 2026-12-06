"""Serialize the source manifest's original human edits; never fit to pixels.

Owner correction, 23 October 2026: original edits supply SFT actions. The
renderer-domain difference is accepted; target matching must not replace those
actions. The original manifest and native settings remain immutable evidence.
"""
import copy
import hashlib
from pathlib import Path

from action_units_v2 import canonical, digest
from action_units_v2.contract import number

VERSION = 'original-human-edit-serialization/20261025-v4-native-colour'
SEMANTICS = 'original_human_edits'
# TRAINING_RENDERER_MIGRATION_20261023 decision 3: original signed [-100,100]
# slider positions encoded in the existing public
# [-1,1] amount field. This is a declared representation conversion, not a
# calibrated claim that the two renderers have identical photographic effects.
NORMALIZED_SLIDERS = {'dehaze': 'Dehaze', 'clarity': 'Clarity2012'}


def compile_original(row, renderer, *, translated_xmp=None, source_shape=None,
                     before_xmp=None, after_xmp=None):
    if row.get('source_domain') != 'rendered_proxy':
        raise ValueError('original-edit SFT requires a qualified JPEG-origin source')
    label = row.get('label', {})
    original = label.get('action')
    if not isinstance(original, list):
        raise ValueError('original source action list is missing')
    from .original_settings import resolve
    calls, settings = resolve(row, before_xmp=before_xmp, after_xmp=after_xmp)
    local = None
    if any(call.get('op') == 'local' for call in calls if isinstance(call, dict)):
        from .original_local import compile_local
        masks, local_calls, local = compile_local(row, translated_xmp, source_shape,
            native_colour=bool(getattr(renderer, 'identity', {}).get('native_colour')))
        calls = masks + [call for call in calls if call['op'] != 'local'] + local_calls
    elif label.get('local_flags'):
        raise ValueError('original local flags need an explicit source element inventory')
    for call in calls:
        if not isinstance(call, dict) or set(call) != {'op', 'params'}:
            raise ValueError('malformed original edit')
        op, params = call['op'], call['params']
        if not isinstance(params, dict): raise ValueError('original edit parameters must be an object')
        if op in NORMALIZED_SLIDERS and 'target' not in params:
            key = NORMALIZED_SLIDERS[op]
            if set(params) != {key}:
                raise ValueError('original '+op+' needs its original native slider value')
            call['params'] = {'amount': number(params[key], -100, 100, key)/100}
    # The real executor checks supported operations, looks, curves and bounds.
    # Invalid originals are withheld. No clamp, simplification or image search.
    calls = renderer.normalize(calls)
    proof = {'schema': 'original-human-edit-provenance/1', 'status': 'serialized',
        'label_semantics': SEMANTICS, 'conversion_status': 'complete',
        'serializer_version': VERSION,
        'serializer_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'pair_id': row['pair_id'], 'source_label_sha256': digest(label),
        'original_action_sha256': digest(original),
        'translated_xmp_sha256': label.get('lr_jpeg_xmp_sha256'),
        'before_xmp_sha256': row['r2']['before_xmp']['sha256'],
        'after_xmp_sha256': row['r2']['after_xmp']['sha256'],
        'representation': {'normalized_slider_positions': NORMALIZED_SLIDERS,
                           'divisor': 100, 'other_values': 'copied from original source actions; executor canonicalization only'},
        'optimization_performed': False, 'target_pixels_used_for_action_selection': False,
        'unsupported_originals': 'withhold without modifying, dropping tools or refitting'}
    if local is not None: proof['local_representation'] = local
    if settings: proof['source_field_dispositions'] = settings
    canonical(proof)
    return calls, proof
