"""Deterministic source mask geometry and local slider representation.

TRAINING_RENDERER_MIGRATION_20261023 decision 3: keep original edits, withhold
unsupported originals, and never optimize or approximate a raster into a mask.
Public mask profiles/operators retain their independently defined semantics.
"""
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from action_units_v2 import digest
import local_xmp as lx
from policy_masks_v3 import validate
from radial_model import ellipse_px

VERSION = 'original-local-representation/20261025-v3-colour-disabled-range'
# Existing native UI encodings (mask_probes LOCAL_SCALE): local exposure is
# normalized to four EV, other percent sliders to 100. New normalized tools
# retain the native signed local slider position. No photographic calibration.
SLIDERS = {
    'LocalExposure2012': ('exposure', 'Exposure2012', 4),
    'LocalTemperature': ('wb', 'IncrementalTemperature', 100),
    'LocalTint': ('wb', 'IncrementalTint', 100),
    'LocalContrast2012': ('contrast', 'Contrast2012', 100),
    'LocalHighlights2012': ('highlights', 'Highlights2012', 100),
    'LocalShadows2012': ('shadows', 'Shadows2012', 100),
    'LocalWhites2012': ('whites', 'Whites2012', 100),
    'LocalBlacks2012': ('blacks', 'Blacks2012', 100),
    'LocalTexture': ('texture', 'Texture', 100),
    'LocalSaturation': ('vibsat', 'Saturation', 100),
    'LocalClarity2012': ('clarity', 'amount', 1),
    'LocalDehaze': ('dehaze', 'amount', 1),
    'LocalSharpness': ('sharpen', 'Sharpness', 100),
    'LocalLuminanceNoise': ('nr_luminance', 'LuminanceSmoothing', 100),
}
CURVES = {'MainCurve': 'ToneCurvePV2012', 'RedCurve': 'ToneCurvePV2012Red',
          'GreenCurve': 'ToneCurvePV2012Green', 'BlueCurve': 'ToneCurvePV2012Blue'}


def finite(value):
    if isinstance(value, bool): raise ValueError('boolean local number')
    value = float(value)
    if not math.isfinite(value): raise ValueError('nonfinite original local value')
    return value


def boolean(value):
    if str(value).lower() not in ('true', 'false'):
        raise ValueError('unrecognized original local boolean')
    return str(value).lower() == 'true'


def component(mask, shape):
    common = {'MaskBlendMode','MaskInverted','MaskValue','MaskActive','MaskName','MaskSyncID','MaskVersion'}
    geometry = {'Mask/Gradient': {'ZeroX','ZeroY','FullX','FullY'},
        'Mask/CircularGradient': {'Left','Top','Right','Bottom','Angle','Feather','Version','Flipped','Midpoint','Roundness'},
        'Mask/RangeMask': set(), 'Mask/Aggregate': set(),
        'Mask/Paint': {'Radius','Flow','CenterWeight'}}
    if set(mask['attrs'])-common-geometry.get(mask['what'], set()):
        raise ValueError('unsupported original mask fields')
    attrs = mask['attrs']
    for key in ('MaskActive','MaskInverted'):
        if key in attrs: boolean(attrs[key])
    if finite(attrs.get('MaskBlendMode', 0)) not in (0, 1):
        raise ValueError('unsupported original mask blend mode')
    if mask['what'] == 'Mask/Gradient':
        attrs = mask['attrs']
        spec = {'kind': 'linear', 'zero': [finite(attrs[k]) for k in ('ZeroX','ZeroY')],
                'full': [finite(attrs[k]) for k in ('FullX','FullY')]}
        if mask['inverted']: spec['zero'], spec['full'] = spec['full'], spec['zero']
    elif mask['what'] == 'Mask/CircularGradient':
        attrs = mask['attrs']; height, width = shape
        if finite(attrs.get('Version', 2)) != 2:
            raise ValueError('unsupported original radial version')
        geometry = {key: finite(attrs[key]) for key in ('Left','Top','Right','Bottom')}
        geometry['Angle'] = finite(attrs.get('Angle', 0))
        (cx, cy), (rx, ry), angle = ellipse_px(geometry, width, height)
        spec = {'kind': 'radial', 'center': [cx/width, cy/height],
                'radius': [rx/width, ry/height], 'angle': (math.degrees(angle)+180)%360-180,
                'feather': finite(attrs.get('Feather', 50))/100, 'invert': mask['inverted']}
    elif mask['what'] == 'Mask/RangeMask':
        spec = luminance(mask['range']); spec['invert'] = mask['inverted']
    elif mask['what'] == 'Mask/Aggregate':
        spec = components(mask['children'], shape)
        if mask['inverted']: spec = {**spec, 'invert': not spec.get('invert', False)}
    else:
        raise ValueError('original mask has no direct public representation: '+str(mask['what']))
    # Never clamp coordinates/radii, simplify paths or contour an AI raster.
    return validate(spec)


def brush(strokes):
    dabs = []
    for mask in strokes:
        attrs = mask['attrs']
        allowed = {'MaskBlendMode','MaskInverted','MaskValue','MaskActive','MaskName','MaskSyncID',
                   'MaskVersion','Radius','Flow','CenterWeight'}
        if set(attrs)-allowed or mask['inverted'] or finite(mask['value']) not in (0,1):
            raise ValueError('original brush fields have no direct public representation')
        for key in ('MaskActive','MaskInverted'):
            if key in attrs: boolean(attrs[key])
        radius = finite(attrs.get('Radius', 0)); opacity = finite(attrs.get('Flow', 1))
        hardness = finite(attrs.get('CenterWeight', 0))
        for token in mask['dabs']:
            kind = token[0]
            if kind in {'r','f','h'} and len(token) == 2:
                value = finite(token[1])
                if kind == 'r': radius = value
                elif kind == 'f': opacity = value
                else: hardness = value
            elif kind == 'd' and len(token) == 3:
                dabs.append({'point':[finite(token[1]),finite(token[2])], 'radius':radius,
                    'opacity':opacity, 'hardness':hardness, 'erase':finite(mask['value']) == 0})
            else: raise ValueError('original brush path requires unsupported interpolation: '+str(kind))
    return validate({'kind':'brush','dabs':dabs})


def luminance(native):
    if not native or finite(native.get('Type', 0)) != 2:
        raise ValueError('original non-luminance range has no direct public representation')
    if set(native)-{'Type','LumRange','Invert'} or native.get('Invert', 0) not in (0, 'false', 'False'):
        raise ValueError('unsupported original range fields')
    raw = native.get('LumRange')
    if not isinstance(raw, str): raise ValueError('original luminance range is missing')
    return validate({'kind': 'luminance', 'range': [finite(v) for v in raw.replace(',', ' ').split()]})


def components(masks, shape):
    result = []
    active = [mask for mask in masks if mask['active']]
    index = 0
    while index < len(active):
        mask = active[index]
        if mask['blend'] not in (0, 1): raise ValueError('unsupported original mask blend mode')
        if mask['what'] == 'Mask/Paint':
            end = index+1
            while end < len(active) and active[end]['what'] == 'Mask/Paint': end += 1
            if any(finite(stroke['attrs'].get('MaskBlendMode',0)) != mask['blend'] for stroke in active[index:end]):
                raise ValueError('mixed original brush-run blend modes need an explicit representation')
            spec = brush(active[index:end]); index = end
        else:
            spec = component(mask, shape); index += 1
        # The native canvas starts at zero, even for a first subtraction.
        if not result and mask['blend'] == 1:
            result.append({'mode': 'add', 'spec': {'kind':'linear','zero':[0,0],'full':[1,0],'opacity':0}})
        result.append({'mode': 'subtract' if mask['blend'] == 1 else 'add',
                       'spec': spec})
    if not result: raise ValueError('active original correction has no explicit active geometry')
    if len(result) == 1: return result[0]['spec']
    return validate({'kind': 'combine', 'components': result})


def check_mask_children(node):
    props = lx._props(node); kind = props.get('What')
    allowed = {'Mask/Gradient':set(), 'Mask/CircularGradient':set(),
        'Mask/RangeMask':{'CorrectionRangeMask'}, 'Mask/Aggregate':{'Masks'}, 'Mask/Paint':{'Dabs'}}.get(kind, set())
    for owner in [node]+[child for child in node if child.tag == lx.RDF+'Description']:
        for child in owner:
            if child.tag.startswith(lx.CRS):
                name = child.tag[len(lx.CRS):]
                if name not in allowed and not (len(child)==0 and name in props):
                    raise ValueError('unsupported original mask child: '+name)
    for child in lx._seq(lx._child(node, 'Masks')): check_mask_children(child)


def compile_local(row, xmp, shape, *, native_colour=False):
    if not isinstance(xmp, bytes) or hashlib.sha256(xmp).hexdigest() != row['label']['lr_jpeg_xmp_sha256']:
        raise ValueError('original local serialization needs its hash-verified translated XMP')
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(type(v) is not int or v <= 0 for v in shape)):
        raise ValueError('original local serialization needs verified native source geometry')
    flags = row.get('flags', {})
    if flags.get('framing_matches') is not True or flags.get('needs_homography') is not False:
        raise ValueError('original masks require translated source-frame alignment')
    root = ET.fromstring(xmp)
    top = next((node for node in root.iter(lx.RDF+'Description')
                if any(lx._child(node, group) is not None for group in (*lx.GROUPS,'LensBlur','PointColors'))), None)
    if top is None: raise ValueError('original local XMP description is missing')
    import recipe_renderer as rr
    elements = rr.xmp_elements(xmp.decode('utf-8'))
    placeholders = [call['params'] for call in row['label']['action'] if call['op'] == 'local']
    if len(placeholders) != 1 or placeholders[0] != {'elements': elements}:
        raise ValueError('original local element inventory differs from its XMP')
    inactive = {}
    lens = lx._child(top,'LensBlur')
    if lens is not None:
        attrs = lx._props(lens)
        disabled = 'Active' in attrs and not boolean(attrs['Active'])
        zero = 'BlurAmount' in attrs and finite(attrs['BlurAmount']) == 0
        if disabled or zero:
            inactive['LensBlur'] = {'reason':'original disabled or zero-amount lens blur',
                                    'active':attrs.get('Active'),'blur_amount':attrs.get('BlurAmount')}
    point = lx._child(top,'PointColors')
    if point is not None:
        entries = lx._seq(point)
        tokens = [finite(v) for item in entries for v in (item.text or '').replace(',', ' ').split()]
        if not entries or (tokens and all(v == -1 for v in tokens)):
            inactive['PointColors'] = {'reason':'original empty/unset point-color slots','entries':len(entries)}
    if set(elements)-set(lx.GROUPS)-set(inactive):
        raise ValueError('unsupported original local element; entire pair withheld')
    if set(row['label'].get('local_flags', {}))-set(lx.ENABLE.values()):
        raise ValueError('unsupported original local enable flag')
    top_props = lx._props(top); masks = []; calls = []; records = []
    for group in lx.GROUPS:
        enabled = boolean(top_props.get(lx.ENABLE[group], 'true'))
        for index, node in enumerate(lx._seq(lx._child(top, group))):
            correction = lx._correction(node, group, index); props = lx._props(node)
            # Reject any correction child the parser would otherwise silently omit.
            for owner in [node]+[n for n in node if n.tag == lx.RDF+'Description']:
                for child in owner:
                    if child.tag.startswith(lx.CRS):
                        name = child.tag[len(lx.CRS):]
                        if name not in {'CorrectionMasks','CorrectionRangeMask',*CURVES} and not (len(child)==0 and name in props):
                            raise ValueError('unsupported original local child: '+name)
            active = boolean(props.get('CorrectionActive', 'true'))
            amount = finite(props.get('CorrectionAmount', 1))
            record = {'group': group, 'index': index, 'original_correction_sha256': digest(correction),
                      'panel_enabled': enabled, 'active': active, 'correction_amount': amount}
            records.append(record)
            if not enabled or not active or amount == 0:
                record['status'] = 'original disabled correction retained in provenance'; continue
            for mask_node in lx._seq(lx._child(node, 'CorrectionMasks')): check_mask_children(mask_node)
            controls = {}
            for key, raw in props.items():
                if key.startswith('Local'):
                    value = finite(raw); default = 100 if key == 'LocalCurveRefineSaturation' else 0
                    if value != default: controls[key] = value
                elif key not in lx.META:
                    raise ValueError('unsupported original correction field: '+key)
            if not controls and not correction['curves']:
                record['status'] = 'original neutral correction retained in provenance'; continue
            colour_keys = {'LocalHue', 'LocalToningHue', 'LocalToningSaturation'} if native_colour else set()
            unknown = set(controls)-set(SLIDERS)-colour_keys
            if unknown: raise ValueError('unsupported original local controls: '+','.join(sorted(unknown)))
            name = 'original_'+str(len(masks)).zfill(3)
            spec = components(correction['masks'], shape)
            inactive_range = False
            if native_colour and correction['range'] and finite(correction['range'].get('Type', -1)) == 0:
                # Core §18.2: native Type=0 disables the correction's range
                # modifier. Preserve its complete state; do not synthesize a
                # luminance/colour selection from dormant default parameters.
                allowed = {'Type','Version','ColorAmount','LumMin','LumMax','LumFeather',
                           'DepthMin','DepthMax','DepthFeather'}
                if set(correction['range'])-allowed:
                    raise ValueError('unsupported disabled original range fields')
                for value in correction['range'].values(): finite(value)
                if finite(correction['range'].get('Version', 1)) not in (1, 2):
                    raise ValueError('unsupported disabled original range version')
                inactive_range = True
                record['inactive_range_modifier'] = {'reason': 'explicit original Type=0',
                    'original_fields': correction['range']}
            if correction['range'] and not inactive_range:
                spec = validate({'kind':'combine','components':[{'mode':'add','spec':spec},
                        {'mode':'intersect','spec':luminance(correction['range'])}]})
            by_op = {}
            for key, value in controls.items():
                if key in colour_keys: continue
                op, public_key, scale = SLIDERS[key]
                by_op.setdefault(op, {})[public_key] = value*scale*amount
            if native_colour:
                # Core §18.2: preserve original positions and the parent amount
                # separately. Hue is an angle, never multiplied by opacity.
                if controls.get('LocalHue', 0):
                    by_op['local_hue'] = {'LocalHue': controls['LocalHue'], 'CorrectionAmount': amount}
                if controls.get('LocalToningSaturation', 0):
                    by_op['local_toning'] = {'LocalToningHue': finite(props.get('LocalToningHue', 0)),
                        'LocalToningSaturation': controls['LocalToningSaturation'], 'CorrectionAmount': amount}
                elif controls.get('LocalToningHue', 0):
                    record['inactive_subcontrols'] = {'LocalToningHue': {'value': controls['LocalToningHue'],
                        'reason': 'original toning saturation is zero',
                        'LocalToningSaturation': finite(props.get('LocalToningSaturation', 0))}}
            if correction['curves']:
                if amount != 1 or set(correction['curves'])-set(CURVES):
                    raise ValueError('original local curve/amount has no direct representation')
                by_op['curves'] = {'curves': {CURVES[key]: points for key,points in correction['curves'].items()}}
            masks.append({'op':'mask','params':{'name':name,'spec':spec}})
            calls.extend({'op':op,'params':{**params,'target':name}} for op,params in by_op.items())
            record.update(status='original geometry and slider positions serialized', target=name,
                          original_controls=controls, public_geometry_sha256=digest(spec))
    return masks, calls, {'version': VERSION, 'source_shape': list(shape), 'corrections': records,
        'inactive_original_elements':inactive,
        'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path(lx.__file__), Path(__import__('radial_model').__file__)]},
        'slider_encodings': {key: list(value) for key,value in SLIDERS.items()}, 'raster_approximation_performed': False,
        'photographic_equivalence_claimed': False}
