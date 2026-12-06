"""Research colour-range decoder; qualification is recorded separately in range_results_20261018.json.

weight_map(range_xml, rgb_u8, config) returns float32 HxW selection weights for an ICC-converted sRGB image.
XR1 establishes PointModels = (L, a, b, UI_x, UI_y, flag), NOT (x, y, colour1, colour2, colour3, flag).
Stored colour models are independent of UI positions when flag=0. Unsupported flags fail explicitly.
The image-normalisation/kernel constants are empirical candidates until the held-out report is complete.
"""
import re
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def parse(range_xml):
    """Parse and validate colour-model fields without evaluating XML entities or silently dropping unsupported data."""
    ns = {'crs': 'http://ns.adobe.com/camera-raw-settings/1.0/',
          'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#'}
    text = range_xml.decode() if isinstance(range_xml, bytes) else range_xml
    if '<!DOCTYPE' in text.upper() or '<!ENTITY' in text.upper():
        raise ValueError('XML declarations/entities are not supported')
    root = ET.fromstring('<root ' + ' '.join(f'xmlns:{k}="{v}"' for k,v in ns.items()) + '>' + text + '</root>')
    key = lambda k: '{' + ns['crs'] + '}' + k
    candidates = [e for e in root.iter() if key('Type') in e.attrib and key('SampleType') in e.attrib]
    if len(candidates) != 1:
        raise ValueError('Expected exactly one colour range-mask description')
    e = candidates[0]
    if e.get(key('Type')) != '1':
        raise ValueError('Only colour range masks (Type=1) are supported')
    if e.get(key('Version')) != '3':
        raise NotImplementedError('Only measured Version=3 colour models are supported')
    boolean = e.get(key('Invert'), 'false').lower()
    if boolean not in ('true', 'false'):
        raise ValueError('Invalid range inversion')
    out = {'amount': float(e.get(key('ColorAmount'), '.5')), 'invert': boolean == 'true',
           'sample_type': int(e.get(key('SampleType'))), 'points': [], 'areas': []}
    if not np.isfinite(out['amount']) or not 0 <= out['amount'] <= 1:
        raise ValueError('ColorAmount must be finite in [0,1]')
    def vector(value, size):
        v = [float(s) for s in (value or '').split()]
        if len(v) != size or not np.isfinite(v).all():
            raise ValueError(f'Expected {size} finite sample values')
        return v
    for li in e.findall('crs:PointModels/rdf:Seq/rdf:li', ns):
        v = vector(li.text, 6)
        if v[5] != 0:
            raise NotImplementedError('Nonzero PointModels flags are unqualified (XR1 flag=1 crashed Lightroom)')
        out['points'].append(v)
    if len(out['points']) > 1:
        raise NotImplementedError('Multiple PointModels entries are unqualified; the synthetic probe crashed Lightroom')
    for a in e.findall('crs:AreaModels/rdf:Seq/rdf:li/rdf:Description', ns):
        info = vector(a.get(key('ColorRangeMaskAreaSampleInfo')), 11)
        if info[-1] != 0:
            raise NotImplementedError('Nonzero area-sample flags are unqualified')
        comps = [vector(li.text, 4) for li in a.findall('crs:AreaComponents/rdf:Seq/rdf:li', ns)]
        if not comps or any(v[3] < 0 for v in comps):
            raise ValueError('Area model needs nonnegative-radius colour components')
        out['areas'].append({'info': info, 'comps': comps})
    if out['sample_type'] not in (0, 1):
        raise NotImplementedError('Unknown sample type')
    if (out['sample_type'] == 0 and (not out['points'] or out['areas'])) or (out['sample_type'] == 1 and (not out['areas'] or out['points'])):
        raise ValueError('Sample type does not match its colour-model data')
    return out


# ---------------- per-image normalisation (Adobe patent US 11,223,744, FIG. 3) ----------------
def _stretch(x, lo_p, hi_p, axis_lo, axis_hi):
    lo, hi = (np.percentile(x, [lo_p, hi_p]) if (lo_p, hi_p) != (0, 100) else (x.min(), x.max()))
    return axis_lo + (x - lo) / max(hi - lo, 1e-6) * (axis_hi - axis_lo)


def normalised_lab(rgb_u8, rgb_stretch=True, lab_stretch=True, equalise=True, pct=(0, 100), bins=101,
                   space='srgb'):
    """Image -> (L/100, (a+128)/255, (b+128)/255) after the patent's steps: each RGB channel stretched to full range,
    sRGB -> Lab, each Lab channel stretched to its full range (L 0-100, a/b -128..127), L histogram equalised
    (<= 101 bins). Options switch steps off for model selection."""
    from skimage.color import rgb2lab, xyz2lab
    x = np.asarray(rgb_u8, np.float64) / 255
    if space not in ('srgb', 'd50', 'prophoto'):
        raise ValueError('Unknown candidate colour space')
    d50_matrix = np.array([[.4360747,.3850649,.1430804], [.2225045,.7168786,.0606169],
                          [.0139322,.0971045,.7141733]])
    prophoto_matrix = np.array([[.7976749,.1351917,.0313534], [.2880402,.7118741,.0000857],
                               [0,0,.82521]])
    if space == 'prophoto':
        linear = np.where(x > .04045, ((x+.055)/1.055)**2.4, x/12.92)
        x = np.maximum(linear @ d50_matrix.T @ np.linalg.inv(prophoto_matrix).T, 0)
        x = x**(1/1.8)
    if rgb_stretch == 'linear':
        x = x**1.8 if space == 'prophoto' else np.where(x > .04045, ((x+.055)/1.055)**2.4, x/12.92)
    if rgb_stretch:
        x = np.stack([_stretch(x[..., c], *pct, 0, 1) for c in range(3)], -1).clip(0, 1)
    if rgb_stretch == 'linear':
        x = x**(1/1.8) if space == 'prophoto' else np.where(x > .0031308, 1.055*x**(1/2.4)-.055, 12.92*x)
    if space == 'srgb':
        lab = rgb2lab(x)
    elif space == 'd50':
        linear = np.where(x > .04045, ((x+.055)/1.055)**2.4, x/12.92)
        lab = xyz2lab(linear @ d50_matrix.T, illuminant='D50')
    else:
        lab = xyz2lab(np.maximum(x,0)**1.8 @ prophoto_matrix.T, illuminant='D50')
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    if lab_stretch:
        L, a, b = _stretch(L, *pct, 0, 100).clip(0, 100), _stretch(a, *pct, -128, 127), _stretch(b, *pct, -128, 127)
    if equalise:
        h, e = np.histogram(L, bins=bins, range=(0, 100)); cdf = np.cumsum(h) / h.sum()
        L = np.interp(L, e[1:], cdf * 100)
    return np.stack([L / 100, (a + 128) / 255, (b + 128) / 255], -1)


def model_space(rgb_u8, config):
    n = normalised_lab(rgb_u8, **config.get('normalisation', {}))
    return n * np.asarray(config.get('scale', [1, 1, 1])) + np.asarray(config.get('offset', [0, 0, 0]))


def tube_distance(coords, components, radius_scale=1.):
    """Distance outside the linearly interpolated colour tube (zero inside).

    An analytic one-dimensional minimisation includes changing radii. This also handles repeated centres and single
    components without division by zero; it does not infer image geometry from the stored Lab model.
    """
    c = np.asarray(components, np.float64)
    result = np.full(coords.shape[:-1], np.inf)
    for v in c:
        result = np.minimum(result, np.linalg.norm(coords-v[:3], axis=-1)-radius_scale*v[3])
    for a, b in zip(c[:-1], c[1:]):
        delta = b[:3]-a[:3]
        if np.dot(delta, delta) < 1e-16:
            continue
        length2 = np.dot(delta, delta)
        dr = radius_scale*(b[3]-a[3])
        if dr*dr >= length2:
            continue  # one endpoint ball contains the other, and endpoints were already evaluated
        q = coords-a[:3]
        projection = q @ delta / length2
        perp2 = np.maximum(np.sum(q*q, axis=-1)-projection*projection*length2, 0)
        t = np.clip(projection + dr*np.sqrt(perp2)/np.sqrt(length2*(length2-dr*dr)), 0, 1)
        result = np.minimum(result, np.linalg.norm(q-t[...,None]*delta, axis=-1)-radius_scale*(a[3]+t*(b[3]-a[3])))
    return np.maximum(result, 0)


def weight_map(range_xml, rgb_u8, config=None, *, invert=False):
    """Selection strength in [0,1]. UI positions never change the stored-colour selection for flag=0.

    Area samples are combined by maximum membership. The inner Version=3 crs:Invert field is ignored,
    matching XR2S. Pass the outer wrapper's MaskInverted flag explicitly as invert=True to invert last.
    The original mask wrapper's opacity/active/blend mode is the caller's responsibility.
    """
    if config is None:
        config = json.loads(Path(__file__).with_name('range_model.json').read_text())
    rgb = np.asarray(rgb_u8)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) == 0:
        raise ValueError('Expected a nonempty HxWx3 uint8 sRGB image')
    model = parse(range_xml)
    coords = model_space(rgb, config)
    width = config['width_base'] + config['width_amount']*model['amount']
    if not np.isfinite(width) or width <= 0:
        raise ValueError('Invalid smoothing width')
    distances = [np.linalg.norm(coords-np.asarray(p[:3]), axis=-1) for p in model['points']]
    distances += [tube_distance(coords, a['comps'], config.get('radius_scale', 1.)) for a in model['areas']]
    d = np.minimum.reduce(distances)
    if config['kernel'] == 'gaussian':
        w = np.exp(-.5*(d/width)**2)
    elif config['kernel'] == 'cubic':
        t = np.clip(1-d/width, 0, 1); w=t*t*(3-2*t)
    else:
        raise ValueError('Unknown mask kernel')
    if invert:
        w=1-w
    return np.clip(w, 0, 1).astype(np.float32)
