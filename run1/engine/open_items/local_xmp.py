"""Local corrections of a Lightroom XMP as plain data (exploratory, masked-renderer work, 21 Oct 2026).

Reads the four correction groups Lightroom Classic writes:
  MaskGroupBasedCorrections            the masking panel (LR 11+): one Correction per mask, each with a list of
                                       components (CorrectionMasks) combined in order by MaskBlendMode;
  GradientBasedCorrections, CircularGradientBasedCorrections, PaintBasedCorrections
                                       the pre-11 tools: one mask kind per group, optional CorrectionRangeMask.
Out of scope here and only counted: RetouchAreas / RemoveAreas (heal, remove), PointColors, LensBlur.

parse(xmp) -> [Correction]; every value is kept as written (numbers as float), so the census can count what occurs
and the renderer can decide what it supports. Nothing here interprets geometry or slider units.

Correction: {'group', 'index', 'active', 'amount', 'name', 'sliders': {LocalX: float, non-zero only}, 'all': {..},
             'masks': [Component], 'range': dict | None (legacy CorrectionRangeMask), 'curves': {name: [[x, y], ..]}}
Component:  {'what', 'blend', 'inverted', 'value', 'active', 'attrs', 'children': [Component] (Mask/Aggregate),
             'dabs': [('r', radius) | ('d', x, y) | ('M', x, y) | ('f', flow) | ('h', hardness)] (Mask/Paint), 'range': dict | None,
             'gesture': [Component] (the prompt of an AI object selection; the raster is the mask)}
"""
import re
import xml.etree.ElementTree as ET

RDF = '{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
CRS = '{http://ns.adobe.com/camera-raw-settings/1.0/}'
ET.register_namespace('crs', CRS[1:-1]); ET.register_namespace('rdf', RDF[1:-1])     # range-mask XML snippets keep Adobe's prefixes
GROUPS = ('MaskGroupBasedCorrections', 'GradientBasedCorrections', 'CircularGradientBasedCorrections', 'PaintBasedCorrections')
LEGACY_KIND = {'GradientBasedCorrections': 'Mask/Gradient', 'CircularGradientBasedCorrections': 'Mask/CircularGradient',
               'PaintBasedCorrections': 'Mask/Paint'}
ENABLE = {'MaskGroupBasedCorrections': 'EnableMaskGroupBasedCorrections', 'GradientBasedCorrections': 'EnableGradientBasedCorrections',
          'CircularGradientBasedCorrections': 'EnableCircularGradientBasedCorrections', 'PaintBasedCorrections': 'EnablePaintBasedCorrections'}
# Correction attributes that are bookkeeping, not adjustments.
META = {'What', 'CorrectionAmount', 'CorrectionActive', 'CorrectionName', 'CorrectionSyncID', 'CorrectionReferenceX',
        'CorrectionReferenceY', 'LocalCurveRefineSaturation'}
# LocalCurveRefineSaturation defaults to 100 (no change); every other Local* slider to 0.
SLIDER_DEFAULT = {'LocalCurveRefineSaturation': 100.0}


def _num(v):
    try: return float(str(v).replace('+', ''))
    except (TypeError, ValueError): return v


def _props(el):
    """Attributes of el and of an rdf:Description child (both XMP serialisations), crs: names only, plus simple
    text-only crs: children (crs:X written as elements)."""
    out = {}
    nodes = [el] + [c for c in el if c.tag == RDF + 'Description']
    for n in nodes:
        for k, v in n.attrib.items():
            if k.startswith(CRS): out[k[len(CRS):]] = v
        for c in n:
            if c.tag.startswith(CRS) and len(c) == 0 and (c.text or '').strip(): out.setdefault(c.tag[len(CRS):], c.text.strip())
    return out


def _child(el, name):
    """The crs:name child of el or of its rdf:Description."""
    for n in [el] + [c for c in el if c.tag == RDF + 'Description']:
        c = n.find(CRS + name)
        if c is not None: return c
    return None


def _seq(el):
    """rdf:li items of el's rdf:Seq (or rdf:Bag)."""
    if el is None: return []
    s = el.find(RDF + 'Seq')
    if s is None: s = el.find(RDF + 'Bag')
    return list(s) if s is not None else []


def _range(el):
    if el is None: return None
    r = {k: _num(v) for k, v in _props(el).items()}
    pm = _child(el, 'PointModels')
    if pm is not None: r['PointModels'] = [[float(x) for x in (li.text or '').split()] for li in _seq(pm)]
    return r


def _component(li, legacy_kind=None):
    p = _props(li); what = p.get('What') or legacy_kind
    c = {'what': what, 'blend': int(_num(p.get('MaskBlendMode', 0)) or 0), 'inverted': str(p.get('MaskInverted', 'false')).lower() == 'true',
         'value': _num(p.get('MaskValue', 1)), 'active': str(p.get('MaskActive', 'true')).lower() != 'false',
         'attrs': {k: _num(v) for k, v in p.items() if k not in ('What',)}, 'children': [], 'dabs': [], 'range': None, 'gesture': []}
    if what == 'Mask/Aggregate':
        c['children'] = [_component(x) for x in _seq(_child(li, 'Masks'))]
    if what == 'Mask/Paint':
        for x in _seq(_child(li, 'Dabs')):
            t = (x.text or '').split()
            if not t: continue
            if t[0] in ('d', 'M') and len(t) >= 3: c['dabs'].append((t[0], float(t[1]), float(t[2])))
            elif t[0] == 'r' and len(t) >= 2: c['dabs'].append(('r', float(t[1])))
            else: c['dabs'].append(tuple(t))
    if what == 'Mask/RangeMask':
        rm = _child(li, 'CorrectionRangeMask'); c['range'] = _range(rm)
        if rm is not None: c['range_xml'] = ET.tostring(rm, encoding='unicode')
    g = _child(li, 'Gesture')
    if g is not None: c['gesture'] = [_component(x) for x in _seq(g)]
    pts = _child(li, 'Points')
    if pts is not None: c['points'] = [(_num(_props(x).get('X')), _num(_props(x).get('Y'))) for x in _seq(pts)]
    return c


def _curve(el):
    return [[float(v) for v in (li.text or '').split(',')] for li in _seq(el)]


def _correction(li, group, index):
    p = _props(li); kind = LEGACY_KIND.get(group)
    allv = {k: _num(v) for k, v in p.items() if k not in META}
    sliders = {k: v for k, v in allv.items() if k.startswith('Local') and isinstance(v, float) and abs(v - SLIDER_DEFAULT.get(k, 0.0)) > 1e-9}
    if 'LocalCurveRefineSaturation' in p and abs(_num(p['LocalCurveRefineSaturation']) - 100) > 1e-9:
        sliders['LocalCurveRefineSaturation'] = _num(p['LocalCurveRefineSaturation'])
    curves = {}
    for n in [li] + [c for c in li if c.tag == RDF + 'Description']:
        for c in n:
            nm = c.tag[len(CRS):] if c.tag.startswith(CRS) else ''
            if nm.endswith('Curve') or 'Curve' in nm and nm not in ('LocalCurveRefineSaturation',):
                pts = _curve(c)
                if pts: curves[nm] = pts
    masks = [_component(x, kind) for x in _seq(_child(li, 'CorrectionMasks'))]
    return {'group': group, 'index': index, 'active': str(p.get('CorrectionActive', 'true')).lower() != 'false',
            'amount': _num(p.get('CorrectionAmount', 1)), 'name': p.get('CorrectionName'), 'sliders': sliders, 'all': allv,
            'masks': masks, 'range': _range(_child(li, 'CorrectionRangeMask')), 'curves': curves,
            'point_colors': bool(_child(li, 'LocalPointColors') is not None and _seq(_child(li, 'LocalPointColors')))}


def top_description(root):
    for d in root.iter(RDF + 'Description'):
        if any(k.startswith(CRS) for k in d.attrib): return d
    return None


def parse(xmp):
    """[Correction] in group order, then document order. xmp: bytes or str of a whole packet."""
    root = ET.fromstring(xmp.encode('utf-8') if isinstance(xmp, str) else xmp)
    top = top_description(root)
    if top is None: return []
    out = []
    for g in GROUPS:
        el = top.find(CRS + g)
        for i, li in enumerate(_seq(el)): out.append(_correction(li, g, i))
    return out


def enabled_groups(xmp):
    """{group: bool}: the panel's Enable* flag (default on)."""
    root = ET.fromstring(xmp.encode('utf-8') if isinstance(xmp, str) else xmp); top = top_description(root)
    a = {k[len(CRS):]: v for k, v in (top.attrib.items() if top is not None else []) if k.startswith(CRS)}
    return {g: str(a.get(f, 'True')) != 'False' for g, f in ENABLE.items()}


def leaves(c):
    """Every component of a correction, Aggregate children flattened, with its depth path."""
    out = []
    def walk(ms, path):
        for m in ms:
            out.append((path, m))
            if m['children']: walk(m['children'], path + (m['what'],))
    walk(c['masks'], ())
    return out


def kind_of(m):
    """A short kind label for a component: ai:<subtype>/<category>, linear, radial, brush, range:<type>, aggregate."""
    w = m['what'] or '?'
    if w == 'Mask/Image':
        a = m['attrs']; st = a.get('MaskSubType'); cat = a.get('MaskSubCategoryID')
        return f"ai:{int(st) if isinstance(st, float) else st}" + (f"/{int(cat) if isinstance(cat, float) else cat}" if cat is not None else '')
    if w == 'Mask/RangeMask':
        t = (m['range'] or {}).get('Type'); return f"range:{int(t) if isinstance(t, float) else t}"
    return {'Mask/Gradient': 'linear', 'Mask/CircularGradient': 'radial', 'Mask/Paint': 'brush', 'Mask/Aggregate': 'aggregate'}.get(w, w)
