"""Lightroom renders for the JPEG-path tools not yet implemented (X batch): colour, curve, finishing and detail tools.

Test photos (raw proxy = truth, before JPEG = Lightroom's own JPEG path, the yardstick): the 8 O-batch pilot photos
plus 8 T4 corpus photos (seeded; before JPEG aligned with the raw no-op; no known duplicates). Each test photo gets
fixed slider levels for the single-slider tools and settings drawn from held-out recipes for the multi-slider ones.
Training photos (raw only; input = Lightroom's own no-op render, which T3/T4 already have): 64 further T3/T4
photos with random settings per tool family, drawn from training-pool recipes or uniformly.

Recipes are split by family (sha256(family_id) % 4 == 0 -> test pool), so no test setting comes from a family
whose recipes trained the operators. WB: raw = Custom at the proxy's as-shot white shifted by (dmired, dtint); JPEG
= translate.py's D50-relative rule. Sharpening: raw absolute, JPEG the increase over the raw default of 40.

Job inputs live on the internal disk (JOBS); the bridge exports next to them (JOBS/processed). Usage: tools_check.py
"""
import hashlib, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PILOT, SSD, case_files, jpeg_packet, dng_packet
from dng_wb import CameraProfile, read_dng_tags
from translate import K_D50, TINT_D50, RAW_DEFAULT_SHARPNESS
from xmp_edit import set_attrs, minimal_packet, remove_element
from xmp_fields import top_level
from mask_check import with_children

JOBS = Path('/path/to/lr_x_20261018/jobs')
COLOURS = ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')
HSL = {p: [f'{p}Adjustment{c}' for c in COLOURS] for p in ('Hue', 'Saturation', 'Luminance')}
GRADE = ['SplitToningShadowHue', 'SplitToningShadowSaturation', 'SplitToningHighlightHue', 'SplitToningHighlightSaturation',
         'SplitToningBalance', 'ColorGradeMidtoneHue', 'ColorGradeMidtoneSat', 'ColorGradeShadowLum', 'ColorGradeMidtoneLum',
         'ColorGradeHighlightLum', 'ColorGradeGlobalHue', 'ColorGradeGlobalSat', 'ColorGradeGlobalLum', 'ColorGradeBlending']
CALIB = ['ShadowTint', 'RedHue', 'RedSaturation', 'GreenHue', 'GreenSaturation', 'BlueHue', 'BlueSaturation']
MIXER = [f'GrayMixer{c}' for c in COLOURS]
PARAM = ['ParametricShadows', 'ParametricDarks', 'ParametricLights', 'ParametricHighlights',
         'ParametricShadowSplit', 'ParametricMidtoneSplit', 'ParametricHighlightSplit']
VIGN = ['PostCropVignetteAmount', 'PostCropVignetteMidpoint', 'PostCropVignetteFeather', 'PostCropVignetteRoundness',
        'PostCropVignetteStyle', 'PostCropVignetteHighlightContrast']
GRAIN = ['GrainAmount', 'GrainSize', 'GrainFrequency']
CURVES = ['ToneCurvePV2012', 'ToneCurvePV2012Red', 'ToneCurvePV2012Green', 'ToneCurvePV2012Blue']
TEST_LOOKS = ('Modern 06', 'Artistic 05')


def num(s):
    try: return float(s)
    except (TypeError, ValueError): return None


def fmt(k, v):
    return v if isinstance(v, str) else (f'{v:+.0f}' if k not in ('SharpenRadius',) else f'{v:+.1f}')


# ---------------- recipe pools ----------------
def recipe_pools():
    """family -> list of setting dicts per tool family, split into train/test pools by family hash."""
    pools = {'train': {}, 'test': {}}
    looks = {}
    for d in sorted((PILOT / 'data/assets').iterdir()):
        f = d / 'edit_settings.xmp'
        if not f.exists(): continue
        raw = f.read_bytes(); text = raw.decode('utf-8', 'replace')
        look = re.search(r'<crs:Look>.*?</crs:Look>', text, re.S)
        if look:
            name = re.search(r'crs:Name="([^"]*)"', look.group(0)).group(1)
            if name in TEST_LOOKS and name not in looks: looks[name] = look.group(0)
        top = remove_element(raw, 'Look').decode('utf-8', 'replace')
        A = top_level(top.encode('utf-8'))
        rec = json.loads((PILOT / 'data/records' / f'{d.name}.json').read_text())
        side = 'test' if int(hashlib.sha256(rec['family_id'].encode()).hexdigest()[:8], 16) % 4 == 0 else 'train'
        pool_add(pools[side], A, top)
    return pools, looks


def pool_add(P, A, top):
    """Add one recipe's colour, curve and finishing settings to a pool. A: top_level() of the packet without its Look
    element; top: that packet as text (for the curve sequences)."""
    def vec(keys): return {k: num(A.get(k)) or 0.0 for k in keys}
    for p, keys in HSL.items():
        v = vec(keys)
        if any(v.values()): P.setdefault(f'hsl_{p}', []).append(v)
    v = {k: num(A.get(k)) or 0.0 for k in GRADE}
    if any(v[k] for k in ('SplitToningShadowSaturation', 'SplitToningHighlightSaturation', 'ColorGradeMidtoneSat', 'ColorGradeGlobalSat',
                           'ColorGradeShadowLum', 'ColorGradeMidtoneLum', 'ColorGradeHighlightLum', 'ColorGradeGlobalLum')):
        if not num(A.get('ColorGradeBlending')): v['ColorGradeBlending'] = 50.0
        P.setdefault('grade', []).append(v)
    v = vec(CALIB)
    if any(v.values()): P.setdefault('calib', []).append(v)
    if A.get('ConvertToGrayscale') == 'True':
        P.setdefault('bw', []).append(vec(MIXER))
    curves = {}
    for c in CURVES:
        m = re.search(r'<crs:%s>\s*<rdf:Seq>(.*?)</rdf:Seq>' % c, top, re.S)
        if m:
            pts = [tuple(int(float(t)) for t in li.split(',')) for li in re.findall(r'<rdf:li>([^<]*)</rdf:li>', m.group(1))]
            if pts != [(0, 0), (255, 255)]: curves[c] = pts
    if curves: P.setdefault('curve_rgb' if set(curves) - {'ToneCurvePV2012'} else 'curve_master', []).append(curves)
    v = {k: num(A.get(k)) or 0.0 for k in PARAM[:4]}
    v.update({k: num(A.get(k)) if num(A.get(k)) is not None else d for k, d in zip(PARAM[4:], (25, 50, 75))})
    if any(v[k] for k in PARAM[:4]): P.setdefault('param', []).append(v)
    v = {k: num(A.get(k)) for k in VIGN}
    if v['PostCropVignetteAmount']: P.setdefault('vignette', []).append({k: (x if x is not None else {'PostCropVignetteMidpoint': 50, 'PostCropVignetteFeather': 50, 'PostCropVignetteRoundness': 0, 'PostCropVignetteStyle': 1, 'PostCropVignetteHighlightContrast': 0}[k]) for k, x in v.items()})
    v = {k: num(A.get(k)) for k in GRAIN}
    if v['GrainAmount']: P.setdefault('grain', []).append({'GrainAmount': v['GrainAmount'], 'GrainSize': v['GrainSize'] if v['GrainSize'] is not None else 25, 'GrainFrequency': v['GrainFrequency'] if v['GrainFrequency'] is not None else 50})
    v = {k: num(A.get(k)) for k in ('Vibrance', 'Saturation')}
    if any(v.values()): P.setdefault('vibsat', []).append({k: x or 0.0 for k, x in v.items()})


# ---------------- setting -> (attrs, children) ----------------
def curve_children(curves):
    out = ''
    for c in CURVES:
        pts = curves.get(c, [(0, 0), (255, 255)])
        out += f'<crs:{c}><rdf:Seq>' + ''.join(f'<rdf:li>{x}, {y}</rdf:li>' for x, y in pts) + f'</rdf:Seq></crs:{c}>'
    return out


def jitter_curve(curves, rng):
    """A training curve: a recipe curve with its interior points perturbed (endpoints kept, x order kept)."""
    out = {}
    for c, pts in curves.items():
        new = [pts[0]]
        for x, y in pts[1:-1]:
            new.append((x, int(min(255, max(0, y + rng.gauss(0, 6))))))
        new.append(pts[-1]); xs = [p[0] for p in new]
        out[c] = new if xs == sorted(set(xs)) else pts
    return out


def sample(family, pool, rng, train):
    """One setting for a tool family: (label, attrs dict, children xml or '')."""
    P = pool
    if family == 'vibsat':
        if rng.random() < 0.5: s = dict(rng.choice(P['vibsat']))
        else: s = {'Vibrance': rng.uniform(-100, 100), 'Saturation': rng.uniform(-100, 100)}
        r = rng.random()
        if r < 1 / 3: s['Saturation'] = 0.0
        elif r < 2 / 3: s['Vibrance'] = 0.0
        return 'vibsat', {k: round(v) for k, v in s.items()}, ''
    if family == 'hsl':
        parts = rng.choice([('Hue',), ('Saturation',), ('Luminance',), ('Hue', 'Saturation', 'Luminance')])
        s = {}
        for p in parts:
            if rng.random() < 0.75: s.update(rng.choice(P[f'hsl_{p}']))
            else:
                for k in rng.sample(HSL[p], rng.randint(1, 4)): s[k] = rng.uniform(-100, 100)
        g = rng.uniform(0.6, 1.4)
        return 'hsl', {k: round(max(-100, min(100, v * g))) for k, v in s.items()}, ''
    if family == 'grade':
        if rng.random() < 0.7: s = dict(rng.choice(P['grade']))
        else:
            s = {k: 0.0 for k in GRADE}; s['ColorGradeBlending'] = rng.choice([50, 50, 100, rng.uniform(0, 100)])
            for w in rng.sample(['Shadow', 'Midtone', 'Highlight', 'Global'], rng.randint(1, 3)):
                hk, sk = {'Shadow': ('SplitToningShadowHue', 'SplitToningShadowSaturation'), 'Highlight': ('SplitToningHighlightHue', 'SplitToningHighlightSaturation'),
                          'Midtone': ('ColorGradeMidtoneHue', 'ColorGradeMidtoneSat'), 'Global': ('ColorGradeGlobalHue', 'ColorGradeGlobalSat')}[w]
                s[hk] = rng.uniform(0, 359); s[sk] = rng.uniform(5, 60)
                if rng.random() < 0.4: s[f'ColorGrade{w}Lum'] = rng.uniform(-60, 60)
            s['SplitToningBalance'] = rng.choice([0, 0, rng.uniform(-100, 100)])
        return 'grade', {k: round(v) for k, v in s.items()}, ''
    if family == 'calib':
        if rng.random() < 0.6: s = dict(rng.choice(P['calib']))
        else: s = {k: (rng.uniform(-60, 60) if rng.random() < 0.4 else 0.0) for k in CALIB}
        return 'calib', {k: round(v) for k, v in s.items()}, ''
    if family == 'bw':
        if rng.random() < 0.6: s = dict(rng.choice(P['bw']))
        else: s = {k: rng.uniform(-60, 60) for k in MIXER}
        return 'bw', {'ConvertToGrayscale': 'True', **{k: round(v) for k, v in s.items()}}, ''
    if family == 'curve':
        kind = rng.choice(['curve_master', 'curve_rgb', 'param'])
        if kind == 'param':
            s = dict(rng.choice(P['param'])) if rng.random() < 0.6 else {k: rng.uniform(-60, 60) for k in PARAM[:4]}
            for k, d in zip(PARAM[4:], (25, 50, 75)): s[k] = s.get(k) if s.get(k) is not None else d
            if train and rng.random() < 0.3:
                s['ParametricShadowSplit'], s['ParametricMidtoneSplit'], s['ParametricHighlightSplit'] = sorted(rng.sample(range(10, 91), 3))
            return 'param', {k: round(v) for k, v in s.items()}, ''
        cur = rng.choice(P[kind]); cur = jitter_curve(cur, rng) if train else cur
        return kind, {'ToneCurveName2012': 'Custom'}, curve_children(cur)
    if family == 'vignette':
        s = dict(rng.choice(P['vignette']))
        if rng.random() < 0.5:
            s['PostCropVignetteAmount'] = rng.choice([rng.uniform(-100, -5), rng.uniform(5, 60)])
            s['PostCropVignetteMidpoint'] = rng.uniform(0, 100); s['PostCropVignetteFeather'] = rng.uniform(0, 100)
            s['PostCropVignetteRoundness'] = rng.uniform(-100, 100); s['PostCropVignetteHighlightContrast'] = rng.choice([0, rng.uniform(0, 100)])
        s['PostCropVignetteStyle'] = 1
        return 'vignette', {k: round(v) for k, v in s.items()}, ''
    if family == 'grain':
        s = dict(rng.choice(P['grain'])) if rng.random() < 0.6 else {'GrainAmount': rng.uniform(5, 100), 'GrainSize': rng.uniform(5, 80), 'GrainFrequency': rng.uniform(10, 100)}
        return 'grain', {k: round(v) for k, v in s.items()}, ''
    if family == 'sharpen':
        s = {'Sharpness': rng.choice([55, 70, 85, 100, 130]), 'SharpenRadius': rng.choice([0.7, 1.0, 1.0, 1.5, 2.0]),
             'SharpenDetail': rng.choice([10, 25, 25, 50, 80]), 'SharpenEdgeMasking': rng.choice([0, 0, 30, 60])}
        return 'sharpen', s, ''
    if family == 'wb':
        return 'wb', {'dmired': round(rng.uniform(-60, 60)), 'dtint': round(rng.uniform(-25, 25))}, ''
    raise KeyError(family)


def raw_settings(label, s, as_shot):
    s = dict(s)
    if label == 'wb':
        k0, t0 = as_shot
        return {'WhiteBalance': 'Custom', 'Temperature': f'{1e6 / (1e6 / k0 + s["dmired"]):.0f}', 'Tint': f'{t0 + s["dtint"]:+.0f}'}
    if label == 'sharpen':
        return {'Sharpness': f'{s["Sharpness"]:.0f}', 'SharpenRadius': f'{s["SharpenRadius"]:+.1f}',
                'SharpenDetail': f'{s["SharpenDetail"]:.0f}', 'SharpenEdgeMasking': f'{s["SharpenEdgeMasking"]:.0f}'}
    return {k: fmt(k, v) for k, v in s.items() if k not in ('curves', 'look')}


def jpg_settings(label, s):
    if label == 'wb':
        return {'WhiteBalance': 'Custom', 'Temperature': f'{1e6 / (1e6 / K_D50 + s["dmired"]):.0f}', 'Tint': f'{TINT_D50 + s["dtint"]:+.0f}'}
    if label == 'sharpen':
        return {'Sharpness': f'{max(0.0, s["Sharpness"] - RAW_DEFAULT_SHARPNESS):.0f}', 'SharpenRadius': f'{s["SharpenRadius"]:+.1f}',
                'SharpenDetail': f'{s["SharpenDetail"]:.0f}', 'SharpenEdgeMasking': f'{s["SharpenEdgeMasking"]:.0f}'}
    return {'WhiteBalance': 'As Shot', **{k: fmt(k, v) for k, v in s.items() if k not in ('curves', 'look')}}


# ---------------- photos ----------------
def photo(batch, aid):
    if batch == 'O':
        f = case_files(aid); return {'proxy': f['proxy'], 'proxy_path': f['proxy_path'], 'before_xmp': f['before_xmp'], 'before_jpg': f['before_jpg']}
    d = SSD / 'tone_cases' / aid
    bj = d / 'preview_before.jpg'
    return {'proxy': (d / 'proxy.dng').read_bytes(), 'proxy_path': d / 'proxy.dng', 'before_xmp': (d / 'preview_before_settings.xmp').read_bytes(),
            'before_jpg': bj.read_bytes() if bj.exists() else None}


def noop_renders():
    out = {}
    for b in ('O', 'T3', 'T4'):
        jobs = json.loads((SSD / 'jobs' / f'{b}_manifest.json').read_text())['jobs']; rec = json.loads((SSD / 'out' / f'{b}_manifest_receipts.json').read_text())
        for j in jobs:
            if j['op'] == 'noop' and j['job'] in rec: out[(b, j['asset'], j['domain'])] = rec[j['job']]['output']
    return out


def aligned(before_jpg, noop_path):
    import io
    import numpy as np
    from PIL import Image
    a, b = Image.open(io.BytesIO(before_jpg)).convert('L'), Image.open(noop_path).convert('L')
    if abs(a.width / a.height - b.width / b.height) > 0.02 * b.width / b.height: return False
    x, y = (np.asarray(im.resize((32, 32), Image.BILINEAR), float).ravel() for im in (a, b))
    return float(np.corrcoef(x, y)[0, 1]) > 0.97


def choose_photos(noop):
    clusters = json.loads(Path(__file__).with_name('tone_net_dup_clusters.json').read_text())['cluster']
    size = {}
    for c in clusters.values(): size[c] = size.get(c, 0) + 1
    solo = lambda b, a: size.get(clusters.get(f'{b}_{a[:8]}'), 1) == 1
    O = json.loads((SSD / 'jobs' / 'O_manifest.json').read_text())['images']
    T4 = [a for a in json.loads((SSD / 'jobs' / 'T4_manifest.json').read_text())['images'] if ('T4', a, 'raw') in noop and solo('T4', a)]
    T3 = [a for a in json.loads((SSD / 'jobs' / 'T3_manifest.json').read_text())['images'] if ('T3', a, 'raw') in noop and solo('T3', a)]
    rng = random.Random(20261018); cand = T4[:]; rng.shuffle(cand)
    test_t4 = []
    for a in cand:
        bj = SSD / 'tone_cases' / a / 'preview_before.jpg'
        if bj.exists() and aligned(bj.read_bytes(), noop[('T4', a, 'raw')]): test_t4.append(a)
        if len(test_t4) == 8: break
    rest = [('T3', a) for a in T3] + [('T4', a) for a in cand if a not in test_t4]
    rng.shuffle(rest)
    return [('O', a) for a in O] + [('T4', a) for a in test_t4], rest[:64]


# ---------------- jobs ----------------
def write(name, data):
    p = JOBS / name
    if p.exists(): assert p.read_bytes() == data, f'job input changed: {p}'
    else: p.write_bytes(data)
    return p


def main():
    JOBS.mkdir(parents=True, exist_ok=True)
    pools, looks = recipe_pools()
    noop = noop_renders(); test, train = choose_photos(noop)
    jobs = []
    def add(name, data, **kw):
        p = write(name, data); jobs.append({'job': p.name, 'path': str(p), **kw})
    def render_pair(tag, ph, label, s, children, batch, aid, as_shot, split, both):
        rx = set_attrs(ph['before_xmp'], raw_settings(label, s, as_shot))
        if children: rx = with_children(rx, children)
        add(f'X{split}_{tag}_raw.dng', dng_packet(ph['proxy'], rx), batch=batch, asset=aid, domain='raw', tool=label, setting=s, split=split)
        if both:
            jx = minimal_packet(jpg_settings(label, s))
            if children: jx = with_children(jx, children)
            add(f'X{split}_{tag}_jpg.jpg', jpeg_packet(ph['before_jpg'], jx)[0], batch=batch, asset=aid, domain='jpg', tool=label, setting=s, split=split)
    # test photos: fixed levels + held-out recipe draws, raw and JPEG
    for batch, aid in test:
        ph = photo(batch, aid); as_shot = CameraProfile(read_dng_tags(ph['proxy_path'])).as_shot()[1]; t = aid[:8]
        rng = random.Random(f'test-{aid}')
        if batch == 'T4':
            add(f'XT_{t}_noop_jpg.jpg', jpeg_packet(ph['before_jpg'], minimal_packet({'WhiteBalance': 'As Shot'}))[0], batch=batch, asset=aid, domain='jpg', tool='noop', setting={}, split='T')
        fixed = ([('vibrance', {'Vibrance': v}) for v in (-50, 25, 50, 100)] + [('saturation', {'Saturation': v}) for v in (-50, -25, 25, 50)] +
                 [('dehaze', {'Dehaze': v}) for v in (-40, -20, 20, 40, 70)] +
                 [('vignette', {'PostCropVignetteAmount': -40, 'PostCropVignetteMidpoint': 50, 'PostCropVignetteFeather': 50, 'PostCropVignetteRoundness': 0, 'PostCropVignetteStyle': 1, 'PostCropVignetteHighlightContrast': 0})] +
                 [('grain', {'GrainAmount': 50, 'GrainSize': 25, 'GrainFrequency': 50})] +
                 [('wb', {'dmired': dm, 'dtint': dt}) for dm, dt in ((-30, 0), (30, 0), (0, 15))] +
                 [('sharpen', {'Sharpness': s, 'SharpenRadius': 1.0, 'SharpenDetail': 25, 'SharpenEdgeMasking': 0}) for s in (70, 100)])
        k = 0
        for label, s in fixed:
            render_pair(f'{t}_{k:02d}', ph, label, s, '', batch, aid, as_shot, 'T', True); k += 1
        for p in ('Hue', 'Saturation', 'Luminance'):
            render_pair(f'{t}_{k:02d}', ph, f'hsl_{p.lower()}', rng.choice(pools['test'][f'hsl_{p}']), '', batch, aid, as_shot, 'T', True); k += 1
        for kind in ('curve_master', 'curve_rgb'):
            cur = rng.choice(pools['test'][kind]); render_pair(f'{t}_{k:02d}', ph, kind, {'ToneCurveName2012': 'Custom', 'curves': cur}, curve_children(cur), batch, aid, as_shot, 'T', True); k += 1
        s = dict(rng.choice(pools['test']['param']))
        for kk, d in zip(PARAM[4:], (25, 50, 75)): s[kk] = s.get(kk) if s.get(kk) is not None else d
        render_pair(f'{t}_{k:02d}', ph, 'param', {kk: round(v) for kk, v in s.items()}, '', batch, aid, as_shot, 'T', True); k += 1
        for _ in range(2):
            render_pair(f'{t}_{k:02d}', ph, 'grade', {kk: round(v) for kk, v in rng.choice(pools['test']['grade']).items()}, '', batch, aid, as_shot, 'T', True); k += 1
        for fam in ('calib', 'bw', 'vignette', 'grain'):
            label, s, ch = sample(fam, pools['test'], rng, train=False)
            if fam == 'vignette': s = {kk: round(v) for kk, v in rng.choice(pools['test']['vignette']).items()}; s['PostCropVignetteStyle'] = 1
            if fam == 'grain': s = {kk: round(v) for kk, v in rng.choice(pools['test']['grain']).items()}
            if fam == 'calib': s = {kk: round(v) for kk, v in rng.choice(pools['test']['calib']).items()}
            if fam == 'bw': s = {'ConvertToGrayscale': 'True', **{kk: round(v) for kk, v in rng.choice(pools['test']['bw']).items()}}
            render_pair(f'{t}_{k:02d}', ph, label, s, '', batch, aid, as_shot, 'T', True); k += 1
        for name in TEST_LOOKS:
            render_pair(f'{t}_{k:02d}', ph, 'look', {'look': name}, looks[name], batch, aid, as_shot, 'T', True); k += 1
    # training photos: raw only
    for i, (batch, aid) in enumerate(train):
        ph = photo(batch, aid); as_shot = CameraProfile(read_dng_tags(ph['proxy_path'])).as_shot()[1]; t = aid[:8]
        rng = random.Random(f'train-{aid}'); k = 0
        fams = ['vibsat'] * 3 + ['hsl'] * 4 + ['grade'] * 3 + ['calib', 'bw'] + ['curve'] * 2 + ['wb'] * 2 + ['vignette'] * 2
        fams += ['grain'] * 3 if i < 12 else []
        fams += ['sharpen'] * 3 if i < 20 else []
        for fam in fams:
            label, s, ch = sample(fam, pools['train'], rng, train=True)
            if ch: s = {**s, 'curves': re.findall(r'<crs:(\w+)><rdf:Seq>(.*?)</rdf:Seq>', ch)}
            render_pair(f'{t}_{k:02d}', ph, label, s, ch, batch, aid, as_shot, 'R', False); k += 1
        if i < 32:
            for v in (-40, -20, 20, 40, 70, 100):
                render_pair(f'{t}_{k:02d}', ph, 'dehaze', {'Dehaze': v}, '', batch, aid, as_shot, 'R', False); k += 1
    man = {'test': [list(x) for x in test], 'train': [list(x) for x in train], 'noop': {f'{b}|{a}|{d}': p for (b, a, d), p in noop.items()
           if (b, a) in set(test) | set(train)}, 'jobs': jobs}
    (SSD / 'jobs' / 'X_manifest.json').write_text(json.dumps(man, indent=1))
    print(len(test), 'test photos,', len(train), 'train photos,', len(jobs), 'jobs;', {k: len(v) for k, v in pools['test'].items()})


def controls():
    """X2: bases for the two tools whose raw-path settings are not a pure delta. On the pilot photo the raw render with
    explicit sharpening fields moved low-frequency colour identically at Sharpness 70 and 100 (mean dL* -0.7, db* +1.35),
    so writing those fields changes more than sharpening: base = explicit defaults (40, radius 1, detail 25, masking 0).
    WB: base = Custom at the as-shot white computed from the DNG tags (dng_wb, ~5 K), so its own error is not scored;
    JPEG base = Custom at D50 (translate.py's zero shift)."""
    man = json.loads((SSD / 'jobs' / 'X_manifest.json').read_text()); jobs = []
    def add(name, data, **kw):
        p = write(name, data); jobs.append({'job': p.name, 'path': str(p), **kw})
    sharp0 = {'Sharpness': 40, 'SharpenRadius': 1.0, 'SharpenDetail': 25, 'SharpenEdgeMasking': 0}
    for split, photos in (('T', man['test']), ('R', man['train'])):
        for batch, aid in photos:
            tools = {j['tool'] for j in man['jobs'] if j['asset'] == aid}
            ph = photo(batch, aid); as_shot = CameraProfile(read_dng_tags(ph['proxy_path'])).as_shot()[1]; t = aid[:8]
            if 'sharpen' in tools:
                add(f'X2{split}_{t}_sharp0_raw.dng', dng_packet(ph['proxy'], set_attrs(ph['before_xmp'], raw_settings('sharpen', sharp0, as_shot))),
                    batch=batch, asset=aid, domain='raw', tool='sharpen_base', setting=sharp0, split=split)
            if 'wb' in tools:
                add(f'X2{split}_{t}_wb0_raw.dng', dng_packet(ph['proxy'], set_attrs(ph['before_xmp'], raw_settings('wb', {'dmired': 0, 'dtint': 0}, as_shot))),
                    batch=batch, asset=aid, domain='raw', tool='wb_base', setting={'dmired': 0, 'dtint': 0}, split=split)
                if split == 'T':
                    add(f'X2{split}_{t}_wb0_jpg.jpg', jpeg_packet(ph['before_jpg'], minimal_packet(jpg_settings('wb', {'dmired': 0, 'dtint': 0})))[0],
                        batch=batch, asset=aid, domain='jpg', tool='wb_base', setting={'dmired': 0, 'dtint': 0}, split=split)
    (SSD / 'jobs' / 'X2_manifest.json').write_text(json.dumps({'test': man['test'], 'train': man['train'], 'noop': man['noop'], 'jobs': jobs}, indent=1))
    print(len(jobs), 'X2 jobs')


LOCAL_ZERO = ['LocalExposure', 'LocalHue', 'LocalSaturation', 'LocalContrast', 'LocalClarity', 'LocalSharpness', 'LocalBrightness',
              'LocalToningHue', 'LocalToningSaturation', 'LocalExposure2012', 'LocalContrast2012', 'LocalHighlights2012', 'LocalShadows2012',
              'LocalWhites2012', 'LocalBlacks2012', 'LocalClarity2012', 'LocalDehaze', 'LocalLuminanceNoise', 'LocalMoire', 'LocalDefringe',
              'LocalTemperature', 'LocalTint', 'LocalTexture', 'LocalGrain']


def correction(mask_xml, exposure=0.375):
    """Local values are normalised to [-1, 1] (mask_check.py's +1 EV marker writes 0.25); 0.375 = +1.5 EV. An
    out-of-range value (the first X3 run wrote 1.5) makes Lightroom drop the correction silently."""
    attrs = ' '.join(f'crs:{k}="{exposure if k == "LocalExposure2012" else 0}"' for k in LOCAL_ZERO)
    return ('<crs:MaskGroupBasedCorrections><rdf:Seq><rdf:li><rdf:Description crs:What="Correction" crs:CorrectionAmount="1" '
            'crs:CorrectionActive="true" crs:CorrectionName="Mask 1" crs:CorrectionSyncID="A1B2C3D4E5F60718293A4B5C6D7E8F90" '
            f'{attrs} crs:LocalCurveRefineSaturation="100"><crs:CorrectionMasks><rdf:Seq><rdf:li>{mask_xml}</rdf:li></rdf:Seq>'
            '</crs:CorrectionMasks></rdf:Description></rdf:li></rdf:Seq></crs:MaskGroupBasedCorrections>')


def range_mask(x, y, model, amount):
    return ('<rdf:Description crs:What="Mask/RangeMask" crs:MaskActive="true" crs:MaskName="Color range 1" crs:MaskBlendMode="0" '
            'crs:MaskInverted="false" crs:MaskSyncID="0F1E2D3C4B5A69788796A5B4C3D2E1F0" crs:MaskValue="1"><crs:CorrectionRangeMask>'
            f'<rdf:Description crs:Version="3" crs:Type="1" crs:ColorAmount="{amount}" crs:Invert="false" crs:SampleType="0">'
            f'<crs:PointModels><rdf:Seq><rdf:li>{x:.6f} {y:.6f} {model[0]:.6f} {model[1]:.6f} {model[2]:.6f} 0</rdf:li></rdf:Seq></crs:PointModels>'
            '</rdf:Description></crs:CorrectionRangeMask></rdf:Description>')


FULL_FRAME = ('<rdf:Description crs:What="Mask/Gradient" crs:MaskActive="true" crs:MaskName="Linear Gradient 1" crs:MaskBlendMode="0" '
              'crs:MaskInverted="false" crs:MaskSyncID="1F2E3D4C5B6A79889706A5B4C3D2E1F0" crs:MaskValue="1" '
              'crs:ZeroX="0.5" crs:ZeroY="-2" crs:FullX="0.5" crs:FullY="-1"/>')


def range_probe():
    """X3: what do a colour-range sample's six numbers mean? On 4 training photos (raw) + 2 (JPEG path): a full-frame
    +1.5 EV reference, then the same correction through a colour range whose stored colour or position is varied."""
    man = json.loads((SSD / 'jobs' / 'X_manifest.json').read_text()); jobs = []
    def add(name, data, **kw):
        p = write(name, data); jobs.append({'job': p.name, 'path': str(p), **kw})
    m1, m2 = (0.18, 0.477, 0.51), (0.69, 0.193, 0.349)
    variants = [('full', FULL_FRAME), ('p1m1a5', range_mask(0.3, 0.6, m1, 0.5)), ('p1m2a5', range_mask(0.3, 0.6, m2, 0.5)),
                ('p2m1a5', range_mask(0.7, 0.3, m1, 0.5)), ('p1m1a2', range_mask(0.3, 0.6, m1, 0.2)), ('p1m1a8', range_mask(0.3, 0.6, m1, 0.8))]
    for i, (batch, aid) in enumerate(man['train'][:4]):
        ph = photo(batch, aid); t = aid[:8]
        for name, mx in variants:
            add(f'X3bR_{t}_{name}_raw.dng', dng_packet(ph['proxy'], with_children(ph['before_xmp'], correction(mx))), batch=batch, asset=aid, domain='raw', tool='range_probe', setting={'variant': name}, split='R')
    for batch, aid in man['test'][:2]:
        ph = photo(batch, aid); t = aid[:8]
        for name, mx in variants:
            add(f'X3bT_{t}_{name}_raw.dng', dng_packet(ph['proxy'], with_children(ph['before_xmp'], correction(mx))), batch=batch, asset=aid, domain='raw', tool='range_probe', setting={'variant': name}, split='T')
            add(f'X3bT_{t}_{name}_jpg.jpg', jpeg_packet(ph['before_jpg'], with_children(minimal_packet({'WhiteBalance': 'As Shot'}), correction(mx)))[0], batch=batch, asset=aid, domain='jpg', tool='range_probe', setting={'variant': name}, split='T')
    (SSD / 'jobs' / 'X3b_manifest.json').write_text(json.dumps({'test': man['test'], 'train': man['train'], 'noop': man['noop'], 'jobs': jobs}, indent=1))
    print(len(jobs), 'X3 jobs')


XM_JOBS = JOBS.parent / 'xm_jobs'
XM_PROXIES = JOBS.parent / 'xm_proxies'
XM_FAMILIES_NEW = ['vibsat', 'hsl', 'grade', 'calib', 'hsl', 'grade', 'calib', 'hsl', 'vibsat', 'grade', 'hsl', 'calib', 'grade', 'hsl']
XM_FAMILIES_OLD = ['hsl', 'calib', 'grade', 'calib', 'hsl']


def write_clone(name, proxy, packet):
    """A DNG job byte-identical to dng_packet(proxy, packet), stored as an APFS clone of a local proxy copy plus
    dng_packet's two changes (the XMP tag's 8 IFD bytes, the appended packet): a few KiB of disk per job instead of the
    proxy's ~1.3 MB, which the internal disk cannot spare for thousands of jobs."""
    import subprocess
    import numpy as np
    original = proxy.read_bytes(); data = dng_packet(original, packet); p = XM_JOBS / name
    if p.exists():
        assert p.read_bytes() == data, f'job input changed: {p}'; return p
    a, b = np.frombuffer(original, np.uint8), np.frombuffer(data[:len(original)], np.uint8)
    d = np.flatnonzero(a != b); tmp = p.with_name(p.name + '.tmp')
    subprocess.run(['cp', '-c', str(proxy), str(tmp)], check=True)
    with open(tmp, 'r+b') as f:
        if len(d): f.seek(int(d[0])); f.write(data[int(d[0]):int(d[-1]) + 1])
        f.seek(len(original)); f.write(data[len(original):])
    assert tmp.read_bytes() == data; tmp.rename(p)
    return p


def more_colour():
    """XM: more raw-only training renders for the colour families (Vibrance/Saturation, HSL, grading, calibration),
    REPORT §24 "Next". Photos = every T3/T4 photo with a raw no-op render that is not an X test photo: the 64 X
    training photos (5 more settings each) + the rest (14 settings each). The duplicate-cluster rule of choose_photos is
    checked explicitly against every test cluster (tone_net_dup_clusters.json). Settings from the training recipe
    pool (sample(), as X), never the test pool. Jobs are ordered in rounds
    (setting k of every photo before setting k+1) so any prefix of the run covers all photos."""
    XM_JOBS.mkdir(parents=True, exist_ok=True); XM_PROXIES.mkdir(parents=True, exist_ok=True)
    import hashlib as _h, shutil
    pools, _ = recipe_pools(); noop = noop_renders()
    man = json.loads((SSD / 'jobs' / 'X_manifest.json').read_text())
    test = {tuple(x) for x in man['test']}; old = [tuple(x) for x in man['train']]
    new = sorted((b, a) for (b, a, d) in noop if d == 'raw' and b in ('T3', 'T4') and (b, a) not in test and (b, a) not in set(old))
    clusters = json.loads(Path(__file__).with_name('tone_net_dup_clusters.json').read_text())['cluster']
    cluster = lambda b, a: clusters[f"{'T' if b == 'O' else b}_{a[:8]}"]
    assert not {a for _, a in old + new} & {a for _, a in test}, 'test asset in XM'
    assert not {cluster(*x) for x in old + new} & {cluster(*x) for x in test}, 'test cluster in XM'
    plan = [(b, a, XM_FAMILIES_OLD) for b, a in old] + [(b, a, XM_FAMILIES_NEW) for b, a in new]
    per = {}
    for batch, aid, fams in plan:
        src = SSD / 'tone_cases' / aid / 'proxy.dng'; q = XM_PROXIES / f'{aid}.dng'
        if not q.exists() or _h.sha256(q.read_bytes()).digest() != _h.sha256(src.read_bytes()).digest(): shutil.copyfile(src, q)
        rng = random.Random(f'xm-{aid}'); before_xmp = (SSD / 'tone_cases' / aid / 'preview_before_settings.xmp').read_bytes(); t = aid[:8]
        for k, fam in enumerate(fams):
            label, s, ch = sample(fam, pools['train'], rng, train=True); assert not ch
            per.setdefault(k, []).append((f'XM_{t}_{k:02d}_raw.dng', q, set_attrs(before_xmp, raw_settings(label, s, None)),
                                          {'batch': batch, 'asset': aid, 'domain': 'raw', 'tool': label, 'setting': s, 'split': 'R'}))
    jobs = []
    for k in sorted(per):
        for name, q, packet, kw in per[k]:
            p = write_clone(name, q, packet); jobs.append({'job': p.name, 'path': str(p), **kw})
    out = {'test': man['test'], 'train': [list(x) for x in new], 'train_old': man['train'],
           'noop': {f'{b}|{a}|{d}': p for (b, a, d), p in noop.items() if (b, a) in set(new)}, 'jobs': jobs}
    (SSD / 'jobs' / 'XM_manifest.json').write_text(json.dumps(out, indent=1))
    from collections import Counter
    print(len(old), 'old +', len(new), 'new photos,', len(jobs), 'jobs', dict(Counter(j['tool'] for j in jobs)))


if __name__ == '__main__':
    {'controls': controls, 'range_probe': range_probe, 'more': more_colour}.get(sys.argv[1] if len(sys.argv) > 1 else '', main)()
