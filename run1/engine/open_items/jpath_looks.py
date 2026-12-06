"""Creative looks (crs:Look) on Lightroom's JPEG path, measured as colour tables (exploratory, 21 Oct 2026).

Why: translate() keeps a JPEG-origin recipe's <crs:Look> in the XMP (Lightroom applies it) but sets no canonical look,
so the renderers used to drop it silently. Our renderer is the deployment executor; a look it ignores is an SFT label
that does nothing. Looks are colour lookup tables in Lightroom, so they are measured the way the global operators were
(jpath_ops.py, probe set 5): the 25^3 XC chart (charts.py, unchanged) rendered through Lightroom's JPEG path with the
look at a few Amount values, each table stored as a delta from the same batch's no-op chart render.

Batches (Lightroom on the burner only: one client via ~/lrxm/jpath/lr_locked.sh, RENDER_TIMEOUT=600):
  LKC1  charts: every measured look at AMOUNTS (the most common ones also at AMOUNTS_DENSE), Adobe Raw profile names
        (inert check), single tools alone and with a look (pipeline position), B&W looks with the gray mixer.
  LKP1  photos: held-out JPEG-path batch training photos (jpath_batch photos.json, split 'train'), a no-op render each,
        every measured look on VAL_PER_LOOK of them (half at Amount 1, half at an Amount drawn from that look's census
        amounts), and order probes for the image-adaptive tone sliders.

  jpath_looks.py chart-jobs | photo-jobs                 (burner: JPATH_ON_BURNER=1 LR_STUDY_ROOT=~/lrxm/jpath/study)
  RENDER_TIMEOUT=600 ~/lrxm/jpath/lr_locked.sh python3 ../run_jobs.py LKC1_manifest.json
  jpath_looks.py build OUT_DIR                            chart exports -> OUT_DIR/looks.npz + looks_manifest.json
  jpath_looks.py order                                    pipeline position from the chart compositions
  jpath_looks.py validate OUT_DIR                         photos: dE00 to Lightroom vs the do-nothing baseline
"""
import json, os, random, re, sys, time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

WORK = Path(os.environ.get('LOOKS_WORK', '~/lrxm/jpath/looks')).expanduser()
CENSUS = WORK / 'looks_census.json'
TAG_C, TAG_P = 'LKC1', 'LKP1'
COVER = 0.92                       # measure looks in census order until this share of look-bearing pairs (task: ~90%)
AMOUNTS = (0.5, 1.0, 1.5, 2.0)     # Lightroom's Amount slider is 0..200% (crs:Amount 0..2)
AMOUNTS_DENSE = (0.0, 0.25, 0.75, 1.25, 1.75)
N_DENSE = 4                        # the most common looks also get AMOUNTS_DENSE (linearity in Amount)
INERT_CHECK = ('Adobe Color', 'Apple ProRaw')       # Adobe Raw / camera profiles in JPEG-origin recipes (census)
VAL_PER_LOOK = 20
N_VAL_PHOTOS = 40
N_ORDER_PHOTOS = 10
SEED = 'LOOKS-20261021'


def sha(b):
    import hashlib
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


# ---------------------------------------------------------------- looks from the census
CENSUS_FULL = WORK / 'looks_census_full.json'   # the finished manifest (44/44 chunks, sha256 ad6be3f5): counts and the tail


@lru_cache(None)
def census():
    """The census the main set was chosen from (27 of 44 chunks; its sha256 is in every batch manifest)."""
    return json.loads(CENSUS.read_text())


@lru_cache(None)
def census_full():
    return json.loads(CENSUS_FULL.read_text()) if CENSUS_FULL.exists() else census()


def measured_looks():
    """[census row] of the looks to measure: census order (pairs, descending), non-inert, until COVER of the
    look-bearing pairs; ties at the cut keep going until the count changes."""
    c = census(); n = c['pairs_with_look_element']; out, cum = [], 0
    for r in c['looks']:
        if r['inert_in_manifest'] or r['name'] in INERT_CHECK: continue
        if cum / n >= COVER and r['pairs'] < out[-1]['pairs']: break
        out.append(r); cum += r['pairs']
    return out


def look_xml(uuid, amount=None):
    x = census()['look_xml_by_uuid'].get(uuid) or census_full()['look_xml_by_uuid'][uuid]
    if amount is None: return x
    s = f'{amount:g}'
    if re.search(r'crs:Amount="[^"]*"', x): return re.sub(r'crs:Amount="[^"]*"', f'crs:Amount="{s}"', x, count=1)
    return x.replace('<rdf:Description', f'<rdf:Description crs:Amount="{s}"', 1)


def uuid_of(name):
    return next(r['uuid'] for c in (census(), census_full()) for r in c['looks'] if r['name'] == name)


# ---------------------------------------------------------------- chart batch
CURVE_S = {'ToneCurvePV2012': [(0, 0), (64, 40), (192, 220), (255, 255)]}
TOOLS = {   # global, non-adaptive tools (exact on the chart) and three adaptive ones (indicative on the chart only)
    'E+1': ({'Exposure2012': '+1.00'}, None), 'E-1': ({'Exposure2012': '-1.00'}, None),
    'Bl-50': ({'Blacks2012': '-50'}, None), 'Wh-50': ({'Whites2012': '-50'}, None),
    'WBt+30': ({'WhiteBalance': 'Custom', 'IncrementalTemperature': '+30', 'IncrementalTint': '+0'}, None),
    'WBn+30': ({'WhiteBalance': 'Custom', 'IncrementalTemperature': '+0', 'IncrementalTint': '+30'}, None),
    'Sat+50': ({'Saturation': '+50'}, None), 'Vib+50': ({'Vibrance': '+50'}, None),
    'HSL': ({'HueAdjustmentOrange': '+40', 'SaturationAdjustmentBlue': '-50'}, None),
    'Curve': ({'ToneCurveName2012': 'Custom'}, CURVE_S),
    'Param': ({'ParametricShadows': '-30', 'ParametricHighlights': '+30'}, None),
    'Grade': ({'SplitToningShadowHue': '220', 'SplitToningShadowSaturation': '60', 'ColorGradeBlending': '50'}, None),
    'Calib': ({'RedHue': '+50'}, None),
    'C+50': ({'Contrast2012': '+50'}, None), 'H-60': ({'Highlights2012': '-60'}, None), 'S+60': ({'Shadows2012': '+60'}, None),
}
ORDER_LOOKS = ('Modern 08', 'Artistic 03')
BW_LOOK = 'B&amp;W 03'
BW_TESTS = {'gray': ({'ConvertToGrayscale': 'True'}, None), 'gray+mixR50': ({'ConvertToGrayscale': 'True', 'GrayMixerRed': '+50'}, None),
            'gray+mixB-50': ({'ConvertToGrayscale': 'True', 'GrayMixerBlue': '-50'}, None)}


def curve_xml(curves):
    from tools_check import curve_children
    return curve_children(curves)


def chart_plan():
    """[(label, attrs, children xml, meta)] for LKC1."""
    J = [('noop', {}, '', {'kind': 'noop'}), ('noop_repeat', {}, '', {'kind': 'noop'})]
    for i, r in enumerate(measured_looks()):
        for a in AMOUNTS + (AMOUNTS_DENSE if i < N_DENSE else ()):
            J.append((f"look_{r['uuid'][:8]}_{a:g}", {}, look_xml(r['uuid'], a), {'kind': 'look', 'name': r['name'], 'uuid': r['uuid'], 'amount': a}))
    for nm in INERT_CHECK:
        J.append((f'inert_{nm.replace(" ", "_")}', {}, look_xml(uuid_of(nm), 1.0), {'kind': 'inert', 'name': nm, 'uuid': uuid_of(nm), 'amount': 1.0}))
    for t, (attrs, cv) in TOOLS.items():
        ch = curve_xml(cv) if cv else ''
        J.append((f'tool_{t}', attrs, ch, {'kind': 'tool', 'tool': t}))
        for nm in ORDER_LOOKS:
            u = uuid_of(nm); J.append((f'order_{u[:8]}_{t}', attrs, look_xml(u, 1.0) + ch, {'kind': 'order', 'tool': t, 'name': nm, 'uuid': u, 'amount': 1.0}))
    u = uuid_of(BW_LOOK)
    for t in ('E+1', 'Bl-50', 'Curve', 'C+50'):
        attrs, cv = TOOLS[t]; ch = curve_xml(cv) if cv else ''
        J.append((f'order_{u[:8]}_{t}', attrs, look_xml(u, 1.0) + ch, {'kind': 'order', 'tool': t, 'name': BW_LOOK, 'uuid': u, 'amount': 1.0}))
    for t, (attrs, _) in BW_TESTS.items():
        J.append((f'bw_{t}', attrs, '', {'kind': 'bwtool', 'tool': t}))
        J.append((f'bw_{u[:8]}_{t}', attrs, look_xml(u, 1.0), {'kind': 'bwlook', 'tool': t, 'name': BW_LOOK, 'uuid': u, 'amount': 1.0}))
    m4 = uuid_of('Modern 04')
    for t in ('E+1', 'C+50'):
        attrs, cv = TOOLS[t]; J.append((f'order_{m4[:8]}_{t}', attrs, look_xml(m4, 1.0), {'kind': 'order', 'tool': t, 'name': 'Modern 04', 'uuid': m4, 'amount': 1.0}))
    return J


def write_jobs(tag, items):
    """items: [(job name, jpeg bytes, xmp_storage, meta)] -> WORK/jobs/<tag>/ and SSD/jobs/<tag>_manifest.json."""
    from common import SSD
    mp = SSD / 'jobs' / f'{tag}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists')
    jd = WORK / 'jobs' / tag; jd.mkdir(parents=True, exist_ok=True); man = []
    for name, data, mode, meta in items:
        p = jd / name
        if p.exists() and p.read_bytes() != data: sys.exit(f'STOP: {p} exists with different bytes')
        if not p.exists(): p.write_bytes(data)
        man.append({'job': name, 'path': str(p), 'xmp_storage': mode, 'input_sha256': sha(data), **meta})
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps({'tag': tag, 'code': sha(Path(__file__).read_bytes()), 'census_sha256': sha(CENSUS.read_bytes()),
                             'census_full_sha256': sha(CENSUS_FULL.read_bytes()) if CENSUS_FULL.exists() else None, 'jobs': man}, indent=1))
    print(len(man), 'jobs ->', mp, dict(Counter(j.get('kind') for j in man)))


AMOUNTS_2 = (0.0, 0.25, 0.75, 1.25)


def chart_plan2():
    """LKC2 (after LKC1 showed Amount 0 is not a no-op: every look present applies a base colour change, and B&W
    looks stay gray at any Amount): AMOUNTS_2 for every measured look outside the dense set, plus its own no-op."""
    J = [('noop', {}, '', {'kind': 'noop'})]
    for i, r in enumerate(measured_looks()):
        if i < N_DENSE: continue
        for a in AMOUNTS_2:
            J.append((f"look_{r['uuid'][:8]}_{a:g}", {}, look_xml(r['uuid'], a), {'kind': 'look', 'name': r['name'], 'uuid': r['uuid'], 'amount': a}))
    return J


PARAM_LOOKS = ('Vintage 06', 'Modern 01', 'Vintage 07', 'Modern 03', 'B&amp;W 11', 'Film-Inspired 01', 'Modern 04', 'B&amp;W 09')
SPLIT_LOOKS = ('B&amp;W 03', 'Vintage 06', 'Modern 04', 'Modern 01')
PARAM_TOOLS = ('E+1', 'Bl-50', 'Curve', 'C+50', 'Sat+50', 'HSL')


def split_look(xml, part):
    """A look element reduced to one part: 'params' keeps the Parameters' tone curves and sliders (table digests
    removed), 'tables' keeps LookTable/RGBTable/RGBTableAmount and ConvertToGrayscale only. Handles the attribute form
    (<crs:Parameters crs:..=""/>) and the nested form (<crs:Parameters><rdf:Description crs:..="">curves</rdf:Description>)."""
    a = re.search(r'<crs:Parameters\b([^>]*?)/>', xml)
    if a: attrs, body, (s, e) = a.group(1), '', a.span()
    else:
        b = re.search(r'<crs:Parameters>\s*<rdf:Description\b([^>]*?)(/>|>(.*?)</rdf:Description>)\s*</crs:Parameters>', xml, re.S)
        attrs, body, (s, e) = b.group(1), b.group(3) or '', b.span()
    kv = re.findall(r'crs:(\w+)="([^"]*)"', attrs); keep_t = {'Version', 'ProcessVersion', 'ConvertToGrayscale', 'LookTable', 'RGBTable', 'RGBTableAmount'}
    if part == 'tables': kv = [(k, v) for k, v in kv if k in keep_t]; body = ''
    else: kv = [(k, v) for k, v in kv if k not in ('LookTable', 'RGBTable', 'RGBTableAmount')]
    at = ' '.join(f'crs:{k}="{v}"' for k, v in kv)
    new = f'<crs:Parameters><rdf:Description {at}>{body}</rdf:Description></crs:Parameters>' if body.strip() else f'<crs:Parameters><rdf:Description {at}/></crs:Parameters>'
    return xml[:s] + new + xml[e:]


def chart_plan3():
    """LKC3: pipeline position of looks that carry tone curves or sliders (LKC1: B&W 03 and Modern 04 act after Exposure
    and before Contrast/Blacks/the point curve, unlike the table-only looks, which act after every tone and colour
    slider and before colour grading); whether Lightroom honours a look reduced to its parameter or table part; the B&W
    gray mixer with tone sliders."""
    J = [('noop', {}, '', {'kind': 'noop'})]
    for t in PARAM_TOOLS + ('Wh-50',):
        attrs, cv = TOOLS[t]; J.append((f'tool_{t}', attrs, curve_xml(cv) if cv else '', {'kind': 'tool', 'tool': t}))
    for nm in PARAM_LOOKS:
        u = uuid_of(nm); J.append((f'look_{u[:8]}_1', {}, look_xml(u, 1.0), {'kind': 'look', 'name': nm, 'uuid': u, 'amount': 1.0}))
        for t in PARAM_TOOLS:
            attrs, cv = TOOLS[t]; ch = curve_xml(cv) if cv else ''
            J.append((f'order_{u[:8]}_{t}', attrs, look_xml(u, 1.0) + ch, {'kind': 'order', 'tool': t, 'name': nm, 'uuid': u, 'amount': 1.0}))
    for nm in SPLIT_LOOKS:
        u = uuid_of(nm)
        if nm not in PARAM_LOOKS: J.append((f'look_{u[:8]}_1', {}, look_xml(u, 1.0), {'kind': 'look', 'name': nm, 'uuid': u, 'amount': 1.0}))
        for part in ('params', 'tables'):
            J.append((f'split_{u[:8]}_{part}', {}, split_look(look_xml(u, 1.0), part), {'kind': 'split', 'part': part, 'name': nm, 'uuid': u, 'amount': 1.0}))
    u = uuid_of(BW_LOOK); mix = {'ConvertToGrayscale': 'True', 'GrayMixerRed': '+50'}
    for t in ('Bl-50', 'C+50', 'E+1'):
        attrs, _ = TOOLS[t]
        J.append((f'bwmix_{t}', {**mix, **attrs}, '', {'kind': 'bwmixtool', 'tool': t}))
        J.append((f'bwmix_{u[:8]}_{t}', {**mix, **attrs}, look_xml(u, 1.0), {'kind': 'bwmixlook', 'tool': t, 'name': BW_LOOK, 'uuid': u, 'amount': 1.0}))
    J.append(('bwmix', mix, '', {'kind': 'bwmixtool', 'tool': 'none'}))
    J.append((f'bwmix_{u[:8]}', mix, look_xml(u, 1.0), {'kind': 'bwmixlook', 'tool': 'none', 'name': BW_LOOK, 'uuid': u, 'amount': 1.0}))
    return J


def tail_looks():
    """Adobe looks in the census beyond measured_looks() (LKC4, LKP2): the long tail (~7% of look-bearing pairs).
    Third-party looks are left out: their tables are embedded in each recipe, not installed."""
    main = {r['uuid'] for r in measured_looks()}
    return [r for r in census_full()['looks'] if r['uuid'] not in main and r['cluster'] == 'Adobe' and not r['inert_in_manifest']]


INERT_CHECK_4 = ('Adobe Vivid',)       # an Adobe Raw profile name that appears only in the full manifest


def chart_plan4():
    """LKC4: the tail looks at every Amount of the main set (AMOUNTS + AMOUNTS_2)."""
    J = [('noop', {}, '', {'kind': 'noop'})]
    for nm in INERT_CHECK_4:
        J.append((f'inert_{nm.replace(" ", "_")}', {}, look_xml(uuid_of(nm), 1.0), {'kind': 'inert', 'name': nm, 'uuid': uuid_of(nm), 'amount': 1.0}))
    for nm in ('Modern 08', 'Artistic 03'):              # repeats of LKC1 renders: batch-to-batch check
        u = uuid_of(nm); J.append((f'repeat_{u[:8]}_1', {}, look_xml(u, 1.0), {'kind': 'repeat', 'name': nm, 'uuid': u, 'amount': 1.0}))
    for r in tail_looks():
        for a in sorted(AMOUNTS + AMOUNTS_2):
            J.append((f"look_{r['uuid'][:8]}_{a:g}", {}, look_xml(r['uuid'], a), {'kind': 'look', 'name': r['name'], 'uuid': r['uuid'], 'amount': a, 'tail': True}))
    return J


def chart_jobs(tag=TAG_C):
    import charts as xc
    import jpath_batch as jb
    from common import jpeg_packet
    data, side = xc.chart(); items = []
    for i, (label, attrs, ch, meta) in enumerate({TAG_C: chart_plan, 'LKC2': chart_plan2, 'LKC3': chart_plan3, 'LKC4': chart_plan4}[tag]()):
        d, _, mode = jpeg_packet(data, jb.packet(attrs, ch)); items.append((f'{tag}_{i:03d}_{label}.jpg', d, mode, {**meta, 'label': label, 'setting': attrs, 'chart_side': side}))
    (WORK / 'XC25.jpg').write_bytes(data); write_jobs(tag, items)


# ---------------------------------------------------------------- photo batch
PHOTO_ORDER = {'H-60': {'Highlights2012': '-60'}, 'S+60': {'Shadows2012': '+60'}, 'C+40': {'Contrast2012': '+40'},
               'E+0.7': {'Exposure2012': '+0.70'}, 'Wh+40': {'Whites2012': '+40'}}
ORDER_PHOTO_LOOK = 'Modern 08'


def val_photos():
    """Held-out JPEG-path batch training photos in a fixed hash order (jpath_batch photos.json, split 'train')."""
    import jpath_batch as jb
    ph = [p for p in jb.load_photos()['photos'] if p['split'] == 'train']
    ph.sort(key=lambda p: sha(f"{SEED}|photo|{p['family']}"))
    return [p for p in ph if (jb.WORK / 'cases' / p['variant'] / 'preview_before.jpg').exists()][:N_VAL_PHOTOS]


def photo_plan():
    """[(photo, label, attrs, children, meta)] for LKP1."""
    phs = val_photos(); J = []
    for p in phs: J.append((p, 'noop', {}, '', {'kind': 'noop'}))
    for li, r in enumerate(measured_looks()):
        rng = random.Random(f"{SEED}|amount|{r['uuid']}"); pool = [float(a) for a, c in r['amounts'].items() for _ in range(c) if float(a) != 1.0] or [1.0]
        start = (li * 7) % len(phs)
        for k in range(VAL_PER_LOOK):
            p = phs[(start + k) % len(phs)]; a = 1.0 if k % 2 == 0 else rng.choice(pool)
            J.append((p, f"look_{r['uuid'][:8]}_{a:g}", {}, look_xml(r['uuid'], a), {'kind': 'look', 'name': r['name'], 'uuid': r['uuid'], 'amount': a}))
    u = uuid_of(ORDER_PHOTO_LOOK)
    for p in phs[:N_ORDER_PHOTOS]:
        J.append((p, f'look_{u[:8]}_1_ord', {}, look_xml(u, 1.0), {'kind': 'look_order_base', 'name': ORDER_PHOTO_LOOK, 'uuid': u, 'amount': 1.0}))
        for t, attrs in PHOTO_ORDER.items():
            J.append((p, f'tool_{t}', attrs, '', {'kind': 'tool', 'tool': t}))
            J.append((p, f'order_{u[:8]}_{t}', attrs, look_xml(u, 1.0), {'kind': 'order', 'tool': t, 'name': ORDER_PHOTO_LOOK, 'uuid': u, 'amount': 1.0}))
    return J


VAL_PER_TAIL = 10


def photo_plan2():
    """LKP2: each tail look on VAL_PER_TAIL held-out photos (LKP1's photos and no-op renders are reused by family)."""
    phs = val_photos(); J = []
    for li, r in enumerate(tail_looks()):
        rng = random.Random(f"{SEED}|amount|{r['uuid']}"); pool = [float(a) for a, c in r['amounts'].items() for _ in range(c) if float(a) != 1.0] or [1.0]
        start = (li * 7) % len(phs)
        for k in range(VAL_PER_TAIL):
            p = phs[(start + k) % len(phs)]; a = 1.0 if k % 2 == 0 else rng.choice(pool)
            J.append((p, f"look_{r['uuid'][:8]}_{a:g}", {}, look_xml(r['uuid'], a), {'kind': 'look', 'name': r['name'], 'uuid': r['uuid'], 'amount': a, 'tail': True}))
    return J


def photo_jobs(tag=TAG_P):
    import jpath_batch as jb
    from common import jpeg_packet
    items, seen = [], Counter()
    for p, label, attrs, ch, meta in {TAG_P: photo_plan, 'LKP2': photo_plan2}[tag]():
        b = jb.before_jpg(p); d, _, mode = jpeg_packet(b, jb.packet(attrs, ch)); k = seen[p['family']]; seen[p['family']] += 1
        items.append((f"{tag}_{p['family'][:8]}_{k:02d}_{label}.jpg", d, mode,
                      {**meta, 'label': label, 'setting': attrs, 'family': p['family'], 'variant': p['variant'], 'split': p['split']}))
    write_jobs(tag, items)


# ---------------------------------------------------------------- reading renders
def jobs_and_exports(tag):
    """[(job, export path)] for every job with a receipt; the export's sha256 is checked against the receipt."""
    from common import SSD
    man = json.loads((SSD / 'jobs' / f'{tag}_manifest.json').read_text())['jobs']
    rc = json.loads((SSD / 'out' / f'{tag}_manifest_receipts.json').read_text()); out = []
    for j in man:
        r = rc.get(j['job'])
        if not r: continue
        p = Path(r['output'])
        if sha(p.read_bytes()) != r['sha256']: raise ValueError(f"{p}: sha256 differs from its receipt")
        out.append((j, p))
    return out


@lru_cache(None)
def chart_luts(tag=TAG_C):
    """{label: 25^3 x 3 float64 LUT} of a chart batch's renders (charts.read_lut)."""
    import charts as xc
    return {j['label']: xc.read_lut(str(p), j['chart_side']) for j, p in jobs_and_exports(tag)}


STD_PARAMS = {'Version', 'ProcessVersion', 'ConvertToGrayscale', 'LookTable', 'RGBTable', 'RGBTableAmount'}
EARLY_KEYS = {'Contrast2012', 'Highlights2012'}


def look_parts(xml):
    """What a look element's Parameters carry besides its tables: sliders (any other crs attribute) and non-identity
    tone curves. A look with neither is 'table_only'."""
    p = xml[xml.index('<crs:Parameters'):] if '<crs:Parameters' in xml else ''
    kv = dict(re.findall(r'crs:(\w+)="([^"]*)"', p)); sliders = {k: v for k, v in kv.items() if k not in STD_PARAMS}
    curves = sorted(n for n, body in re.findall(r'<crs:(ToneCurvePV2012\w*)>(.*?)</crs:', p, re.S) if any(a != b for a, b in re.findall(r'(\d+), (\d+)', body)))
    return {'sliders': sliders, 'curves': curves, 'grayscale': kv.get('ConvertToGrayscale') == 'True',
            'kind': 'sliders' if sliders else ('curves' if curves else 'table_only')}


def identity(n=25):
    g = np.linspace(0, 1, n); return np.stack(np.meshgrid(g, g, g, indexing='ij'), -1)


def lut_pts(x, L):
    """Trilinear lookup of points x (..., 3) in a LUT L (n, n, n, 3)."""
    n = L.shape[0]; f = np.clip(x, 0, 1) * (n - 1); i0 = np.clip(np.floor(f).astype(int), 0, n - 2); t = f - i0; out = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (t[..., 0] if dr else 1 - t[..., 0]) * (t[..., 1] if dg else 1 - t[..., 1]) * (t[..., 2] if db else 1 - t[..., 2])
                out = out + w[..., None] * L[i0[..., 0] + dr, i0[..., 1] + dg, i0[..., 2] + db]
    return out


def de00(a, b):
    """CIEDE2000 between sRGB arrays in [0, 1]."""
    from skimage.color import rgb2lab, deltaE_ciede2000
    return deltaE_ciede2000(rgb2lab(np.clip(a, 0, 1).reshape(-1, 1, 3)), rgb2lab(np.clip(b, 0, 1).reshape(-1, 1, 3))).ravel()


# ---------------------------------------------------------------- build
CHART_TAGS = (TAG_C, 'LKC2', 'LKC4')


def build(out_dir, tags=CHART_TAGS):
    """OUT_DIR/looks.npz: per look (UUID) and measured Amount, the delta (25^3 x 3, float32) of its chart render from
    the same batch's no-op chart render; looks_manifest.json: names, amounts, placement, census shares, sha256s.
    placement (chart compositions, LKC1 and LKC3): 'late' = after every tone and colour slider, the curves, HSL and
    calibration, before colour grading (all table-only looks; also looks whose Parameters carry curves or other
    sliders, e.g. Vintage 06/07, Modern 01); 'early' = after Exposure, before Contrast, the other tone sliders and the
    curves, for looks whose Parameters carry Contrast or Highlights (EARLY_KEYS: Modern 03/04, Film-Inspired 01,
    B&W 03/09/11 tested; the rule matches all 10 looks tested). signature: jpath_looks_census.signature of the measured
    element; a recipe whose look Parameters differ is refused."""
    from common import SSD
    keys, deltas, looks, noops = [], [], {}, {}
    for tag in tags:
        if not (SSD / 'out' / f'{tag}_manifest_receipts.json').exists(): continue
        L = chart_luts(tag); n0 = L['noop']; noops[tag] = n0
        for j, _ in jobs_and_exports(tag):
            if j.get('kind') != 'look' or j['label'] not in L: continue
            k = f"{j['uuid']}:{j['amount']:g}"
            if k in keys: continue
            keys.append(k); deltas.append((L[j['label']] - n0).astype(np.float32))
            e = looks.setdefault(j['uuid'], {'name': j['name'], 'amounts': [], 'batches': []})
            e['amounts'] = sorted(set(e['amounts']) | {j['amount']}); e['batches'] = sorted(set(e['batches']) | {tag})
    from jpath_looks_census import signature
    shares = {r['uuid']: r for c in (census_full(), census()) for r in c['looks']}; main = {r['uuid'] for r in measured_looks()}
    for u, e in looks.items():
        r = shares[u]; parts = look_parts(look_xml(u))
        e.update({'census_pairs': r['pairs'], 'share_of_look_pairs': r['share_of_look_pairs'], 'group': r['group'], 'tail': u not in main,
                  'kind': parts['kind'], 'grayscale': parts['grayscale'], 'placement': 'early' if set(parts['sliders']) & EARLY_KEYS else 'late',
                  'sliders': parts['sliders'], 'curves': parts['curves'], 'signature': signature(look_xml(u))})
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); p = out / 'looks.npz'
    np.savez_compressed(p, keys=np.array(keys), deltas=np.stack(deltas))
    L1 = chart_luts(TAG_C); n1 = L1['noop']
    inert = {nm: round(float(np.abs(L1[f'inert_{nm.replace(" ", "_")}'] - n1).max() * 255), 3) for nm in INERT_CHECK if f'inert_{nm.replace(" ", "_")}' in L1}
    man = {'what': 'exploratory: Lightroom JPEG-path creative looks as 25^3 chart deltas from the no-op chart render (jpath_looks.py)',
           'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'sha256': sha(p.read_bytes()), 'code': sha(Path(__file__).read_bytes()),
           'census_sha256': sha(CENSUS.read_bytes()), 'batches': list(noops), 'grid': 25,
           'interpolation': 'trilinear in sRGB; linear in Amount between measured levels (Amount 0 measured: a look present at 0 still changes colours)',
           'noop_repeat_max_code': round(float(np.abs(L1['noop_repeat'] - n1).max() * 255), 3) if 'noop_repeat' in L1 else None,
           'noop_across_batches_max_code': {t: round(float(np.abs(v - n1).max() * 255), 3) for t, v in noops.items()},
           'inert_max_code': inert, 'looks': looks}
    (out / 'looks_manifest.json').write_text(json.dumps(man, indent=1))
    print(len(keys), 'tables for', len(looks), 'looks ->', p, man['sha256'][:12], 'noops', man['noop_across_batches_max_code'], 'inert', inert)


class Looks:
    """Measured look tables (OUT_DIR from build): delta(uuid, amount) linear in Amount between measured levels (0 = none)."""
    def __init__(self, d):
        d = Path(d); self.man = json.loads((d / 'looks_manifest.json').read_text())
        if sha((d / 'looks.npz').read_bytes()) != self.man['sha256']: raise ValueError(f'{d}/looks.npz differs from its manifest')
        z = np.load(d / 'looks.npz'); self.D = dict(zip([str(k) for k in z['keys']], z['deltas']))

    def amounts(self, uuid):
        return sorted({0.0} | {float(k.split(':')[1]) for k in self.D if k.split(':')[0] == uuid})

    def has(self, uuid):
        return len(self.amounts(uuid)) > 1

    def info(self, uuid):
        """The manifest's entry for a look: name, amounts, placement ('late' | 'early'), grayscale, kind, tail."""
        return self.man['looks'].get(uuid, {})

    def span(self, uuid):
        a = self.amounts(uuid); return a[0], a[-1]

    def covers(self, uuid, amount):
        a = self.amounts(uuid); return len(a) > 1 and a[0] <= amount <= a[-1]

    def delta(self, uuid, amount):
        lv = self.amounts(uuid)
        if not lv[0] <= amount <= lv[-1]: raise ValueError(f'look {uuid}: Amount {amount:g} outside measured [{lv[0]:g}, {lv[-1]:g}]')
        i = max(k for k in range(len(lv) - 1) if lv[k] <= amount) if amount < lv[-1] else len(lv) - 2; a, b = lv[i], lv[i + 1]; t = (amount - a) / (b - a)
        D = lambda x: np.zeros((25, 25, 25, 3), np.float32) if x == 0 and f'{uuid}:0' not in self.D else self.D[f'{uuid}:{x:g}']
        return ((1 - t) * D(a) + t * D(b)).astype(np.float32)


# ---------------------------------------------------------------- pipeline position (chart compositions)
def order():
    """For each (look, tool) pair rendered together: Lightroom's chart render vs the two compositions of the measured
    single renders, look after tool (L o T) and look before tool (T o L), as deltas from the no-op render.
    Prints median / p95 dE00 over the 15,625 chart colours."""
    L = chart_luts(); n0 = L['noop']; I = identity(); rows = []
    for lab, j in ((j['label'], j) for j, _ in jobs_and_exports(TAG_C)):
        if j.get('kind') not in ('order', 'bwlook'): continue
        t = f"tool_{j['tool']}" if j['kind'] == 'order' else f"bw_{j['tool']}"
        lk = f"look_{j['uuid'][:8]}_1"
        if t not in L or lk not in L: continue
        dT, dL, got = L[t] - n0, L[lk] - n0, L[lab] - n0
        T = lambda x: lut_pts(x, I + dT); Lk = lambda x: lut_pts(x, I + dL)
        after = Lk(T(I)) - I; before = T(Lk(I)) - I; add = dT + dL
        g = (I + got).reshape(-1, 3); r = {'look': j['name'], 'tool': j['tool'], 'kind': j['kind']}
        for k, v in (('look_after_tool', after), ('look_before_tool', before), ('sum_of_deltas', add), ('tool_only', dT), ('look_only', dL)):
            e = de00((I + v).reshape(-1, 3), g); r[k] = [round(float(np.median(e)), 3), round(float(np.percentile(e, 95)), 3)]
        rows.append(r)
        print(f"{r['look'][:12]:12s} {r['tool']:12s} after {r['look_after_tool']}  before {r['look_before_tool']}  sum {r['sum_of_deltas']}  tool-only {r['tool_only']}  look-only {r['look_only']}")
    (WORK / 'order_charts.json').write_text(json.dumps(rows, indent=1)); return rows


# ---------------------------------------------------------------- photo validation (LKP1)
def _img(p):
    import whole_recipe_check as wr
    from xtools_data import open_rgb
    return wr.at_scale(open_rgb(str(p)))


def _de(a, b):
    import whole_recipe_check as wr
    from PIL import Image
    a = a if isinstance(a, Image.Image) else Image.fromarray(np.clip(np.round(np.asarray(a) * 255), 0, 255).astype(np.uint8))
    return wr.metrics(a, b)['dE00_mean']


def _arr(im):
    return np.asarray(im, np.float32) / 255


def summary(rows, key='ours', base='do_nothing'):
    v = [r for r in rows if r.get(key) is not None]
    if not v: return {'n': 0}
    a, b = np.array([r[key] for r in v]), np.array([r[base] for r in v])
    return {'n': len(v), f'{key}_median': round(float(np.median(a)), 3), f'{key}_mean': round(float(a.mean()), 3), f'{key}_p90': round(float(np.percentile(a, 90)), 3),
            f'{base}_median': round(float(np.median(b)), 3), f'{base}_mean': round(float(b.mean()), 3), 'wins': int((a < b).sum())}


def validate(out_dir, analytic=True):
    """Every LKP1 look render: dE00 (512 px, mean) to Lightroom's look render of the measured table applied to the
    photo's no-op render ('ours'), of the no-op render itself ('do_nothing'), and of looks.py's decoded Adobe tables
    ('analytic', reference only: it ignores a look's tone curves and sliders)."""
    import recipe_renderer as rr
    from common import SSD
    T = Looks(out_dir); I = identity().astype(np.float32)
    ex = [e for tag in (TAG_P, 'LKP2') if (SSD / 'out' / f'{tag}_manifest_receipts.json').exists() for e in jobs_and_exports(tag)]
    noop = {j['family']: p for j, p in ex if j['kind'] == 'noop'}; rows = []; cache = {}
    lk_mod = None
    if analytic:
        try:
            import looks as lk_mod
        except Exception: lk_mod = None
    for j, p in ex:
        if j['kind'] != 'look': continue
        if j['family'] not in cache: cache = {j['family']: _img(noop[j['family']])}
        n = cache[j['family']]; lr = _img(p); x = _arr(n)
        r = {'family': j['family'][:8], 'name': j['name'], 'uuid': j['uuid'], 'amount': j['amount'], 'tail': bool(j.get('tail')), 'do_nothing': _de(n, lr)}
        if T.covers(j['uuid'], j['amount']): r['ours'] = _de(rr.lut_apply(x, I + T.delta(j['uuid'], j['amount'])), lr)
        if lk_mod is not None:
            try:
                u8 = np.asarray(n, np.uint8); r['analytic'] = _de(lk_mod.apply_look(u8, lk_mod.parse_look(look_xml(j['uuid'], j['amount']))) / 255.0, lr)
            except Exception as e: r['analytic_error'] = f'{type(e).__name__}: {str(e)[:80]}'
        rows.append(r)
        print(f"{r['name'][:14]:14s} {r['amount']:4g} ours {r.get('ours', float('nan')):.3f} nothing {r['do_nothing']:.3f} analytic {r.get('analytic', float('nan')):.3f}", flush=True)
    by = defaultdict(list)
    for r in rows: by[r['name']].append(r)
    looks = {k: {'all': summary(v), 'amount_1': summary([r for r in v if r['amount'] == 1.0]), 'analytic': summary(v, 'analytic')} for k, v in by.items()}
    res = {'what': 'exploratory: LKP1 held-out training photos, measured look table on the no-op render vs Lightroom (dE00 mean at 512 px)',
           'tables_sha256': T.man['sha256'], 'overall': summary(rows), 'overall_amount_1': summary([r for r in rows if r['amount'] == 1.0]),
           'overall_analytic': summary(rows, 'analytic'), 'main': summary([r for r in rows if not r['tail']]), 'tail': summary([r for r in rows if r['tail']]),
           'by_kind': {k: summary([r for r in rows if T.info(r['uuid']).get('kind') == k]) for k in ('table_only', 'curves', 'sliders')},
           'gray': summary([r for r in rows if T.info(r['uuid']).get('grayscale')]), 'looks': looks, 'rows': rows}
    (WORK / 'validate_photos.json').write_text(json.dumps(res, indent=1))
    for k, v in sorted(looks.items(), key=lambda kv: -kv[1]['all']['n']):
        a = v['all']; print(f"{k[:16]:16s} n={a['n']:2d} ours {a.get('ours_median')}/{a.get('ours_mean')} nothing {a.get('do_nothing_median')}/{a.get('do_nothing_mean')} wins {a.get('wins')} analytic {v['analytic'].get('analytic_median')}")
    print('overall', res['overall'], 'amount 1', res['overall_amount_1'], 'analytic', res['overall_analytic'])
    return res


def validate_batch(out_dir, chunks_root='~/lrxm/jpath/chunks'):
    """The JPEG-path batch's own look renders (jpath_batch TRAIN_PLAN/TEST_DRAWS 'look': a recipe's look alone on a
    batch photo, chunks P*/T*), each against that photo's no-op render in the same chunk: a second held-out photo set
    drawn from the recipe pool (so weighted toward the common looks). The look element and Amount are read from the
    job JPEG's embedded XMP."""
    import recipe_renderer as rr
    T = Looks(out_dir); I = identity().astype(np.float32); rows = []
    for d in sorted(Path(chunks_root).expanduser().glob('*')):
        mp = d / f'JP{d.name}_manifest.json'; rp = d / f'JP{d.name}_manifest_receipts.json'
        if not mp.exists() or not rp.exists(): continue
        man = json.loads(mp.read_text())['jobs']; rc = json.loads(rp.read_text())
        noop = {j['family']: d / 'processed' / Path(rc[j['job']]['output']).name for j in man if j['tool'] == 'noop' and j['job'] in rc}
        for j in man:
            if j['tool'] != 'look' or j['job'] not in rc or j['family'] not in noop: continue
            src = (d / j['job']).read_bytes(); m = re.search(rb'<crs:Look>.*?</crs:Look>', src, re.S)
            if not m: continue
            lk = rr.jpeg_look_of(m.group(0).decode('utf-8', 'replace')); ex = d / 'processed' / Path(rc[j['job']]['output']).name
            n, lr = _img(noop[j['family']]), _img(ex); x = _arr(n)
            r = {'chunk': d.name, 'family': j['family'][:8], 'split': j.get('split'), 'name': lk['name'], 'uuid': lk['uuid'], 'amount': lk['amount'], 'do_nothing': _de(n, lr)}
            if T.covers(lk['uuid'], lk['amount']): r['ours'] = _de(rr.lut_apply(x, I + T.delta(lk['uuid'], lk['amount'])), lr)
            rows.append(r); print(f"{d.name:4s} {r['name'][:14]:14s} {r['amount']:4g} ours {r.get('ours', float('nan')):.3f} nothing {r['do_nothing']:.3f}", flush=True)
    by = defaultdict(list)
    for r in rows: by[r['name']].append(r)
    res = {'what': 'exploratory: JPEG-path batch look renders (P*/T* chunks), measured table on the no-op render vs Lightroom (dE00 mean, 512 px)',
           'tables_sha256': T.man['sha256'], 'overall': summary(rows), 'covered': sum('ours' in r for r in rows), 'n': len(rows),
           'looks': {k: summary(v) for k, v in by.items()}, 'rows': rows}
    (WORK / f'validate_batch_{T.man["sha256"][:8]}.json').write_text(json.dumps(res, indent=1))
    print('overall', res['overall'], 'covered', res['covered'], '/', res['n'])
    for k, v in sorted(res['looks'].items(), key=lambda kv: -kv[1].get('n', 0)): print(f'{k[:16]:16s}', v)
    return res


def photo_order(out_dir, fast_dir):
    """Where the look sits relative to the image-adaptive tone sliders, on LKP1's order photos. For each photo and tool T
    (Lightroom renders: no-op N, look L, T alone R_T, T with the look R_TL), dE00 to R_TL of:
      lr_after   LUT(R_T)                          Lightroom's own T, then the measured look (exact T)
      ours_after LUT(ours_T(N))   ours_before ours_T(LUT(N))     the fast renderer's T in each order (what we would ship)
      none       R_T                                the look left out."""
    import recipe_renderer as rr
    import jpath_fast as fx
    T = Looks(out_dir); I = identity().astype(np.float32); ex = jobs_and_exports(TAG_P); F = fx.Fast(fast_dir=fast_dir)
    by = defaultdict(dict)
    for j, p in ex:
        if j['kind'] == 'noop': by[j['family']]['N'] = p
        elif j['kind'] == 'look_order_base': by[j['family']]['L'] = p; by[j['family']]['uuid'] = j['uuid']
        elif j['kind'] == 'tool': by[j['family']][('T', j['tool'])] = (p, j['setting'])
        elif j['kind'] == 'order': by[j['family']][('TL', j['tool'])] = p
    rows = []
    for fam, d in by.items():
        if 'L' not in d: continue
        N = _img(d['N']); LUT = I + T.delta(d['uuid'], 1.0); look = lambda x: rr.lut_apply(np.clip(x, 0, 1), LUT)
        for t in PHOTO_ORDER:
            if ('T', t) not in d or ('TL', t) not in d: continue
            (pt, setting), RTL = d[('T', t)], _img(d[('TL', t)]); RT = _img(pt)
            rec = rr.recipe_from_settings({k: v for k, v in setting.items()})
            oursT = lambda x: fx.render(x, rec, F)[0]
            r = {'family': fam[:8], 'tool': t, 'lr_after': _de(look(_arr(RT)), RTL), 'ours_after': _de(look(oursT(_arr(N))), RTL),
                 'ours_before': _de(oursT(look(_arr(N))), RTL), 'none': _de(RT, RTL), 'look_alone_check': _de(look(_arr(N)), _img(d['L']))}
            rows.append(r); print(r, flush=True)
    summ = {}
    for t in PHOTO_ORDER:
        v = [r for r in rows if r['tool'] == t]
        if v: summ[t] = {k: round(float(np.median([r[k] for r in v])), 3) for k in ('lr_after', 'ours_after', 'ours_before', 'none', 'look_alone_check')} | {
            'n': len(v), 'after_wins': sum(r['ours_after'] < r['ours_before'] for r in v)}
    for t, s in summ.items(): print(t, s)
    (WORK / 'order_photos.json').write_text(json.dumps({'summary': summ, 'rows': rows}, indent=1)); return summ


# ---------------------------------------------------------------- DEV / DEV2 with and without the look stage
def dev_scores(sets, fast_without, fast_with, cfg_without, cfg_with, out, frozen=True, only_looks=False):
    """Every pair of each set (name=dir with selection.json, cases/, lightroom/), at the 512-px scoring size
    (jpath_fast_eval's before512 and refs): fast and frozen renderers without the look (the recipe's jpeg_look removed:
    exactly the old behaviour) and with it (models folder / config with the measured tables), dE00 mean to Lightroom's
    render and to the human final. Pairs without a look render once (identical by construction)."""
    import recipe_renderer as rr
    import jpath_fast as fx
    import jpath_fast_eval as fe
    from dng_wb import CameraProfile
    from translate import translate
    F0, F1 = fx.Fast(fast_dir=fast_without), fx.Fast(fast_dir=fast_with)
    M0, M1 = (rr.Models(cfg_without), rr.Models(cfg_with)) if frozen else (None, None)
    res = json.loads(Path(out).read_text()) if Path(out).exists() else {'rows': []}; done = {(r['set'], r['variant']) for r in res['rows']}
    for name, spec in (s.split('=', 1) for s in sets):                # NAME=DIR or NAME=DIR:SELECTION.json
        D, sel = (Path(spec.split(':', 1)[0]), Path(spec.split(':', 1)[1])) if ':' in spec else (Path(spec), Path(spec) / 'selection.json')
        for r in json.loads(sel.read_text())['pairs']:
            if (name, r['variant']) in done: continue
            d = D / 'cases' / r['variant']; pid = r['family'][:8] + '_jpeg'
            t = translate((d / 'preview_after_settings.xmp').read_bytes(), (d / 'preview_before_settings.xmp').read_bytes(), CameraProfile(json.loads((d / 'dng_tags.json').read_text())))
            rec = rr.recipe_from_translation(t); rec0 = {k: v for k, v in rec.items() if k != 'jpeg_look'}
            if only_looks and 'jpeg_look' not in rec: continue
            x = fe.before512(d); lr, final = _refs(D, d, pid)
            row = {'set': name, 'variant': r['variant'], 'pid': pid, 'look': rr.jpeg_look_of(rec['jpeg_look']) if 'jpeg_look' in rec else None}
            for kind, R, A0, A1 in (('fast', lambda x, q, m: fx.render(x, q, m)[0], F0, F1), ('frozen', lambda x, q, m: rr.render(x, q, m)[0], M0, M1)):
                if kind == 'frozen' and not frozen: continue
                y0 = R(x, rec0, A0); row[f'{kind}_without_vs_lr'], row[f'{kind}_without_to_final'] = _de(y0, lr), _de(y0, final)
                row[f'{kind}_without_sha256'] = sha(np.ascontiguousarray(y0, np.float32).tobytes())
                if row['look'] is None: row[f'{kind}_with_vs_lr'], row[f'{kind}_with_to_final'] = row[f'{kind}_without_vs_lr'], row[f'{kind}_without_to_final']; continue
                try:
                    y1 = R(x, rec, A1); row[f'{kind}_with_vs_lr'], row[f'{kind}_with_to_final'] = _de(y1, lr), _de(y1, final)
                except rr.RenderError as e: row[f'{kind}_with_refused'] = str(e).replace('\n', ' | ')[:300]
            row['lr_to_final'] = _de(lr, final); res['rows'].append(row); Path(out).write_text(json.dumps(res, indent=1))
            print(json.dumps({k: v for k, v in row.items() if k != 'variant'}), flush=True)
    res['summary'] = dev_summary(res['rows']); Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res['summary'], indent=1))
    return res


def _refs(D, d, pid):
    import whole_recipe_check as wr
    from xtools_data import open_rgb
    return wr.at_scale(open_rgb(str(next((D / 'lightroom').glob(f'*{pid}.jpg'))))), wr.at_scale(open_rgb(str(d / 'preview_after.jpg')))


def dev_summary(rows):
    out = {}
    for name in sorted({r['set'] for r in rows}):
        for sub, v in (('all', [r for r in rows if r['set'] == name]), ('look_pairs', [r for r in rows if r['set'] == name and r['look']])):
            s = {'n': len(v)}
            for c in ('fast_without_vs_lr', 'fast_with_vs_lr', 'fast_without_to_final', 'fast_with_to_final', 'frozen_without_vs_lr', 'frozen_with_vs_lr',
                      'frozen_without_to_final', 'frozen_with_to_final', 'lr_to_final'):
                a = [r[c] for r in v if c in r]
                if a: s[c] = {'median': round(float(np.median(a)), 3), 'mean': round(float(np.mean(a)), 3), 'n': len(a)}
            s['refused_with'] = [r['pid'] for r in v if any(k.endswith('_with_refused') for k in r)]
            out[f'{name}:{sub}'] = s
    return out


# ---------------------------------------------------------------- R2 backup (Mac: the R2 profile stays there)
R2_PREFIX = 'research/jpath_looks_20261021'
BURNER = 'user@burner'


def backup_remote(remote_dir, sub, pattern='*', workers=4):
    """Back up the files of a burner folder (one level, matching pattern) to R2 under R2_PREFIX/sub/: the burner hashes
    them, each is streamed over ssh into memory (nothing is written on the Mac), checked against that hash, uploaded with
    its sha256 as metadata and verified by download. Writes R2_PREFIX/sub/SHA256SUMS last."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    import whole_recipe_check as wr
    out = subprocess.run(['ssh', '-n', BURNER, f'cd {remote_dir} && find . -maxdepth 1 -type f -name "{pattern}" -print0 | xargs -0 shasum -a 256'],
                         check=True, capture_output=True, text=True).stdout
    files = [(h, rel[2:] if rel.startswith('./') else rel) for h, rel in (l.split('  ', 1) for l in out.splitlines() if l)]
    r2 = wr.R2(cap_usd=0.5); key = lambda rel: f'{R2_PREFIX}/{sub}/{rel}'
    def put(f):
        h, rel = f; data = subprocess.run(['ssh', '-n', BURNER, f'cat {remote_dir}/{rel}'], check=True, capture_output=True).stdout
        if sha(data) != h: raise ValueError(f'{rel}: streamed bytes differ from the burner hash')
        r2.s3.put_object(Bucket=wr.BUCKET, Key=key(rel), Body=data, Metadata={'sha256': h}); return len(data)
    with ThreadPoolExecutor(workers) as ex: size = sum(ex.map(put, files))
    with ThreadPoolExecutor(workers) as ex: ok = sum(ex.map(lambda f: sha(r2.get(key(f[1]))) == f[0], files))
    sums = ''.join(f'{h}  {rel}\n' for h, rel in sorted(files, key=lambda f: f[1])).encode()
    r2.s3.put_object(Bucket=wr.BUCKET, Key=key('SHA256SUMS'), Body=sums, Metadata={'sha256': sha(sums)})
    print(f'{len(files)} files, {size / 2**20:.1f} MiB -> {wr.BUCKET}/{R2_PREFIX}/{sub}/; {ok}/{len(files)} verified by download')
    if ok != len(files): sys.exit('STOP: backup verification failed')
    return {'sub': sub, 'files': len(files), 'bytes': size, 'verified': ok, 'sha256sums': sha(sums)}


if __name__ == '__main__':
    a = sys.argv[1:]; cmd = a[0] if a else ''
    if cmd == 'chart-jobs': chart_jobs(a[1] if len(a) > 1 else TAG_C)
    elif cmd == 'photo-jobs': photo_jobs(a[1] if len(a) > 1 else TAG_P)
    elif cmd == 'build': build(a[1])
    elif cmd == 'order': order()
    elif cmd == 'validate': validate(a[1], '--no-analytic' not in a)
    elif cmd == 'validate-batch': validate_batch(a[1])
    elif cmd == 'photo-order': photo_order(a[1], a[2])
    elif cmd == 'backup':     # backup REMOTE_DIR SUB [PATTERN]   (Mac)
        print(json.dumps(backup_remote(a[1], a[2], a[3] if len(a) > 3 else '*')))
    elif cmd == 'dev':       # dev OUT.json FAST_WITHOUT FAST_WITH CFG_WITHOUT CFG_WITH NAME=DIR ... [--no-frozen]
        dev_scores([x for x in a[6:] if '=' in x], *a[2:6], a[1], frozen='--no-frozen' not in a, only_looks='--only-looks' in a)
    elif cmd == 'plan':
        for r in measured_looks(): print(r['name'], r['pairs'], r['uuid'])
        print(len(chart_plan()), 'chart jobs')
    else: sys.exit(__doc__)
