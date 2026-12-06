"""Measured JPEG-path operators for the global, non-adaptive tools (JPATH_PROBE_FINDINGS_20261019.md).

Each tool is the change Lightroom's JPEG path makes to a 25^3 colour chart at that setting (probe set 5,
`jpath_probes.py plan5`; the colour tools come from the XC batch, `charts.py`). A LUT is applied as a delta from the
same chart's no-op render, so it is exactly the identity at 0 and the chart's read noise cancels. Between measured
levels the delta interpolates linearly in the slider. White balance (incremental units) interpolates bilinearly over
its measured temperature x tint grid. Image-adaptive tools (Contrast, Whites +) and local tools are not here.

  jpath_ops.py build                  -> OPS_DIR/luts.npz (+ manifest.json with sha256 and levels)
  jpath_ops.py validate CHUNK [...]   each tool on the chunk's test photos vs Lightroom (dE00 at 512 px)
"""
import json, sys, time
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

OPS_DIR = Path('/path/to/jpath_20261019/ops')
XC_CHARTS = Path('/path/to/lr_x_20261018/charts.npz')
SCALAR = ('Exposure2012', 'Whites2012', 'Blacks2012')
# Whites + and Blacks - adapt to the image's max/min-channel tails. On 11 held-out photos the chart curve as is beats
# the interim GB model for Whites + at +50 (1.51 vs 2.42) and +100 (5.44 vs 7.93), so both sides use the chart.
ADAPTIVE_SIDE = {}


def num(v):
    return float(str(v).replace('+', ''))


def build():
    import charts as xc
    from common import SSD
    side = int(np.ceil(np.sqrt(xc.N ** 3))); L = {}; jobs, rc = [], {}
    for ps in ('JPPROBE5', 'JPPROBE6', 'JPPROBE7'):  # set 6 fills the incremental-WB grid out to +-100; set 7 re-measures its corrupt corner
        if not (SSD / 'out' / f'{ps}_manifest_receipts.json').exists(): continue
        jobs += json.loads((SSD / 'jobs' / f'{ps}_manifest.json').read_text())['jobs']; rc.update(json.loads((SSD / 'out' / f'{ps}_manifest_receipts.json').read_text()))
    for j in jobs:
        if j['job'] not in rc: continue
        lut = xc.read_lut(rc[j['job']]['output'], side)
        if j['tool'] == 'noop': key = 'noop'
        elif j['tool'] == 'wb': key = f"wb:{num(j['setting']['IncrementalTemperature']):g}:{num(j['setting']['IncrementalTint']):g}"
        else: key = f"{j['tool']}:{num(j['setting'][j['tool']]):g}"
        L[key] = lut.astype(np.float32)
    z = np.load(XC_CHARTS, allow_pickle=True)                     # colour tools, measured the same way (XC batch)
    for (fam, k), lut in zip(z['keys'], z['luts']):
        if fam in ('vibrance', 'saturation', 'noop'): L[f'xc:{fam}:{k}'] = lut.astype(np.float32)
    OPS_DIR.mkdir(parents=True, exist_ok=True); p = OPS_DIR / 'luts.npz'
    np.savez_compressed(p, keys=np.array(list(L)), luts=np.stack(list(L.values())))
    import recipe_renderer as rr
    (OPS_DIR / 'manifest.json').write_text(json.dumps({'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'sha256': rr.file_sha256(p),
                                                       'code': rr.file_sha256(__file__), 'keys': list(L)}, indent=1))
    print(len(L), 'LUTs ->', p)


@lru_cache(None)
def luts():
    z = np.load(OPS_DIR / 'luts.npz'); return dict(zip([str(k) for k in z['keys']], z['luts']))


def identity(n=25):
    g = np.linspace(0, 1, n, dtype=np.float32); return np.stack(np.meshgrid(g, g, g, indexing='ij'), -1)


def levels(tool):
    return sorted(num(k.split(':')[1]) for k in luts() if k.startswith(tool + ':'))


def delta(tool, v):
    """LUT delta (25^3 x 3) of a scalar tool at slider v, linear between measured levels and 0 (= no change)."""
    if v == 0: return np.zeros_like(identity())
    L = luts(); lv = sorted(set(levels(tool)) | {0.0}); d0 = L['noop']
    if not lv[0] <= v <= lv[-1]: raise ValueError(f'{tool}={v:g} outside measured levels [{lv[0]:g}, {lv[-1]:g}]')
    i = max(k for k in range(len(lv) - 1) if lv[k] <= v) if v < lv[-1] else len(lv) - 2; a, b = lv[i], lv[i + 1]; t = (v - a) / (b - a)
    D = lambda x: np.zeros_like(d0) if x == 0 else L[f'{tool}:{x:g}'] - d0
    return (1 - t) * D(a) + t * D(b)


WB_REPAIR = True
WB_BAD = ((-100, 30), (-100, 60), (-100, 80), (-100, 100), (-80, 60), (-80, 80), (-80, 100), (-60, 60), (-60, 80), (-60, 100),
          (-40, 80), (-40, 100))
# Measured grid points in the cool+magenta corner that render neutrals yellow-green (b* about +60, a* about -50) where their
# neighbours are blue-magenta: a reversal of up to 100 b* that made Temperature/Tint non-monotonic there
# (JPATH_PROBE_FINDINGS_20261019.md, "What RL would do to the fast renderer"). This is Lightroom's own behaviour: probe set 7
# (burner Lightroom, 22 Oct) re-rendered the 12 points on set 6's chart bytes and matched set 6 to 0.000 dE00 on every
# patch, controls included (rl_probe_20261021/fixes/wb_set7_compare.json). WB_REPAIR departs from Lightroom on purpose: our
# renderer is the executor, and a cliff there is a reward an RL policy can farm. No DEV/DEV2 human recipe reaches the corner.
# With WB_REPAIR each point is rebuilt from the measured trend of its row (the stored luts.npz is unchanged):
#   rows whose last good Tint is >= 30 (-80, -60, -40): linear extrapolation along Tint from the row's two last good points;
#   the -100 row (good only up to Tint 0): the repaired -80 row plus the -100/-80 offset measured at the row's last good Tint.


@lru_cache(None)
def wb_repaired():
    """luts() with the WB_BAD points rebuilt (see WB_REPAIR); the other entries are the same arrays."""
    L = dict(luts()); bad = {(float(t), float(n)) for t, n in WB_BAD}
    T = sorted({num(k.split(':')[1]) for k in L if k.startswith('wb:')}); N = sorted({num(k.split(':')[2]) for k in L if k.startswith('wb:')})
    key = lambda t, n: f'wb:{t:g}:{n:g}'
    for t, n in sorted(bad, key=lambda p: (-p[0], p[1])):                      # warm rows first: the -100 row reads the -80 row
        good = [m for m in N if m < n and (t, m) not in bad and key(t, m) in L]; n2 = good[-1]
        if n2 >= 30:
            n1 = good[-2]; d1, d2 = L[key(t, n1)], L[key(t, n2)]; L[key(t, n)] = (d2 + (n - n2) / (n2 - n1) * (d2 - d1)).astype(d2.dtype)
        else:
            tu = T[T.index(t) + 1]; L[key(t, n)] = (L[key(tu, n)] + L[key(t, n2)] - L[key(tu, n2)]).astype(L[key(t, n2)].dtype)
    return L


def wb_delta(temp, tint):
    """Bilinear over the measured incremental-WB grid (probe set 5: temp -60..60 x tint -60..60)."""
    L = wb_repaired() if WB_REPAIR else luts(); d0 = L['noop']; T = sorted({num(k.split(':')[1]) for k in L if k.startswith('wb:')} | {0.0})
    N = sorted({num(k.split(':')[2]) for k in L if k.startswith('wb:')} | {0.0})
    if not (T[0] <= temp <= T[-1] and N[0] <= tint <= N[-1]): raise ValueError(f'WB {temp:g}/{tint:g} outside the measured grid')
    br = lambda g, x: (max(k for k in range(len(g) - 1) if g[k] <= x) if x < g[-1] else len(g) - 2)
    i, j = br(T, temp), br(N, tint); ta = (temp - T[i]) / (T[i + 1] - T[i]); na = (tint - N[j]) / (N[j + 1] - N[j])
    D = lambda t, n: np.zeros_like(d0) if (t, n) == (0, 0) else L[f'wb:{t:g}:{n:g}'] - d0
    return ((1 - ta) * (1 - na) * D(T[i], N[j]) + ta * (1 - na) * D(T[i + 1], N[j]) + (1 - ta) * na * D(T[i], N[j + 1]) + ta * na * D(T[i + 1], N[j + 1]))


def xc_delta(fam, key):
    L = luts(); return L[f'xc:{fam}:{key}'] - L['xc:noop:noop']


def vibsat_delta(vib, sat):
    """Vibrance and Saturation from the XC charts (levels -100..100 by 25), deltas summed (single-slider measurements)."""
    out = np.zeros_like(identity())
    for fam, k, v in (('vibrance', 'Vibrance', vib), ('saturation', 'Saturation', sat)):
        if not v: continue
        lv = sorted({num(x.split('=')[1]) for x in [kk.split(':', 2)[2] for kk in luts() if kk.startswith(f'xc:{fam}:')]} | {0.0})
        i = max(q for q in range(len(lv) - 1) if lv[q] <= v) if v < lv[-1] else len(lv) - 2; a, b = lv[i], lv[i + 1]; t = (v - a) / (b - a)
        D = lambda x: np.zeros_like(out) if x == 0 else xc_delta(fam, f'{k}={x:g}')
        out = out + (1 - t) * D(a) + t * D(b)
    return out


def apply(x, d):
    """Float sRGB image x (H, W, 3) through identity + delta d (trilinear, recipe_renderer.lut_apply)."""
    import recipe_renderer as rr
    return rr.lut_apply(x, identity() + d)


def op_for(tool, setting):
    """The measured delta for one batch job's tool and setting, or None if this module does not cover it."""
    if tool in SCALAR:
        v = num(setting[tool])
        if ADAPTIVE_SIDE.get(tool) == 'positive' and v > 0: return None
        return delta(tool, v)
    if tool == 'wb': return wb_delta(num(setting['IncrementalTemperature']), num(setting['IncrementalTint']))
    if tool == 'vibsat': return vibsat_delta(num(setting.get('Vibrance', 0)), num(setting.get('Saturation', 0)))
    return None


# ---------------------------------------------------------------- validation on real test photos
def validate(chunks, root):
    """Every test-photo render of a covered tool: dE00(op(no-op render), Lightroom) vs dE00(no-op, Lightroom), 512 px."""
    import whole_recipe_check as wr
    from PIL import Image
    from xtools_data import open_rgb
    import recipe_renderer as rr
    rows = []
    for c in chunks:
        d = Path(root) / c; man = json.loads((d / f'JP{c}_manifest.json').read_text()); rc = json.loads((d / f'JP{c}_manifest_receipts.json').read_text())
        exp = lambda j: d / 'processed' / Path(rc[j['job']]['output']).name
        noop = {j['family']: exp(j) for j in man['jobs'] if j['tool'] == 'noop' and j['job'] in rc}
        for j in man['jobs']:
            if j['split'] != 'test' or j['job'] not in rc or j['family'] not in noop: continue
            tool, st = j['tool'], j['setting']
            if tool not in ('Exposure2012', 'Whites2012', 'Blacks2012', 'Contrast2012', 'wb', 'vibsat') or not covers(tool, st): continue
            n = wr.at_scale(open_rgb(str(noop[j['family']]))); lr = wr.at_scale(open_rgb(str(exp(j))))
            try: ours = Image.fromarray(rr.to_u8(run(tool, np.asarray(n, np.float32) / 255, st)))
            except ValueError as e: rows.append({'tool': tool, 'setting': st, 'skipped': str(e)}); continue
            rows.append({'chunk': c, 'family': j['family'][:8], 'tool': j['tool'], 'setting': j['setting'],
                         'ours': wr.metrics(ours, lr)['dE00_mean'], 'do_nothing': wr.metrics(n, lr)['dE00_mean']})
    by = {}
    for r in rows:
        if 'ours' in r: by.setdefault(r['tool'], []).append(r)
    summ = {t: {'n': len(v), 'ours_median': round(float(np.median([r['ours'] for r in v])), 3), 'do_nothing_median': round(float(np.median([r['do_nothing'] for r in v])), 3),
                'ours_max': round(max(r['ours'] for r in v), 3)} for t, v in by.items()}
    for t, v in summ.items(): print(f"{t:14s} n={v['n']:3d}  ours median {v['ours_median']:.3f} (max {v['ours_max']:.2f})  do-nothing {v['do_nothing_median']:.3f}")
    return {'summary': summ, 'rows': rows}




# ---------------------------------------------------------------- Contrast: pivot-relative curve (probe sets 1-3)
# Pivot rule fitted on 62 real photos (P0-P3, T1, T2 Contrast renders, |v| >= 30; per-photo pivots from a 1-D fit
# of this operator): pivot L* = a * mean L* + b (r = 0.72; leave-one-photo-out |error| 4.35 L* vs 5.86 for a
# constant pivot; median L* 4.41, trimmed mean 4.34). The exact statistic Lightroom uses is still open.
PIVOT_MEAN_L = (0.403, 36.47)


def logavg(rgb01):
    import recipe_renderer as rr
    Y = rr.srgb_dec(np.clip(rgb01, 0, 1)) @ np.array([0.2126, 0.7152, 0.0722]); return float(np.exp(np.log(Y + 1e-4).mean()))


def pivot_of(rgb01):
    """Contrast pivot (linear luminance) of an image: PIVOT_MEAN_L on its mean L*."""
    import recipe_renderer as rr
    a, b = PIVOT_MEAN_L; L = a * float(np.mean(rr.rgb_to_lab(np.clip(rgb01, 0, 1)[::4, ::4])[..., 0])) + b
    return float(rr.srgb_dec(rr.lab_to_rgb(np.array([[L, 0.0, 0.0]]))[0, 0]))


CONTRAST_FILE = 'contrast.json'      # baked chart branches + chart A pivot (bake_contrast); its sha256 sits in the manifest


def _contrast_baked():
    """The baked Contrast branches and pivot from OPS_DIR/contrast.json, or None when the folder has none (then they
    are rebuilt from the probe exports, which needs the study SSD's manifests and receipts)."""
    p = OPS_DIR / CONTRAST_FILE
    if not p.exists(): return None
    import recipe_renderer as rr
    want = json.loads((OPS_DIR / 'manifest.json').read_text()).get('contrast_sha256')
    if want != rr.file_sha256(p): raise ValueError(f'{p} differs from its manifest (contrast_sha256)')
    return json.loads(p.read_text())


def _probe_contrast_exports(local_jobs=None):
    """{level: chart A Contrast export path}: from the study SSD's probe manifests and receipts, or (local_jobs = the
    probe job folder) from the job JPEGs themselves, settings read from each job's embedded XMP, exports in processed/."""
    import re
    out = {}
    if local_jobs is None:
        from common import SSD
        for tag in ('JPPROBE', 'JPPROBE2'):
            man = json.loads((SSD / 'jobs' / f'{tag}_manifest.json').read_text()); rc = json.loads((SSD / 'out' / f'{tag}_manifest_receipts.json').read_text())
            for j in man['jobs']:
                if j['chart'] == 'A' and j['tool'] == 'Contrast2012' and j['job'] in rc: out[num(j['setting']['Contrast2012'])] = rc[j['job']]['output']
        return out
    for p in sorted(Path(local_jobs).glob('JPPROBE*_*.jpg')):
        tag, _, chart, tool = p.stem.split('_', 3); e = Path(local_jobs) / 'processed' / p.name
        if tag not in ('JPPROBE', 'JPPROBE2') or chart != 'A' or tool != 'Contrast2012' or not e.exists(): continue
        s = {k.decode(): v.decode() for k, v in re.findall(rb'crs:([A-Za-z0-9]+)="([^"]*)"', p.read_bytes())}
        out[num(s['Contrast2012'])] = str(e)
    return out


def _probe_noop_A(local_jobs=None):
    """Chart A's no-op export: jpath_ident's lookup, or the local probe job folder's."""
    import jpath_ident as ji
    if local_jobs is None: return ji.noop('A')
    return ji.img(str(next(p for p in sorted((Path(local_jobs) / 'processed').glob('JPPROBE_*_A_noop.jpg')))))


def contrast_branches_measured(local_jobs=None):
    """(branches, chart A pivot code) rebuilt from the probe exports: {level: (lower x->y, upper u->v)} in log2
    luminance relative to the chart's pivot, from chart A's neutral tiles (main probes +-25/50/100, supplement +-75).
    Lower: y(x) for x < 0. Upper: v(u), u = x / x_w, v = y / x_w."""
    import jpath_ident as ji, recipe_renderer as rr
    lin = lambda c: rr.srgb_dec(np.asarray(c, float) / 255)
    z = ji.tile_medians(_probe_noop_A(local_jobs), 'A'); n = np.array([z[k] for k in range(48)]).mean(1)
    exports = _probe_contrast_exports(local_jobs)
    t = ji.tile_medians(ji.img(exports[100.0]), 'A'); d = np.array([t[k] for k in range(48)]).mean(1) - n     # pivot: +100 crosses identity
    k = np.where((d[:-1] < 0) & (d[1:] >= 0) & (n[:-1] > 15))[0][0]; pivot = float(np.interp(0, [d[k], d[k + 1]], [n[k], n[k + 1]]))
    p = lin(pivot); xw = -np.log2(p); out = {}
    for v, path in sorted(exports.items()):
        t = ji.tile_medians(ji.img(path), 'A'); o = np.array([t[k] for k in range(48)]).mean(1); m = (n > 3) & (o > 1) & (o < 254) & (n < 254)
        x = np.log2(lin(n[m]) / p); y = np.log2(lin(o[m]) / p); lo, hi = x < 0, x >= 0
        out[v] = ((x[lo], y[lo]), (np.r_[0, x[hi] / xw, 1], np.r_[0, y[hi] / xw, 1]))
    return out, pivot


@lru_cache(None)
def contrast_branches():
    """{level: (lower x->y, upper u->v)}: baked (OPS_DIR/contrast.json) when present, else rebuilt from the probes."""
    b = _contrast_baked()
    if b is None: return contrast_branches_measured()[0]
    return {float(v): ((np.array(q['lower_x']), np.array(q['lower_y'])), (np.array(q['upper_u']), np.array(q['upper_v']))) for v, q in b['levels'].items()}


@lru_cache(None)
def ji_pivot_A():
    """Chart A's own pivot (code): where Contrast +100 crosses identity. Baked when OPS_DIR has contrast.json."""
    b = _contrast_baked()
    return float(b['pivot_A_code']) if b is not None else contrast_branches_measured()[1]


def bake_contrast(local_jobs=None):
    """Write OPS_DIR/contrast.json (branches and pivot at full float64 precision) and its sha256 into the manifest,
    so the renderer's Contrast no longer needs the probe manifests on the study SSD."""
    import recipe_renderer as rr
    B, pivot = contrast_branches_measured(local_jobs)
    lv = {f'{v:g}': {'lower_x': xl.tolist(), 'lower_y': yl.tolist(), 'upper_u': ul.tolist(), 'upper_v': vl.tolist()} for v, ((xl, yl), (ul, vl)) in sorted(B.items())}
    p = OPS_DIR / CONTRAST_FILE
    p.write_text(json.dumps({'what': 'jpath_ops Contrast: chart A branches in log2 luminance about the chart pivot, and that pivot (code)',
                             'source': 'study SSD probe manifests' if local_jobs is None else f'local probe jobs {local_jobs}',
                             'pivot_A_code': pivot, 'levels': lv}, indent=1))
    mp = OPS_DIR / 'manifest.json'; man = json.loads(mp.read_text()); man['contrast_sha256'] = rr.file_sha256(p); mp.write_text(json.dumps(man, indent=1))
    print('contrast ->', p, man['contrast_sha256'][:16], 'levels', list(lv), 'pivot', round(pivot, 4))


def contrast_neutral(l, v, p):
    """Linear luminance l -> l' for Contrast v about pivot p (linear); levels interpolate linearly in y."""
    B = contrast_branches(); lv = sorted(set(B) | {0.0}); xw = -np.log2(p); x = np.log2(np.maximum(l, 1e-6) / p)
    def y_at(level):
        if level == 0: return x
        (xl, yl), (ul, vl) = B[level]
        return np.where(x < 0, np.interp(x, xl, yl, left=None), xw * np.interp(np.clip(x / xw, 0, 1), ul, vl))
    i = max(k for k in range(len(lv) - 1) if lv[k] <= v) if v < lv[-1] else len(lv) - 2; a, b = lv[i], lv[i + 1]; t = (v - a) / (b - a)
    y = (1 - t) * y_at(a) + t * y_at(b)
    return np.where(l <= 0, 0.0, np.minimum(p * 2.0 ** y, 1.0))


def contrast(x, v, p=None):
    """Float sRGB image -> Contrast v (Melissa hue-preserving RGB tone, pivot from the image unless given)."""
    import recipe_renderer as rr
    if v == 0: return x
    p = pivot_of(x) if p is None else p; pp, unpp = rr.to_prophoto_lin, rr.from_prophoto_lin
    m = rr.srgb_enc(np.clip(pp(np.clip(x, 0, 1)), 0, None))                       # Melissa: ProPhoto primaries, sRGB transfer
    f = lambda e: rr.srgb_enc(contrast_neutral(rr.srgb_dec(np.clip(e, 0, 1)), v, p))
    return unpp(rr.srgb_dec(np.clip(rr._rgbtone(m, f), 0, None))).astype(np.float32)


# ---------------------------------------------------------------- renderer hook (recipe_renderer, 'jpath_ops' models key)
RANGES = {'Dehaze': (0, 100), 'Exposure2012': (-3, 3), 'Whites2012': (-100, 100), 'Blacks2012': (-100, 100), 'Contrast2012': (-100, 100),
          'wb': ((-60, 60), (-60, 60)), 'vibsat': ((-100, 100), (-100, 100))}


def dehaze_consts(v):
    """Structured Dehaze constants (jpath_dehaze.py) at slider v > 0 from OPS_DIR/dehaze_struct.json, or None."""
    p = OPS_DIR / 'dehaze_struct.json'
    if not p.exists() or v <= 0: return None
    k1, w1, g, s1 = json.loads(p.read_text())['k1_w1_gamma_s1']; u = v / 100; return k1 * u, w1 * u ** g, 1 + s1 * u


def covers(tool, s):
    """True when this module has a measured or structured operator for the stage's tool at this setting."""
    g = lambda k: float(s.get(k) or 0)
    if tool == 'Dehaze': return dehaze_consts(g('Dehaze')) is not None
    if tool == 'wb': return bool(g('IncrementalTemperature') or g('IncrementalTint')) and not (g('dmired') and not (g('IncrementalTemperature') or g('IncrementalTint')))
    return tool in ('Exposure2012', 'Whites2012', 'Blacks2012', 'Contrast2012', 'vibsat')


def ranges(tool, s):
    g = lambda k: float(s.get(k) or 0)
    if tool == 'wb':                                 # the measured grid's own extent (probe set 5: +-60; with set 6: +-100)
        T = [num(k.split(':')[1]) for k in luts() if k.startswith('wb:')]; N = [num(k.split(':')[2]) for k in luts() if k.startswith('wb:')]
        return [('IncrementalTemperature', g('IncrementalTemperature'), min(T), max(T)), ('IncrementalTint', g('IncrementalTint'), min(N), max(N))]
    if tool == 'vibsat': return [('Vibrance', g('Vibrance'), *RANGES['vibsat'][0]), ('Saturation', g('Saturation'), *RANGES['vibsat'][1])]
    return [(tool, g(tool), *RANGES[tool])]


def run(tool, c, s):
    """Measured operator on an in-range float sRGB image c."""
    g = lambda k: float(s.get(k) or 0)
    if tool == 'Contrast2012': return contrast(c, g('Contrast2012'))
    if tool == 'Dehaze':
        import jpath_dehaze as jd
        return jd.apply(c, *dehaze_consts(g('Dehaze')))
    if tool == 'wb': return apply(c, wb_delta(g('IncrementalTemperature'), g('IncrementalTint')))
    if tool == 'vibsat': return apply(c, vibsat_delta(g('Vibrance'), g('Saturation')))
    return apply(c, delta(tool, g(tool)))

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'build': build()
    elif cmd == 'bake-contrast':                 # jpath_ops.py bake-contrast OPS_DIR [--local-jobs DIR]
        args = sys.argv[2:]; OPS_DIR = Path(args[0])
        bake_contrast(args[args.index('--local-jobs') + 1] if '--local-jobs' in args else None)
    elif cmd == 'validate':
        args = sys.argv[2:]; root = args[args.index('--root') + 1] if '--root' in args else str(Path.home() / 'lrxm' / 'jpath' / 'chunks')
        res = validate([a for a in args if not a.startswith('--') and a != root], root)
        (OPS_DIR / 'validate.json').write_text(json.dumps(res, indent=1))
    else: sys.exit(__doc__)
