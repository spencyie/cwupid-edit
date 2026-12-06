"""Quick JPEG-path operator fits (HANDOFF_LOCAL_AGENT_JPEG_PATH_20261019 step 4, simple families first). Runs on the burner.

Every scalar tool is fitted as the change from the photo's own no-op Lightroom render (jpath_batch.py), never from a
raw render: E = Lab(Lightroom render with the setting) - Lab(Lightroom no-op render), both at FIT_W px wide (Lanczos,
read through xtools_data.open_rgb as scoring does). Model per tool: one HistGradientBoostingRegressor per Lab channel
on per-pixel features of the no-op render (features(): pixel Lab, band-pass L, local means, image L percentiles) and
the tool's slider values. In the renderer the effect is predicted at FIT_W from the carrier, upsampled and added in
Lab (as tone_final's tone ops). Photos are split for a held-out score: every fifth training photo (manifest order)
is held out of the fit; scores compare the model with doing nothing on those renders.

Chunks live on the burner under CHUNKS/<chunk>/ (job inputs, processed/ exports, manifest, receipts).

Usage (burner, from open_items/):
  jpath_fit.py fit --chunks P0[,P1..] --out DIR [--tools a,b]   -> DIR/<tool>.pkl, DIR/manifest.json
  jpath_fit.py noop-gap --chunks P0                            Lightroom's no-op render vs the before JPEG (dE00)
  jpath_fit.py exposure-check --chunks P0 [--models DIR]       analytic Exposure (and the GB fit) vs Lightroom's JPEG path
"""
import json, pickle, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

CHUNKS = Path.home() / 'lrxm' / 'jpath' / 'chunks'
FIT_W = 512                       # the scoring scale of whole_recipe_check (512 px long edge)
PIX_PER_RENDER = 6000
ZERO_PER_PHOTO = 1500             # v = 0 rows with E = 0, so every model returns to no change at the default
# tool -> slider fields (values are features, in this order); the batch's job label is the tool name
TOOLS = {'Exposure2012': ('Exposure2012',), 'Contrast2012': ('Contrast2012',), 'Highlights2012': ('Highlights2012',),
         'Shadows2012': ('Shadows2012',), 'Whites2012': ('Whites2012',), 'Blacks2012': ('Blacks2012',), 'Texture': ('Texture',),
         'Clarity2012': ('Clarity2012',), 'Dehaze': ('Dehaze',), 'LuminanceSmoothing': ('LuminanceSmoothing',),
         'ColorNoiseReduction': ('ColorNoiseReduction',), 'wb': ('IncrementalTemperature', 'IncrementalTint'),
         'vibsat': ('Vibrance', 'Saturation'), 'sharpen': ('Sharpness', 'SharpenRadius', 'SharpenDetail', 'SharpenEdgeMasking')}
DEFAULTS = {'SharpenRadius': 1.0, 'SharpenDetail': 25.0, 'SharpenEdgeMasking': 0.0}


def num(v, d=0.0):
    try: return float(str(v).replace('+', ''))
    except (TypeError, ValueError): return d


def values(tool, s):
    return [num(s.get(k), DEFAULTS.get(k, 0.0)) for k in TOOLS[tool]]


def at_width(im, w=FIT_W):
    from PIL import Image
    im = im.copy(); im.thumbnail((w, w), Image.LANCZOS); return im


def lab_of(im):
    import recipe_renderer as rr
    return rr.rgb_to_lab(np.asarray(im, np.float64) / 255)


def features(lab):
    """(h*w, 12) per-pixel features of a Lab image at FIT_W: Lab, chroma, band-pass L (1 and 3 px), local mean L
    (8 and 32 px), local mean a/b (16 px) and the image's L* 5/50/95 percentiles."""
    import cv2
    L, a, b = (np.ascontiguousarray(lab[..., i], np.float32) for i in range(3))
    g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    p = np.percentile(L, [5, 50, 95]).astype(np.float32)
    F = [L, a, b, np.hypot(a, b), L - g(L, 1), L - g(L, 3), g(L, 8), g(L, 32), g(a, 16), g(b, 16)]
    F = np.stack([f.ravel() for f in F], 1)
    return np.concatenate([F, np.tile(p, (len(F), 1))], 1).astype(np.float32)


def features_v2(lab, rgb=None):
    """features() plus what the probes and photos showed matters (JPATH_PROBE_FINDINGS_20261019.md): an edge-preserving
    bilateral base (5% of the width, L* range 20) and a very wide base (20%), and image statistics for the adaptive
    tools: L* percentiles 1/25/75/99, the max-channel p98 (Whites +) and the min-channel p0.1 (Blacks -), in codes."""
    import cv2
    L = np.ascontiguousarray(lab[..., 0], np.float32); W = L.shape[1]
    B5 = cv2.bilateralFilter(L, -1, 20, 0.05 * W); G20 = cv2.GaussianBlur(L, (0, 0), 0.20 * W)
    if rgb is None:
        import recipe_renderer as rr
        rgb = np.clip(rr.lab_to_rgb(lab.astype(np.float64)), 0, 1)
    st = np.array([*np.percentile(L, [1, 25, 75, 99]), np.percentile(rgb.max(-1), 98) * 255, np.percentile(rgb.min(-1), 0.1) * 255], np.float32)
    extra = np.stack([B5.ravel(), G20.ravel(), (L - B5).ravel()], 1)
    return np.concatenate([features(lab), extra, np.tile(st, (L.size, 1))], 1).astype(np.float32)


def design(F, v):
    return np.concatenate([F, np.tile(np.float32(v), (len(F), 1))], 1)


def features_v3(lab, rgb=None):
    """features_v2() plus the dark-channel structure Dehaze follows on the probes (JPATH_PROBE_FINDINGS_20261019.md):
    the pixel's min channel, its dark channel (min channel eroded over 1% and 4% of the width) and a guided-filtered
    dark channel, and image statistics: min-channel p1/p5/p50 (the dark floor Dehaze's veil tracks) and the airlight
    (mean colour of the brightest 0.1% of the 1% dark channel), in codes."""
    import cv2
    import recipe_renderer as rr
    if rgb is None: rgb = np.clip(rr.lab_to_rgb(lab.astype(np.float64)), 0, 1)
    rgb = rgb.astype(np.float32); W = rgb.shape[1]; mn = rgb.min(-1)
    er = lambda x, f: cv2.erode(x, np.ones((2 * max(1, int(f * W)) + 1,) * 2, np.uint8))
    d1, d4 = er(mn, 0.01), er(mn, 0.04); Y = np.ascontiguousarray(rgb @ np.float32([0.2126, 0.7152, 0.0722]))
    r = max(1, int(0.01 * W)); m = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1)); mI, mp = m(Y), m(d1)
    a = (m(Y * d1) - mI * mp) / (m(Y * Y) - mI * mI + 1e-3); g = m(a) * Y + m(mp - a * mI)
    n = max(1, d1.size // 1000); A = rgb.reshape(-1, 3)[np.argsort(d1.ravel())[-n:]].mean(0)
    st = np.array([*np.percentile(mn, [1, 5, 50]), A.mean(), A.min()], np.float32) * 255
    pix = np.stack([mn.ravel(), d1.ravel(), d4.ravel(), g.ravel()], 1) * 255
    return np.concatenate([features_v2(lab, rgb), pix, np.tile(st, (mn.size, 1))], 1).astype(np.float32)


FEATURES = {1: features, 2: features_v2, 3: features_v3}


class JPathModel:
    """A fitted tool: predict(lab at FIT_W, values) -> Lab effect at that size. feat: 1 = features(), 2 = features_v2(),
    3 = features_v3()."""
    def __init__(self, tool, models, span, feat=1):
        self.tool, self.models, self.span, self.feat = tool, models, span, feat

    def effect(self, lab, v):
        X = design(FEATURES[getattr(self, 'feat', 1)](lab), v)
        return np.stack([m.predict(X) for m in self.models], 1).reshape(lab.shape)


class SignedModel:
    """Separate fits for negative and positive values of a one-slider tool (Dehaze: adding haze and removing it are
    different operations on the probes and photos); v = 0 is no change."""
    def __init__(self, tool, neg, pos, span):
        self.tool, self.neg, self.pos, self.span = tool, neg, pos, span
        self.feat = (neg or pos).feat

    def effect(self, lab, v):
        m = self.neg if v[0] < 0 else self.pos if v[0] > 0 else None
        return np.zeros(lab.shape) if m is None else m.effect(lab, v)


# ---------------------------------------------------------------- data
def load_chunk(chunk):
    d = CHUNKS / chunk
    man = json.loads((d / f'JP{chunk}_manifest.json').read_text()); rc = json.loads((d / f'JP{chunk}_manifest_receipts.json').read_text())
    for j in man['jobs']:                    # the manifest names Lightroom-Mac paths; on the burner both sit in the chunk folder
        e = d / 'processed' / Path(rc[j['job']]['output']).name if j['job'] in rc else None
        j['input'] = d / j['job']; j['export'] = e if e and e.exists() else None
    return man


def pairs(chunks, tool):
    """[(photo family, split, values, noop export, render export)] for one tool over the chunks."""
    out = []
    for c in chunks:
        man = load_chunk(c); noop = {j['family']: j['export'] for j in man['jobs'] if j['tool'] == 'noop' and j['export']}
        for j in man['jobs']:
            if j['tool'] == tool and j['export'] and j['family'] in noop:
                out.append((j['family'], j['split'], values(tool, j['setting']), noop[j['family']], j['export']))
    return out


def held_out(families):
    """Every fifth photo in first-seen order is held out of the fit."""
    order = list(dict.fromkeys(families)); return {f for i, f in enumerate(order) if i % 5 == 4}


def render_lab(path):
    from xtools_data import open_rgb
    return lab_of(at_width(open_rgb(str(path))))


def score_pairs(m, pairs_, lab):
    """[(dE00 model vs render, dE00 no-op vs render)] at FIT_W for (family, split, values, noop, render) rows."""
    from skimage.color import deltaE_ciede2000
    out = []
    for _, _, v, n, r in pairs_:
        N, R = lab(n), lab(r)
        if N.shape == R.shape: out.append((float(deltaE_ciede2000(N + m.effect(N, v), R).mean()), float(deltaE_ciede2000(N, R).mean())))
    return out


def summary(sc):
    return {'n': len(sc), 'model_median': round(float(np.median([a for a, _ in sc])), 3), 'do_nothing_median': round(float(np.median([b for _, b in sc])), 3)} if sc else None


FEAT = 1                          # feature set for new fits (2: features_v2)


SIGN_SPLIT = set()                # tools fitted separately for negative and positive values (SignedModel)


def _gb(P, hold, tool, lab, seed, feat):
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(seed); X, Y = [], []; ff = FEATURES[feat]; fams = {}
    for p in P:
        if p[0] not in hold: fams.setdefault(p[0], []).append(p)
    for fam, ps in fams.items():                 # one photo at a time: features of ~300 photos do not fit in 8 GB
        N = lab(ps[0][3]); F = ff(N)
        for _, _, v, n, r in ps:
            R = lab(r)
            if N.shape != R.shape: continue
            E = (R - N).reshape(-1, 3); i = rng.choice(len(F), min(PIX_PER_RENDER, len(F)), replace=False)
            X.append(design(F[i], v)); Y.append(E[i])
        i = rng.choice(len(F), min(ZERO_PER_PHOTO, len(F)), replace=False)  # the default itself: no change
        X.append(design(F[i], [0.0] * len(TOOLS[tool]))); Y.append(np.zeros((len(i), 3)))
    X, Y = np.concatenate(X), np.concatenate(Y)
    models = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=40,
                                            l2_regularization=1.0, random_state=seed).fit(X, Y[:, k]) for k in range(3)]
    vals = np.array([p[2] for p in P]); span = [[float(vals[:, k].min()), float(vals[:, k].max())] for k in range(vals.shape[1])]
    return JPathModel(tool, models, span, feat), len(X)


def fit_tool(tool, chunks, seed=0):
    allp = pairs(chunks, tool); P = [p for p in allp if p[1] == 'train']
    if len(P) < 4: return None, {'tool': tool, 'skipped': f'{len(P)} training renders'}
    hold = held_out([p[0] for p in P]); t0 = time.time()
    from functools import lru_cache
    lab = lru_cache(maxsize=64)(lambda p: render_lab(p))
    if tool in SIGN_SPLIT:
        neg, nn = _gb([p for p in P if p[2][0] < 0], hold, tool, lab, seed, FEAT); pos, np_ = _gb([p for p in P if p[2][0] > 0], hold, tool, lab, seed, FEAT)
        vals = np.array([p[2] for p in P]); m = SignedModel(tool, neg, pos, [[float(vals[:, 0].min()), float(vals[:, 0].max())]]); rows = nn + np_
    else:
        m, rows = _gb(P, hold, tool, lab, seed, FEAT)
    test = [p for p in allp if p[1] == 'test']; sc = score_pairs(m, test, lab)
    by_v = {}
    for p, s in zip([p for p in test if lab(p[3]).shape == lab(p[4]).shape], sc): by_v.setdefault(str(p[2]), []).append(s)
    rec = {'tool': tool, 'fields': list(TOOLS[tool]), 'feat': FEAT, 'sign_split': tool in SIGN_SPLIT, 'renders_fit': int(sum(p[0] not in hold for p in P)), 'span': m.span,
           'fit_seconds': round(time.time() - t0, 1), 'rows': int(rows),
           'held_out_train_photos_dE00': summary(score_pairs(m, [p for p in P if p[0] in hold], lab)),
           'test_photos_dE00': summary(sc), 'test_by_value': {k: summary(v) for k, v in by_v.items() if len(v) >= 3}}
    return m, rec


def fit(chunks, out, tools=None):
    import recipe_renderer as rr
    out = Path(out); out.mkdir(parents=True, exist_ok=True); man = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
          'chunks': chunks, 'fit_w': FIT_W, 'code': {'jpath_fit.py': rr.file_sha256(__file__)}, 'ops': {}}
    for tool in tools or TOOLS:
        m, rec = fit_tool(tool, chunks); print(json.dumps(rec), flush=True)
        if m is None: man.setdefault('skipped', {})[tool] = rec['skipped']; continue
        p = out / f'{tool}.pkl'; p.write_bytes(pickle.dumps(m)); rec['sha256'] = rr.file_sha256(p); man['ops'][tool] = rec
    (out / 'manifest.json').write_text(json.dumps(man, indent=1)); print('models:', out)


def noop_gap(chunks):
    """How far Lightroom's JPEG path with zero settings is from the before JPEG itself (dE00 at 512 px)."""
    from skimage.color import deltaE_ciede2000
    rows = []
    for c in chunks:
        man = load_chunk(c)
        for j in man['jobs']:
            if j['tool'] != 'noop' or not j['export']: continue
            B, N = render_lab(j['input']), render_lab(j['export'])
            if B.shape != N.shape: rows.append({'family': j['family'], 'shape_differs': [B.shape, N.shape]}); continue
            import cv2
            bl = lambda x: np.stack([cv2.GaussianBlur(np.ascontiguousarray(x[..., c], np.float32), (0, 0), 2) for c in range(3)], -1)
            de = deltaE_ciede2000(B, N); rows.append({'family': j['family'], 'dE00_mean': round(float(de.mean()), 3), 'dE00_p95': round(float(np.percentile(de, 95)), 3),
                                                      'dE00_blur2': round(float(deltaE_ciede2000(bl(B), bl(N)).mean()), 3),
                                                      'dL': round(float((N - B)[..., 0].mean()), 3), 'db': round(float((N - B)[..., 2].mean()), 3)})
    v = [r['dE00_mean'] for r in rows if 'dE00_mean' in r]
    vb = [r['dE00_blur2'] for r in rows if 'dE00_blur2' in r]
    print(json.dumps({'photos': len(rows), 'median_dE00': round(float(np.median(v)), 3) if v else None, 'max_dE00': max(v) if v else None,
                      'median_dE00_blur2': round(float(np.median(vb)), 3) if vb else None, 'rows': rows}, indent=1))


def exposure_check(chunks, models_dir=None):
    """Handoff step 4: re-measure the analytic Exposure (recipe_renderer.exposure: inverse ACR3 base tone, linear gain,
    forward tone) against Lightroom's JPEG path, including beyond +/-1 EV. Each Exposure render is compared at FIT_W with
    analytic(no-op render, EV), with the GB fit when models_dir has one, and with doing nothing."""
    import recipe_renderer as rr
    from skimage.color import deltaE_ciede2000
    from xtools_data import open_rgb
    gb = pickle.loads((Path(models_dir) / 'Exposure2012.pkl').read_bytes()) if models_dir and (Path(models_dir) / 'Exposure2012.pkl').exists() else None
    rows = []
    for fam, split, v, n, r in pairs(chunks, 'Exposure2012'):
        N = np.asarray(at_width(open_rgb(str(n))), np.float32) / 255; Rl = render_lab(r); Nl = rr.rgb_to_lab(N.astype(np.float64))
        if Nl.shape != Rl.shape: continue
        A = rr.rgb_to_lab(np.clip(rr.exposure(N, v[0]), 0, 1).astype(np.float64))
        row = {'family': fam[:8], 'split': split, 'ev': v[0], 'analytic': round(float(deltaE_ciede2000(A, Rl).mean()), 3),
               'do_nothing': round(float(deltaE_ciede2000(Nl, Rl).mean()), 3)}
        if gb: row['gb'] = round(float(deltaE_ciede2000(Nl + gb.effect(Nl, v), Rl).mean()), 3)
        rows.append(row)
    band = lambda lo, hi: [x for x in rows if lo <= abs(x['ev']) < hi]
    med = lambda xs, k: round(float(np.median([x[k] for x in xs])), 3) if xs and k in xs[0] else None
    out = {b: {'n': len(xs), **{k: med(xs, k) for k in ('analytic', 'gb', 'do_nothing')}}
           for b, xs in (('|EV|<=1', band(0, 1.0001)), ('1<|EV|<=2', band(1.0001, 2.0001)), ('|EV|>2', band(2.0001, 9)))}
    print(json.dumps({'summary': out, 'rows': sorted(rows, key=lambda x: x['ev'])}, indent=1))


def main(argv):
    if len(argv) < 2: sys.exit(__doc__)
    cmd, args = argv[1], argv[2:]
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    chunks = opt('--chunks', '').split(',')
    if cmd == 'fit': fit(chunks, opt('--out'), opt('--tools', '').split(',') if opt('--tools') else None)
    elif cmd == 'noop-gap': noop_gap(chunks)
    elif cmd == 'exposure-check': exposure_check(chunks, opt('--models'))
    else: sys.exit(__doc__)


if __name__ == '__main__':
    import jpath_fit                       # run from the module so pickles name jpath_fit.JPathModel, not __main__
    jpath_fit.main(sys.argv)
