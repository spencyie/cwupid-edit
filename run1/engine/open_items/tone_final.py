"""Saved JPEG-path tone operators for the chained renderer: Contrast, Highlights, Whites, Blacks, Texture.

The earlier fits (fit_tone_ops.py, fit_tone_ops2.py, fit_tone_ops3.py) refit inside leave-one-photo-out loops and kept
only scores, so no model existed to render with. This module refits the variant each tool's report section selected,
once, on every existing Lightroom render for that tool, and saves it. It also holds the inference side, so fitting and
rendering share one copy of the feature code.

  tool         variant (why)                                                   input scale       data
  Contrast     global dL*(L*) + chroma curve (REPORT §10: beats LR's JPEG path) 384 px wide       T (8 photos)
  Blacks       global dL*(L*) + chroma curve (REPORT §10: beats LR's JPEG path) 384 px wide       T
  Highlights   gradient boosting, fit_tone_ops3 features (§21: within ~0.05)   384 px wide       T + T2 + T3
  Whites       gradient boosting, fit_tone_ops3 features (§21: closed)         384 px wide       T + T2 + T3
  Texture      per-channel multi-scale detail, guided (1,3,8,24) (§18: better)  native resolution T

Differences from the evaluated fits, all deliberate: (1) the T photos' before JPEGs are read colour-managed (Display P3
-> sRGB, xtools_data.open_rgb); the earlier fits read them as sRGB, which REPORT §25 showed costs Shadows accuracy;
(2) every photo is used for the final model, so the 8 T-batch photos are no longer held out for these tools; (3) the
curves are fitted at 384 px instead of 320 px. Each level keeps its own model; the renderer interpolates the effect
linearly between fitted levels (0 effect at 0) and refuses values outside the fitted range unless told to clamp.

Usage (Lightroom Mac; needs the study SSD for the T/T2/T3 manifests and renders):
  python3 tone_final.py fit [--out DIR]        -> DIR/<Op>_<level>.pkl + DIR/manifest.json   (default ROOT/final_tone)
"""
import hashlib, json, os, pickle, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TONE_W, CROP = 384, 768
SPEC = {   # op -> (method, scale, extra raw-only batches)
    'Contrast2012': ('curve', 'tone', False),
    'Blacks2012': ('curve', 'tone', False),
    'Highlights2012': ('gb', 'tone', True),
    'Whites2012': ('gb', 'tone', True),
    'Texture': ('detail', 'detail', False),
}
DETAIL_KIND, DETAIL_RADII = 'guided', (1, 3, 8, 24)     # tone_ops_fit2.json 'picked' for every Texture level
GB_RADII = {'tone': (2, 4, 8, 16, 32, 64), 'detail': (1, 2, 4, 8, 16, 32)}   # fit_tone_ops3.RADII
GB_PARAMS = dict(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=0.1, random_state=0)   # fit_tone_ops3.fit_predict
GB_PER_PHOTO = 5000                                     # fit_tone_ops3 with --extra (PER_PHOTO default)


# ---------------- feature code (verbatim copies; fit_tone_ops*.py import the SSD at module level) ----------------
def guided(I, p, r, eps):
    """fit_tone_ops2.guided: He et al. guided filter with box means; I is the guide, p the input."""
    import cv2
    k = (2 * r + 1, 2 * r + 1); m = lambda x: cv2.boxFilter(x, cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = m(I), m(p); a = (m(I * p) - mI * mp) / (m(I * I) - mI * mI + eps); b = mp - a * mI
    return m(a) * I + m(b)


def smooth(x, guide, kind, r):
    """fit_tone_ops2.smooth."""
    from scipy.ndimage import gaussian_filter
    if kind == 'none' or r == 0: return x
    if kind == 'gauss': return gaussian_filter(x, r)
    return guided(guide, x, int(r), 40.0)


def gb_features(Lab, mode):
    """fit_tone_ops3.features."""
    from scipy.ndimage import gaussian_filter
    L, a, b = Lab[..., 0], Lab[..., 1], Lab[..., 2]
    f = [L, a, b, np.hypot(a, b)]
    for r in GB_RADII[mode]:
        g = gaussian_filter(L, r); f += [g, L - g]
    f.append(guided(L, L, 16 if mode == 'tone' else 8, 40.0))
    m = gaussian_filter(L, 8); f.append(np.sqrt(np.maximum(gaussian_filter(L * L, 8) - m * m, 0)))
    for q in (1, 50, 99): f.append(np.full_like(L, np.percentile(L, q)))
    return np.stack([x.ravel() for x in f], 1).astype(np.float32)


CURVE_BINS = np.linspace(0, 100, 41)                    # fit_tone_ops.BINS


def fit_curve(pairs):
    """fit_tone_ops.fit_curve with sigma 0: per-L*-bin median dL* and chroma scale. pairs: [(Lab before, E raw)]."""
    L = np.concatenate([p[0][..., 0].ravel() for p in pairs]); dL = np.concatenate([p[1][..., 0].ravel() for p in pairs])
    C0 = np.concatenate([np.hypot(p[0][..., 1], p[0][..., 2]).ravel() for p in pairs])
    C1 = np.concatenate([np.hypot(p[0][..., 1] + p[1][..., 1], p[0][..., 2] + p[1][..., 2]).ravel() for p in pairs])
    idx = np.clip(np.digitize(L, CURVE_BINS) - 1, 0, len(CURVE_BINS) - 2)
    dLb = np.array([np.median(dL[idx == i]) if (idx == i).sum() > 20 else np.nan for i in range(len(CURVE_BINS) - 1)])
    cs = np.array([np.median((C1 / np.maximum(C0, 1))[(idx == i) & (C0 > 3)]) if ((idx == i) & (C0 > 3)).sum() > 20 else np.nan
                   for i in range(len(CURVE_BINS) - 1)])
    xs = (CURVE_BINS[:-1] + CURVE_BINS[1:]) / 2
    ok = ~np.isnan(dLb); dLb = np.interp(xs, xs[ok], dLb[ok]); ok = ~np.isnan(cs); cs = np.interp(xs, xs[ok], cs[ok]) if ok.any() else np.ones_like(xs)
    return {'xs': xs, 'dLb': dLb, 'cs': cs}


def curve_effect(Lab, m):
    """fit_tone_ops.apply_curve (sigma 0), returning the Lab effect."""
    L = Lab[..., 0]; E = np.zeros_like(Lab); E[..., 0] = np.interp(L, m['xs'], m['dLb'])
    s = np.interp(L, m['xs'], m['cs']); E[..., 1] = (s - 1) * Lab[..., 1]; E[..., 2] = (s - 1) * Lab[..., 2]
    return E


DETAIL_BINS = np.linspace(0, 100, 21); DETAIL_XS = (DETAIL_BINS[:-1] + DETAIL_BINS[1:]) / 2   # fit_tone_ops2.BINS/XS


def detail_feats(Lab, kind=DETAIL_KIND, radii=DETAIL_RADII):
    """fit_tone_ops2.detail_feats."""
    L = Lab[..., 0]
    return [np.stack([Lab[..., c] - smooth(Lab[..., c], L, kind, r) for r in radii], -1) for c in range(3)]


def fit_detail(train, kind=DETAIL_KIND, radii=DETAIL_RADII):
    """fit_tone_ops2.fit_detail."""
    K = len(radii); nb = len(DETAIL_XS); AtA = np.zeros((3, nb, K, K)); Atb = np.zeros((3, nb, K))
    for Lb, Er in train:
        F = detail_feats(Lb, kind, radii); idx = np.clip(np.digitize(Lb[..., 0], DETAIL_BINS) - 1, 0, nb - 1).ravel()
        for c in range(3):
            D = F[c].reshape(-1, K); y = Er[..., c].ravel()
            for b in np.unique(idx):
                s = idx == b; AtA[c, b] += D[s].T @ D[s]; Atb[c, b] += D[s].T @ y[s]
    alpha = np.zeros((3, nb, K))
    for c in range(3):
        reg = 1e-3 * np.eye(K) * max(np.trace(AtA[c].sum(0)) / (K * nb), 1e-6)
        for b in range(nb): alpha[c, b] = np.linalg.solve(AtA[c, b] + reg, Atb[c, b])
    return alpha


def detail_effect(Lab, alpha, kind=DETAIL_KIND, radii=DETAIL_RADII):
    """fit_tone_ops2.apply_detail."""
    F = detail_feats(Lab, kind, radii); L = Lab[..., 0]; E = np.zeros_like(Lab)
    for c in range(3):
        a = np.stack([np.interp(L, DETAIL_XS, alpha[c, :, k]) for k in range(len(radii))], -1); E[..., c] = (a * F[c]).sum(-1)
    return E


def fit_gb(pairs, mode='tone', per_photo=GB_PER_PHOTO):
    """fit_tone_ops3.fit_predict's training half: three regressors (dL*, da*, db*)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(0); X, Y = [], []
    for Lb, Er in pairs:
        F = gb_features(Lb, mode); sel = rng.choice(len(F), min(per_photo, len(F)), replace=False)
        X.append(F[sel]); Y.append(Er.reshape(-1, 3)[sel])
    X, Y = np.concatenate(X), np.concatenate(Y); models = []
    for c in range(3):
        m = HistGradientBoostingRegressor(**GB_PARAMS); m.fit(X, Y[:, c]); models.append(m)
    return models


def gb_effect(Lab, models, mode='tone'):
    F = gb_features(Lab, mode)
    return np.stack([m.predict(F) for m in models], 1).reshape(Lab.shape)


def level_effect(op, model, Lab):
    method = SPEC[op][0]
    if method == 'curve': return curve_effect(Lab, model)
    if method == 'gb': return gb_effect(Lab, model)
    return detail_effect(Lab, model)


# ---------------- loading saved models and interpolating between levels ----------------
class OutOfRange(ValueError):
    pass


class ToneModels:
    """Saved levels for one op; effect(Lab, v) interpolates linearly between fitted levels, 0 at v = 0."""

    def __init__(self, folder, op):
        self.op = op; self.folder = Path(folder); self.models = {}
        man = json.loads((self.folder / 'manifest.json').read_text())
        self.levels = sorted(int(v) for v in man['ops'][op]['levels'])
        for v in self.levels:
            p = self.folder / f'{op}_{v:+d}.pkl'
            if file_sha256(p) != man['ops'][op]['levels'][str(v)]['sha256']: raise ValueError(f'{p} does not match manifest.json')
            with open(p, 'rb') as fh: self.models[v] = pickle.load(fh)

    def span(self):
        return min(self.levels + [0]), max(self.levels + [0])

    def bracket(self, v, clamp=False):
        lo, hi = self.span()
        if not lo <= v <= hi:
            if not clamp: raise OutOfRange(f'{self.op}={v:g} outside fitted levels {self.levels}')
            v = float(np.clip(v, lo, hi))
        lv = sorted(set(self.levels) | {0}); i = max(j for j in range(len(lv) - 1) if lv[j] <= v) if v < lv[-1] else len(lv) - 2
        a, b = lv[i], lv[i + 1]; return v, a, b, (v - a) / (b - a)

    def effect(self, Lab, v, clamp=False):
        v, a, b, t = self.bracket(float(v), clamp)
        E = np.zeros_like(Lab)
        if a != 0 and t < 1: E = E + (1 - t) * level_effect(self.op, self.models[a], Lab)
        if b != 0 and t > 0: E = E + t * level_effect(self.op, self.models[b], Lab)
        return E


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


# ---------------- fitting on the study SSD (Lightroom Mac only) ----------------
def _prep(im, size, mode):
    """fit_tone_ops2.prep with the input already a PIL image: 'tone' = 384 px wide, 'detail' = native centre crop."""
    from PIL import Image
    from skimage.color import rgb2lab
    if im.size != size: im = im.resize(size, Image.LANCZOS)
    if mode == 'tone': im = im.resize((TONE_W, round(TONE_W * size[1] / size[0])), Image.LANCZOS)
    else:
        W, H = size; s = min(CROP, W, H); im = im.crop(((W - s) // 2, (H - s) // 2, (W - s) // 2 + s, (H - s) // 2 + s))
    return rgb2lab(np.asarray(im.convert('RGB'), np.float64) / 255)


def load_T(mode, ops):
    """T-batch pairs (colour-managed before JPEG Lab, raw-path effect) keyed (op, value); fit_tone_ops2.load_effects
    except that the before JPEG is read through xtools_data.open_rgb (Display P3 -> sRGB)."""
    from PIL import Image
    sys.path.insert(0, str(HERE.parent))
    from common import SSD, case_files
    from xtools_data import open_rgb
    T = json.loads((SSD / 'jobs' / 'T_manifest.json').read_text()); rT = json.loads((SSD / 'out' / 'T_manifest_receipts.json').read_text())
    O = json.loads((SSD / 'jobs' / 'O_manifest.json').read_text()); rO = json.loads((SSD / 'out' / 'O_manifest_receipts.json').read_text())
    noop = defaultdict(dict)
    for j in O['jobs']:
        if j['op'] == 'noop' and j['job'] in rO: noop[j['asset']][j['domain']] = rO[j['job']]['output']
    before, base, size = {}, {}, {}
    for a in T['images']:
        if 'raw' not in noop[a]: continue
        size[a] = Image.open(noop[a]['raw']).size
        before[a] = _prep(open_rgb(case_files(a)['before_jpg']), size[a], mode)
        base[a] = _prep(Image.open(noop[a]['raw']), size[a], mode)
    out = defaultdict(list)
    for j in T['jobs']:
        if j['job'] in rT and j['asset'] in before and j['op'] in ops and j['domain'] == 'raw':
            E = _prep(Image.open(rT[j['job']]['output']), size[j['asset']], mode) - base[j['asset']]
            out[(j['op'], int(j['value']))].append((before[j['asset']], E))
    return out


def load_extra(mode, ops):
    """fit_tone_ops3.load_extra: T2/T3 raw-only renders, input = Lightroom's own no-op render."""
    from PIL import Image
    sys.path.insert(0, str(HERE.parent))
    from common import SSD
    jobs, rec = [], {}
    for name in ('T2', 'T3'):
        mp, rp = SSD / 'jobs' / f'{name}_manifest.json', SSD / 'out' / f'{name}_manifest_receipts.json'
        if mp.exists() and rp.exists(): jobs += json.loads(mp.read_text())['jobs']; rec.update(json.loads(rp.read_text()))
    noop = {j['asset']: rec[j['job']]['output'] for j in jobs if j['op'] == 'noop' and j['job'] in rec}
    base = {a: _prep(Image.open(p), Image.open(p).size, mode) for a, p in noop.items()}
    out = defaultdict(list)
    for j in jobs:
        if j['op'] in ops and j['job'] in rec and j['asset'] in base:
            out[(j['op'], int(j['value']))].append((base[j['asset']], _prep(Image.open(rec[j['job']]['output']), Image.open(noop[j['asset']]).size, mode) - base[j['asset']]))
    return out


def check_feature_copies(Lab_tone, Lab_detail):
    """The copies above must equal the originals byte for byte (run where the SSD is mounted)."""
    import fit_tone_ops2, fit_tone_ops3
    assert np.array_equal(gb_features(Lab_tone, 'tone'), fit_tone_ops3.features(Lab_tone, 'tone')), 'gb_features differs from fit_tone_ops3'
    a = np.random.default_rng(0).normal(size=(3, len(DETAIL_XS), len(DETAIL_RADII)))
    assert np.allclose(detail_effect(Lab_detail, a), fit_tone_ops2.apply_detail(Lab_detail, a, DETAIL_KIND, DETAIL_RADII)), 'detail_effect differs'


def fit(out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    man = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'module_sha256': file_sha256(__file__), 'ops': {}}
    for mode in ('tone', 'detail'):
        ops = [o for o, s in SPEC.items() if s[1] == mode]
        T = load_T(mode, ops)
        extra = load_extra(mode, [o for o in ops if SPEC[o][2]]) if any(SPEC[o][2] for o in ops) else {}
        first = next(iter(T.values()))[0][0]
        if mode == 'tone': check_feature_copies(first, first)
        for (op, v), pairs in sorted(T.items()):
            method = SPEC[op][0]; allp = pairs + extra.get((op, v), [])
            t0 = time.time()
            model = fit_curve(allp) if method == 'curve' else fit_gb(allp) if method == 'gb' else fit_detail(allp)
            p = out_dir / f'{op}_{v:+d}.pkl'
            with open(p, 'wb') as fh: pickle.dump(model, fh)
            man['ops'].setdefault(op, {'method': method, 'scale': SPEC[op][1], 'levels': {}})['levels'][str(v)] = {
                'photos_T': len(pairs), 'photos_extra': len(allp) - len(pairs), 'sha256': file_sha256(p)}
            print(f'{op} {v:+d}: {method}, {len(pairs)} T + {len(allp) - len(pairs)} extra photos, {time.time() - t0:.0f}s', flush=True)
    (out_dir / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('wrote', out_dir / 'manifest.json')


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] != 'fit': sys.exit(__doc__)
    from xtools_data import ROOT
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else ROOT / 'final_tone'
    fit(out)
