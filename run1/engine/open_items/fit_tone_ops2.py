"""JPEG-path tone and detail operators, second round (leave-one-photo-out over the 8 T-batch photos).

Round one (fit_tone_ops.py) predicted only a L* change from the pixel's own L*. Two things it missed:
  - Highlights/Shadows/Whites are local-adaptive in Lightroom and move chroma as well as lightness;
  - Clarity, and Texture most of all, change colour detail (Texture: mean |dab| 0.83 vs |dL| 0.74 at
    native resolution), and Texture is partly lost when renders are downsampled.
Candidates here:
  tone  : smooth 2D tables over (pixel L*, local base L*) for dL* and for a chroma scale; base = the pixel
          (global), a Gaussian, or an edge-aware guided-filter mean, radius chosen on the training photos.
  detail: per channel (L*, a*, b*), dC = sum_k alpha_k(L*) * (C - S_k(C)) with S_k Gaussian or guided-filter
          smoothing at several radii, scored on native-resolution 1024-px centre crops.
Score = mean |E_ours - E_raw| / mean |E_raw| (Lab vector), next to Lightroom's JPEG path on the same pixels.
"""
import io, json, sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import lsqr
from skimage.color import rgb2lab
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import SSD, case_files

TONE_W, CROP = 384, 768
DETAIL_OPS = ('Clarity2012', 'Texture')
T = json.loads((SSD / 'jobs' / 'T_manifest.json').read_text()); rT = json.loads((SSD / 'out' / 'T_manifest_receipts.json').read_text())
O = json.loads((SSD / 'jobs' / 'O_manifest.json').read_text()); rO = json.loads((SSD / 'out' / 'O_manifest_receipts.json').read_text())


def rel(e, er): return float(np.linalg.norm(e - er, axis=-1).mean() / max(np.linalg.norm(er, axis=-1).mean(), 1e-6))


def to_lab(im): return rgb2lab(np.asarray(im.convert('RGB'), np.float64) / 255)


def prep(im, size, mode):
    """mode 'tone': resize to TONE_W wide; 'detail': native size then centre crop."""
    if im.size != size: im = im.resize(size, Image.LANCZOS)
    if mode == 'tone':
        w = TONE_W; return to_lab(im.resize((w, round(w * size[1] / size[0])), Image.LANCZOS))
    W, H = size; s = min(CROP, W, H)
    return to_lab(im.crop(((W - s) // 2, (H - s) // 2, (W - s) // 2 + s, (H - s) // 2 + s)))


def load_effects(mode, ops):
    noop_path = defaultdict(dict)
    for j in O['jobs']:
        if j['op'] == 'noop' and j['job'] in rO: noop_path[j['asset']][j['domain']] = rO[j['job']]['output']
    before, noop, size = {}, defaultdict(dict), {}
    for a in T['images']:
        if 'raw' not in noop_path[a]: continue
        size[a] = Image.open(noop_path[a]['raw']).size
        before[a] = prep(Image.open(io.BytesIO(case_files(a)['before_jpg'])), size[a], mode)
        for dom, p in noop_path[a].items(): noop[a][dom] = prep(Image.open(p), size[a], mode)
    eff = defaultdict(dict)
    for j in T['jobs']:
        if j['job'] not in rT or j['asset'] not in before or j['op'] not in ops: continue
        eff[(j['op'], j['value'])].setdefault(j['asset'], {})[j['domain']] = prep(Image.open(rT[j['job']]['output']), size[j['asset']], mode) - noop[j['asset']][j['domain']]
    return before, eff


def guided(I, p, r, eps):
    """He et al. guided filter with box means (O(1) per pixel); I is the guide, p the input."""
    k = (2 * r + 1, 2 * r + 1); m = lambda x: cv2.boxFilter(x, cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = m(I), m(p); a = (m(I * p) - mI * mp) / (m(I * I) - mI * mI + eps); b = mp - a * mI
    return m(a) * I + m(b)


def smooth(x, guide, kind, r):
    if kind == 'none' or r == 0: return x
    if kind == 'gauss': return gaussian_filter(x, r)
    return guided(guide, x, int(r), 40.0)       # eps in L*^2 units: edges above ~6 L* are kept


# ---------- tone: smooth 2D tables over (L*, base L*) ----------
G = 17
def bilin(u, v):
    """Sparse bilinear weights of points (u, v) in [0, 1]^2 on a G x G grid."""
    gu, gv = np.clip(u, 0, 1) * (G - 1), np.clip(v, 0, 1) * (G - 1)
    iu, iv = np.minimum(gu.astype(int), G - 2), np.minimum(gv.astype(int), G - 2); fu, fv = gu - iu, gv - iv
    rows, cols, vals = [], [], []; n = len(u)
    for du in (0, 1):
        for dv in (0, 1):
            rows.append(np.arange(n)); cols.append((iu + du) * G + iv + dv)
            vals.append((fu if du else 1 - fu) * (fv if dv else 1 - fv))
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, G * G))

_idx = np.arange(G * G).reshape(G, G)
LAP2 = sparse.vstack([sparse.csr_matrix((np.concatenate([np.ones(len(m)), -2 * np.ones(len(m)), np.ones(len(m))]),
                                         (np.tile(np.arange(len(m)), 3), np.concatenate([l, m, r]))), shape=(len(m), G * G))
                      for a in (_idx, _idx.T) for l, m, r in [(a[:-2].ravel(), a[1:-1].ravel(), a[2:].ravel())]])

def fit_table(u, v, y, lam=0.3, n=60000):
    sel = np.random.default_rng(0).choice(len(u), min(len(u), n), replace=False)
    W = bilin(u[sel], v[sel]); A = sparse.vstack([W, lam * np.sqrt(len(sel) / G ** 2) * LAP2]).tocsr()
    return lsqr(A, np.concatenate([y[sel], np.zeros(LAP2.shape[0])]), atol=1e-8, btol=1e-8, iter_lim=300)[0]

def tone_features(Lab, kind, r):
    """kind 'p...': L* rescaled so the photo's 99th percentile sits at 80 (image-adaptive white point)."""
    L = Lab[..., 0]
    if kind.startswith('p'):
        L = np.clip(L * 80.0 / max(np.percentile(L, 99), 1.0), 0, 100); kind = kind[1:] or 'none'
    base = smooth(L, L, kind, r)
    return (L / 100).ravel(), (base / 100).ravel()

def fit_tone(train, kind, r):
    U, V, dL, ds = [], [], [], []
    for Lb, Er in train:
        u, v = tone_features(Lb, kind, r); C0 = np.hypot(Lb[..., 1], Lb[..., 2]).ravel()
        C1 = np.hypot(Lb[..., 1] + Er[..., 1], Lb[..., 2] + Er[..., 2]).ravel(); ok = C0 > 3
        U.append(u); V.append(v); dL.append(Er[..., 0].ravel()); ds.append(np.where(ok, C1 / np.maximum(C0, 1) - 1, np.nan))
    U, V, dL, ds = map(np.concatenate, (U, V, dL, ds)); ok = ~np.isnan(ds)
    return fit_table(U, V, dL), fit_table(U[ok], V[ok], ds[ok])

def apply_tone(Lab, model, kind, r):
    tL, ts = model; u, v = tone_features(Lab, kind, r); W = bilin(u, v)
    E = np.zeros_like(Lab); E[..., 0] = (W @ tL).reshape(Lab.shape[:2]); s = (W @ ts).reshape(Lab.shape[:2])
    E[..., 1] = s * Lab[..., 1]; E[..., 2] = s * Lab[..., 2]; return E


# ---------- detail: per-channel multi-scale, alpha per L* bin ----------
BINS = np.linspace(0, 100, 21); XS = (BINS[:-1] + BINS[1:]) / 2
def detail_feats(Lab, kind, radii):
    L = Lab[..., 0]
    return [np.stack([Lab[..., c] - smooth(Lab[..., c], L, kind, r) for r in radii], -1) for c in range(3)]

def fit_detail(train, kind, radii):
    K = len(radii); nb = len(XS); AtA = np.zeros((3, nb, K, K)); Atb = np.zeros((3, nb, K))
    for Lb, Er in train:
        F = detail_feats(Lb, kind, radii); idx = np.clip(np.digitize(Lb[..., 0], BINS) - 1, 0, nb - 1).ravel()
        for c in range(3):
            D = F[c].reshape(-1, K); y = Er[..., c].ravel()
            for b in np.unique(idx):
                s = idx == b; AtA[c, b] += D[s].T @ D[s]; Atb[c, b] += D[s].T @ y[s]
    alpha = np.zeros((3, nb, K))
    for c in range(3):
        reg = 1e-3 * np.eye(K) * max(np.trace(AtA[c].sum(0)) / (K * nb), 1e-6)
        for b in range(nb): alpha[c, b] = np.linalg.solve(AtA[c, b] + reg, Atb[c, b])
    return alpha

def apply_detail(Lab, alpha, kind, radii):
    F = detail_feats(Lab, kind, radii); L = Lab[..., 0]; E = np.zeros_like(Lab)
    for c in range(3):
        a = np.stack([np.interp(L, XS, alpha[c, :, k]) for k in range(len(radii))], -1); E[..., c] = (a * F[c]).sum(-1)
    return E


def detail_stats(Lb, Er, kind, radii, step=3):
    """Per-photo normal equations (per channel, per L* bin) for the multi-scale detail model, on every step-th pixel."""
    K = len(radii); nb = len(XS); AtA = np.zeros((3, nb, K, K)); Atb = np.zeros((3, nb, K))
    F = detail_feats(Lb, kind, radii); idx = np.clip(np.digitize(Lb[..., 0], BINS) - 1, 0, nb - 1)[::step, ::step].ravel()
    for c in range(3):
        D = F[c][::step, ::step].reshape(-1, K); y = Er[..., c][::step, ::step].ravel()
        for b in np.unique(idx):
            m = idx == b; AtA[c, b] += D[m].T @ D[m]; Atb[c, b] += D[m].T @ y[m]
    return AtA, Atb, F


def solve_detail(AtA, Atb):
    K = AtA.shape[-1]; nb = AtA.shape[1]; alpha = np.zeros((3, nb, K))
    for c in range(3):
        reg = 1e-3 * np.eye(K) * max(np.trace(AtA[c].sum(0)) / (K * nb), 1e-6)
        for b in range(nb): alpha[c, b] = np.linalg.solve(AtA[c, b] + reg, Atb[c, b])
    return alpha


def apply_detail_feats(Lab, F, alpha):
    L = Lab[..., 0]; E = np.zeros_like(Lab)
    for c in range(3):
        a = np.stack([np.interp(L, XS, alpha[c, :, k]) for k in range(alpha.shape[2])], -1); E[..., c] = (a * F[c]).sum(-1)
    return E


def detail_loo(before, d, assets):
    """Nested leave-one-photo-out: the candidate for each test photo is chosen by LOO error on the other photos."""
    stats = {c: {a: detail_stats(before[a], d[a]['raw'], *c) for a in assets} for c in DETAIL_CANDS}
    def err(c, test, train):
        A = sum(stats[c][a][0] for a in train); b = sum(stats[c][a][1] for a in train)
        return rel(apply_detail_feats(before[test], stats[c][test][2], solve_detail(A, b)), d[test]['raw'])
    ours, picks = [], []
    for test in assets:
        train = [a for a in assets if a != test]
        best = min(DETAIL_CANDS, key=lambda c: np.mean([err(c, v, [a for a in train if a != v]) for v in train]))
        ours.append(err(best, test, train)); picks.append(f'{best[0]}:{best[1]}')
    return ours, picks


TONE_CANDS = [('none', 0)] + [(k, r) for k in ('gauss', 'guided') for r in (8, 20, 40, 80)]   # px at 384 wide
if 'adaptive' in sys.argv: TONE_CANDS = [('none', 0), ('gauss', 80), ('pnone', 0), ('pgauss', 40), ('pgauss', 80)]
DETAIL_CANDS = [(k, radii) for k in ('gauss', 'guided') for radii in ((1, 2, 4), (2, 6, 16), (1, 3, 8, 24))]

ONLY = set(sys.argv[1].split(',')) if len(sys.argv) > 1 else set()   # optional operator subset ('adaptive' as argv[2]: image-normalised candidates)
OUT_NAME = 'tone_ops_fit2_adaptive.json' if 'adaptive' in sys.argv else 'tone_ops_fit2.json'

def main():
    summary = {}
    for mode, ops in (('tone', sorted({j['op'] for j in T['jobs']} - set(DETAIL_OPS))), ('detail', list(DETAIL_OPS))):
        ops = [o for o in ops if not ONLY or o in ONLY]
        if not ops: continue
        before, eff = load_effects(mode, ops)
        for (op, v), d in sorted(eff.items()):
            assets = [a for a in d if 'raw' in d[a] and 'jpg' in d[a]]
            if len(assets) < 4: continue
            ours, lrj, picks = [], [], []
            for test in assets:
                train = [(before[a], d[a]['raw']) for a in assets if a != test]
                if mode == 'tone':
                    best = min(TONE_CANDS, key=lambda c: np.mean([rel(apply_tone(Lb, fit_tone(train, *c), *c), Er) for Lb, Er in train[:4]]))
                    E = apply_tone(before[test], fit_tone(train, *best), *best)
                else:
                    break                                     # detail ops: nested LOO below, all folds at once
                ours.append(rel(E, d[test]['raw'])); lrj.append(rel(d[test]['jpg'], d[test]['raw'])); picks.append(f'{best[0]}:{best[1]}')
            if mode == 'detail':
                ours, picks = detail_loo(before, d, assets); lrj = [rel(d[a]['jpg'], d[a]['raw']) for a in assets]
            row = {'n': len(assets), 'mode': mode, 'effect_dE': round(float(np.median([np.linalg.norm(d[a]['raw'], axis=-1).mean() for a in assets])), 2),
                   'ours_rel_err': round(float(np.median(ours)), 3), 'lightroom_jpeg_path_rel_err': round(float(np.median(lrj)), 3),
                   'picked': max(set(picks), key=picks.count)}
            summary[f'{op} {v:+d}'] = row; print(f'{op} {v:+d}', row, flush=True)
    out = Path(__file__).with_name(OUT_NAME)
    if ONLY and out.exists(): summary = {**json.loads(out.read_text()), **summary}
    out.write_text(json.dumps(summary, indent=1))
    for k, s in summary.items():
        flag = 'better' if s['ours_rel_err'] < s['lightroom_jpeg_path_rel_err'] - 0.02 else ('same' if abs(s['ours_rel_err'] - s['lightroom_jpeg_path_rel_err']) <= 0.02 else 'worse')
        print(f"{k:22s} effect {s['effect_dE']:5.2f}  ours {s['ours_rel_err']:.2f}  Lightroom JPEG path {s['lightroom_jpeg_path_rel_err']:.2f}  [{s['picked']}] -> {flag}")


if __name__ == '__main__':
    main()
