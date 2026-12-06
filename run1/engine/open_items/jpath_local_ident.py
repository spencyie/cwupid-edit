"""System identification of Lightroom's JPEG-path local tone tools on real photos (exploratory, 20 Oct 2026;
JPATH_PROBE_FINDINGS_20261019.md, "Local tone operator" sections). Runs on the burner, where the batch chunks live.

Per render (photo no-op N, Lightroom render R at FIT_W), each candidate structure gets its few free constants fitted
to that one render (an oracle: the best the structure can do on the photo). A structure whose oracle reaches the
low-pass floor explains the tool; the constants it needs per photo are then the "amount law" to predict from image
statistics. References per render: doing nothing, an oracle global per-channel curve, and the low-pass oracle
(N + 2%-of-width blur of R - N), the floor named in the brief.

Usage (burner, open_items/):
  jpath_local_ident.py dehaze [--chunks P0,..] [--n 60] [--out F.jsonl]
"""
import json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import jpath_fit as jf
import recipe_renderer as rr

YW = np.array([0.2126, 0.7152, 0.0722], np.float32)


def load(path, w=jf.FIT_W):
    from xtools_data import open_rgb
    return np.asarray(jf.at_width(open_rgb(str(path)), w), np.float32) / 255


def de00(a_rgb, b_rgb):
    from skimage.color import deltaE_ciede2000
    return float(deltaE_ciede2000(rr.rgb_to_lab(np.clip(a_rgb, 0, 1)), rr.rgb_to_lab(np.clip(b_rgb, 0, 1))).mean())


def lowpass_oracle(M, R, frac=0.02):
    """M plus the 2%-of-width Gaussian blur of (R - M) in Lab: what a perfect low-frequency correction would leave."""
    import cv2
    Lm, Lr = rr.rgb_to_lab(np.clip(M, 0, 1)), rr.rgb_to_lab(np.clip(R, 0, 1)); s = frac * M.shape[1]
    D = np.stack([cv2.GaussianBlur(np.ascontiguousarray((Lr - Lm)[..., c], np.float32), (0, 0), s) for c in range(3)], -1)
    return np.clip(rr.lab_to_rgb(Lm + D), 0, 1)


def global_curve_oracle(M, R, bins=32):
    """M through the best per-channel global curve (binned mean of R per M code, interpolated), sRGB channels."""
    out = np.empty_like(M)
    for c in range(3):
        x, y = M[..., c].ravel(), R[..., c].ravel(); e = np.linspace(0, 1, bins + 1); k = np.clip(np.digitize(x, e) - 1, 0, bins - 1)
        cnt = np.bincount(k, minlength=bins); mx = np.bincount(k, x, bins) / np.maximum(cnt, 1); my = np.bincount(k, y, bins) / np.maximum(cnt, 1)
        ok = cnt > 20; out[..., c] = np.interp(M[..., c], mx[ok], my[ok]) if ok.sum() > 1 else M[..., c]
    return out


# ---------------------------------------------------------------- dehaze candidates (linear sRGB)
def guided(I, p, r, eps):
    import cv2
    m = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1)); mI, mp = m(I), m(p)
    a = (m(I * p) - mI * mp) / (m(I * I) - mI * mI + eps); b = mp - a * mI; return m(a) * I + m(b)


def dark_channel(lin, frac, A, refine='guided', base='min'):
    """Dark channel of lin / A: min over channels (or luminance), eroded over a square window of 2*frac*width + 1,
    then refined (guided by luminance, radius = the window radius; or a box/Gaussian blur; or not at all). frac 0: no
    erosion. frac 'global': the image's 5th percentile everywhere."""
    import cv2
    W = lin.shape[1]; mn = (lin / A).min(-1) if base == 'min' else (lin @ YW) / float(np.mean(A))
    mn = np.ascontiguousarray(mn, np.float32)
    if frac == 'global': return np.full_like(mn, np.percentile(mn, 5))
    r = max(1, int(round(frac * W))); dk = cv2.erode(mn, np.ones((2 * r + 1,) * 2, np.uint8)) if frac > 0 else mn
    if refine == 'guided': dk = guided(np.ascontiguousarray(lin @ YW, np.float32), dk, r, 1e-3)
    elif refine == 'gauss': dk = cv2.GaussianBlur(dk, (0, 0), r)
    return dk


def airlight(lin, dk):
    n = max(1, dk.size // 1000); i = np.argsort(dk.ravel())[-n:]; return lin.reshape(-1, 3)[i].mean(0)


def dehaze_apply(lin, dk, A, w, s=1.0, t0=0.05):
    """Positive: J = (I - A) / t + A, t = 1 - w * dark. Negative w: haze added, I' = I * t + A * (1 - t), t = 1 - |w| * dark."""
    t = np.clip(1 - abs(w) * dk, t0, 1)[..., None]
    J = (lin - A) / t + A if w >= 0 else lin * t + A * (1 - t)
    if s != 1.0:
        Y = (J @ YW)[..., None]; J = Y + s * (J - Y)
    return J


def fit_scalar(f, lo, hi, n=24):
    """Coarse grid then golden refinement of a 1-D loss."""
    from scipy.optimize import minimize_scalar
    g = np.linspace(lo, hi, n); v = [f(x) for x in g]; k = int(np.argmin(v))
    a, b = g[max(0, k - 1)], g[min(n - 1, k + 1)]
    r = minimize_scalar(f, bounds=(a, b), method='bounded', options={'xatol': 1e-3}); return (r.x, r.fun) if r.fun < v[k] else (g[k], v[k])


def dehaze_oracles(N, R, v, fracs=(0, 0.01, 0.03, 0.06, 0.12, 0.25, 'global')):
    """Per-render oracle fits of the dark-channel family at several window sizes: free strength w (and a chroma gain s
    for the best window). Proxy loss: mean |error| in linear light on a 1/2-size copy; reported dE00 at FIT_W."""
    import cv2
    lin, Rl = rr.srgb_dec(N).astype(np.float32), rr.srgb_dec(R).astype(np.float32)
    h = lambda x: cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)
    sign = 1 if v > 0 else -1; out = {}
    for fr in fracs:
        for refine in (('guided', 'none') if fr not in (0, 'global') else ('none',)):
            dk0 = dark_channel(lin, fr, 1.0, refine); A = airlight(lin, dk0) if sign > 0 else np.ones(3, np.float32) * float(np.percentile(lin.max(-1), 99.5))
            dk = dark_channel(lin, fr, A, refine); lh, Rh, dh = h(lin), h(Rl), h(dk)
            loss = lambda w: float(np.abs(dehaze_apply(lh, dh, A, sign * w) - Rh).mean())
            w, _ = fit_scalar(loss, 0, 1.2 if sign > 0 else 1.0)
            out[f'{fr}/{refine}'] = {'w': round(float(w), 3), 'dE': round(de00(rr.srgb_enc(np.clip(dehaze_apply(lin, dk, A, sign * w), 0, 1)), R), 3)}
    best = min(out, key=lambda k: out[k]['dE']); fr, refine = best.split('/'); fr = fr if fr == 'global' else float(fr)
    dk0 = dark_channel(lin, fr, 1.0, refine); A = airlight(lin, dk0) if sign > 0 else np.ones(3, np.float32) * float(np.percentile(lin.max(-1), 99.5))
    dk = dark_channel(lin, fr, A, refine); lh, Rh, dh = h(lin), h(Rl), h(dk)
    from scipy.optimize import minimize
    f = lambda q: float(np.abs(dehaze_apply(lh, dh, A, sign * q[0], q[1]) - Rh).mean())
    q = minimize(f, [out[best]['w'], 1.0], method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 1e-6, 'maxiter': 80}).x
    out['best+chroma'] = {'which': best, 'w': round(float(q[0]), 3), 's': round(float(q[1]), 3),
                          'dE': round(de00(rr.srgb_enc(np.clip(dehaze_apply(lin, dk, A, sign * q[0], q[1]), 0, 1)), R), 3)}
    return out


def lut3d_fit(X, Y, n=13, lam=1e-3):
    """Least-squares trilinear n^3 colour LUT mapping X (P, 3) in [0, 1] to Y (P, 3), with a small grid-Laplacian
    penalty so empty nodes follow their neighbours. Returns the (n, n, n, 3) LUT."""
    import scipy.sparse as sp
    X = np.clip(X, 0, 1) * (n - 1); i0 = np.minimum(np.floor(X).astype(int), n - 2); f = X - i0; P = len(X)
    rows, cols, vals = [], [], []
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (f[:, 0] if dr else 1 - f[:, 0]) * (f[:, 1] if dg else 1 - f[:, 1]) * (f[:, 2] if db else 1 - f[:, 2])
                rows.append(np.arange(P)); cols.append(((i0[:, 0] + dr) * n + i0[:, 1] + dg) * n + i0[:, 2] + db); vals.append(w)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(P, n ** 3))
    idx = np.arange(n ** 3).reshape(n, n, n); Lr, Lc, Lv = [], [], []; k = 0
    for ax in range(3):
        a = np.moveaxis(idx, ax, 0); lo, hi = a[:-1].ravel(), a[1:].ravel(); m = len(lo)
        Lr += [np.arange(k, k + m)] * 2; Lc += [lo, hi]; Lv += [np.ones(m), -np.ones(m)]; k += m
    L = sp.csr_matrix((np.concatenate(Lv), (np.concatenate(Lr), np.concatenate(Lc))), shape=(k, n ** 3))
    M = (A.T @ A + lam * P / n ** 3 * (L.T @ L)).toarray(); B = A.T @ Y
    return np.linalg.solve(M, B).reshape(n, n, n, 3)


def lut3d_apply(X, lut):
    n = lut.shape[0]; X = np.clip(X, 0, 1) * (n - 1); i0 = np.minimum(np.floor(X).astype(int), n - 2); f = X - i0; out = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (f[..., 0] if dr else 1 - f[..., 0]) * (f[..., 1] if dg else 1 - f[..., 1]) * (f[..., 2] if db else 1 - f[..., 2])
                out = out + w[..., None] * lut[i0[..., 0] + dr, i0[..., 1] + dg, i0[..., 2] + db]
    return out


def lut3d_oracle(M, R, n=13):
    lut = lut3d_fit(M.reshape(-1, 3).astype(np.float64), R.reshape(-1, 3).astype(np.float64), n); return np.clip(lut3d_apply(M, lut), 0, 1)


def oracles(N, R):
    """Reference oracles for one render: global per-channel curves, a per-image 3D colour LUT (any pixelwise colour
    map), the low-pass fix, and LUT then low-pass (pixelwise plus low-frequency local)."""
    lut = lut3d_oracle(N, R)
    return {'nothing': round(de00(N, R), 3), 'global_curve': round(de00(global_curve_oracle(N, R), R), 3), 'lut3d': round(de00(lut, R), 3),
            'lowpass': round(de00(lowpass_oracle(N, R), R), 3), 'lut3d_lowpass': round(de00(lowpass_oracle(lut, R), R), 3)}


def survey(chunks, tools, n, out):
    """Oracle references per render for each tool (training renders, a fixed random sample)."""
    fh = open(out, 'a') if out else None
    for tool in tools:
        P = [p for p in jf.pairs(chunks, tool) if p[2][0] != 0]; rng = np.random.default_rng(0)
        for i in rng.permutation(len(P))[:n]:
            fam, split, v, nn, rp = P[i]; N, R = load(nn), load(rp)
            if N.shape != R.shape: continue
            row = {'tool': tool, 'family': fam[:8], 'split': split, 'v': v[0], **oracles(N, R)}
            print(json.dumps(row), flush=True)
            if fh: fh.write(json.dumps(row) + '\n'); fh.flush()


def dehaze(chunks, n, out):
    P = jf.pairs(chunks, 'Dehaze'); P = [p for p in P if p[2][0] != 0]
    rng = np.random.default_rng(0); idx = rng.permutation(len(P))[:n]; fh = open(out, 'a') if out else None
    for i in idx:
        fam, split, v, nn, rp = P[i]; t0 = time.time()
        N, R = load(nn), load(rp)
        if N.shape != R.shape: continue
        row = {'family': fam[:8], 'split': split, 'v': v[0], 'nothing': round(de00(N, R), 3), 'lowpass': round(de00(lowpass_oracle(N, R), R), 3),
               'global_curve': round(de00(global_curve_oracle(N, R), R), 3), 'cands': dehaze_oracles(N, R, v[0]), 's': round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        if fh: fh.write(json.dumps(row) + '\n'); fh.flush()


def main(argv):
    cmd, args = argv[1], argv[2:]
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    chunks = opt('--chunks', ','.join(f'P{i}' for i in range(15))).split(',')
    if cmd == 'dehaze': dehaze(chunks, int(opt('--n', 60)), opt('--out'))
    elif cmd == 'survey': survey(chunks, opt('--tools', 'Dehaze,Clarity2012,Highlights2012,Shadows2012').split(','), int(opt('--n', 40)), opt('--out'))
    else: sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv)
