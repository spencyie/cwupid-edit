"""Fits for the fast JPEG-path renderer (jpath_fast.py; exploratory, WR4 candidate, 20 Oct 2026).

Data: the batch's single-tool renders (jpath_batch.py), fetched from R2 by jpath_fast_data.py, read at the 512-px
scoring scale (jpath_fit.at_width) and cached as 8-bit arrays. Each tool is fitted as the change from the photo's own
Lightroom no-op render, as jpath_fit does. Model selection uses every fifth training photo (jpath_fit.held_out); the
batch's test photos (P0's test photo, T1-T3) are scored only for the report.

Per-image pixelwise models (Highlights, Shadows, Dehaze; JPATH_PROBE_FINDINGS_20261019.md, "Local tone operator,
session 1": a per-image 3D LUT oracle leaves 0.58-0.83 for these tools). The change of a pixel is linear in the weights:
  dLab_c(pixel) = sum_{k,j} W_c[k, j] * Phi_c,k(pixel Lab) * psi_j(image statistics z, slider v)
Phi: tent functions of L* (K knots) times (1, C*) for L*, times (a*, 1) for a*, (b*, 1) for b*. psi: slider terms
(v+, v-, v+^2, v-^2) and their products with the standardised statistics. Fitted by ridge least squares on sampled
pixels of the training renders. At render time W @ psi(z, v) gives the photo's coefficients once, and the map is
evaluated on the LUT's grid points only.

Usage (Mac, open_items/):
  jpath_fast_fit.py pix TOOL [--K 12] [--stats v1] [--out DIR]     fit + held-out photos + test ladders
"""
import json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import jpath_fit as jf
import jpath_fast_data as fd
import recipe_renderer as rr

jf.CHUNKS = fd.ROOT
CACHE = fd.ROOT.parent / 'cache512'
OUT = fd.ROOT.parent / 'models'
TRAIN_CHUNKS = [f'P{i}' for i in range(15)]
TEST_CHUNKS = ['P0', 'T1', 'T2', 'T3']


def load(path):
    """8-bit sRGB at the scoring scale (open_rgb, then jpath_fit.at_width), cached by file name."""
    CACHE.mkdir(parents=True, exist_ok=True); p = CACHE / (Path(path).stem + '.npy')
    if p.exists(): return np.load(p)
    from xtools_data import open_rgb
    a = np.asarray(jf.at_width(open_rgb(str(path))), np.uint8); np.save(p, a); return a


def lab(u8_or_f):
    x = np.asarray(u8_or_f); return rr.rgb_to_lab(x / 255.0 if x.dtype == np.uint8 else x)


def de00(a_lab, b_lab):
    from skimage.color import deltaE_ciede2000
    return float(deltaE_ciede2000(a_lab, b_lab).mean())


# ---------------------------------------------------------------- image statistics
STATS = ('Lp1', 'Lp5', 'Lp10', 'Lp25', 'Lp50', 'Lp75', 'Lp90', 'Lp95', 'Lp99', 'Lmean', 'Lstd', 'f80', 'f90', 'f15',
         'Cmean', 'Cp95', 'mn_p1', 'mn_p5', 'mn_p50', 'mx_p98', 'logY')


def stats(rgb01, L=None, C=None):
    """Image statistics of a float sRGB sample (any shape, last axis RGB): L* percentiles, mean and spread, bright and
    dark fractions, chroma, min-channel floor (Dehaze's veil), max-channel p98 (Whites), log-average luminance."""
    x = np.clip(np.asarray(rgb01, np.float64).reshape(-1, 3), 0, 1)
    if L is None:
        lb = rr.rgb_to_lab(x); L, C = lb[:, 0], np.hypot(lb[:, 1], lb[:, 2])
    mn, mx = x.min(1), x.max(1); Y = rr.srgb_dec(x) @ np.array([0.2126, 0.7152, 0.0722])
    p = np.percentile(L, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    return np.array([*p, L.mean(), L.std(), (L > 80).mean(), (L > 90).mean(), (L < 15).mean(), C.mean(), np.percentile(C, 95),
                     *np.percentile(mn, [1, 5, 50]), np.percentile(mx, 98), np.log(Y + 1e-3).mean()], np.float64)


PROBE_STEP = 4             # the descriptor's sample of the 512-px stage input (jpath_fast.PROBE_STEP: the same at render time)


def probe_of(img):
    return np.ascontiguousarray(np.asarray(img)[::PROBE_STEP, ::PROBE_STEP])


def descriptor(probe01, lab=None, keys=None):
    """{name: value} image statistics of the probe (float sRGB, 2-D): stats() plus the image key used by the
    key-relative bases (mean L*, median L*). lab: the probe's Lab when the caller has it (the fast passes: cv2's,
    within ~0.1 L* of rgb_to_lab); keys: only these statistics (same formulas as stats(); the passes' lazy subset)."""
    x = np.clip(np.asarray(probe01, np.float64), 0, 1); lb = rr.rgb_to_lab(x.reshape(-1, 3)) if lab is None else np.asarray(lab, np.float64).reshape(-1, 3)
    if keys is None:
        z = stats(x, lb[:, 0], np.hypot(lb[:, 1], lb[:, 2]))
        return {**dict(zip(STATS, z.tolist())), **dict(zip(HIST_KEYS, (np.histogram(lb[:, 0], bins=16, range=(0, 100))[0] / len(lb)).tolist()))}
    return stats_subset(x.reshape(-1, 3), lb, keys)


LP = {'Lp1': 1, 'Lp5': 5, 'Lp10': 10, 'Lp25': 25, 'Lp50': 50, 'Lp75': 75, 'Lp90': 90, 'Lp95': 95, 'Lp99': 99}


def stats_subset(x, lb, keys):
    """stats() restricted to the named statistics (identical values; each group computed only when asked for)."""
    ks = set(keys); L = lb[:, 0]; out = {}
    lp = [k for k in LP if k in ks]
    if lp: out.update(zip(lp, np.percentile(L, [LP[k] for k in lp]).tolist()))
    one = {'Lmean': lambda: L.mean(), 'Lstd': lambda: L.std(), 'f80': lambda: (L > 80).mean(), 'f90': lambda: (L > 90).mean(), 'f15': lambda: (L < 15).mean()}
    for k in ks & set(one): out[k] = float(one[k]())
    if ks & {'Cmean', 'Cp95'}:
        C = np.hypot(lb[:, 1], lb[:, 2]); out.update({'Cmean': float(C.mean()), 'Cp95': float(np.percentile(C, 95))})
    mk = [k for k in ('mn_p1', 'mn_p5', 'mn_p50') if k in ks]
    if mk: out.update(zip(mk, np.percentile(x.min(1), [int(k[4:]) for k in mk]).tolist()))
    if 'mx_p98' in ks: out['mx_p98'] = float(np.percentile(x.max(1), 98))
    if 'logY' in ks:                                # stats()'s formula; in-range input, so the sign/abs of rr.srgb_dec is not needed
        xf = x.astype(np.float32); lin = np.where(xf > 0.04045, ((xf + 0.055) / 1.055) ** 2.4, xf / 12.92)
        out['logY'] = float(np.log(lin @ np.float32([0.2126, 0.7152, 0.0722]) + 1e-3).astype(np.float64).mean())
    if ks & set(HIST_KEYS): out.update(zip(HIST_KEYS, (np.histogram(L, bins=16, range=(0, 100))[0] / len(L)).tolist()))
    return out


# ---------------------------------------------------------------- pixelwise model
def tents(L, K, lo=0.0, hi=100.0):
    """(P, K) piecewise-linear tent functions of L on K knots over lo..hi (clamped)."""
    t = (np.clip(np.asarray(L, np.float64), lo, hi) - lo) / (hi - lo) * (K - 1); i = np.minimum(t.astype(int), K - 2); f = t - i
    H = np.zeros((len(t), K)); r = np.arange(len(t)); H[r, i] = 1 - f; H[r, i + 1] = f; return H


def guided(I, p, r, eps):
    import cv2
    m = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1)); mI, mp = m(I), m(p)
    a = (m(I * p) - mI * mp) / (m(I * I) - mI * mI + eps); b = mp - a * mI; return m(a) * I + m(b)


def guided_coarse(I, r, eps, s=4):
    """Fast guided filter (He & Sun 2015) with the guide as its own input: the box statistics and the linear
    coefficients at 1/s size (two cv2.pyrDown for s = 4), the coefficients upsampled bilinearly, applied to I at full
    size. Edge-aware like guided(I, I, r, eps), at a fraction of the cost."""
    import cv2
    x = I
    for _ in range(int(round(np.log2(s)))): x = cv2.pyrDown(x)
    rs = max(1, int(round(r / s))); m = lambda u: cv2.boxFilter(u, -1, (2 * rs + 1, 2 * rs + 1)); mI = m(x)
    a = (m(x * x) - mI * mI) / (m(x * x) - mI * mI + eps); b = mI - a * mI; H, W = I.shape
    up = lambda u: cv2.resize(m(u), (W, H), interpolation=cv2.INTER_LINEAR); return up(a) * I + up(b)


def blur_coarse(I, sigma, s=4):
    """Gaussian blur of a smooth-scale input computed at 1/s size and upsampled (sigma >= ~2 s)."""
    import cv2
    x = I
    for _ in range(int(round(np.log2(s)))): x = cv2.pyrDown(x)
    H, W = I.shape; return cv2.resize(cv2.GaussianBlur(x, (0, 0), sigma / s), (W, H), interpolation=cv2.INTER_LINEAR)


def local_maps(rgb01, lab_img, names, fast=False):
    """(H, W, k) local inputs of the per-image models at the working size (jpath_fit features_v2/v3 in cheap form):
    g5 / g20: edge-aware base (guided filter, radius 5% / 20% of the width, eps 10^2 L*^2) minus the pixel's L*, /20;
    mn: the pixel's min channel (0..1); dk1: min channel eroded over 1% of the width, guided by luminance.
    fast=True (spec 'maps': 'fast', session 3): g5/g20 by guided_coarse, m8/m32 by blur_coarse, dk1 at half size;
    a model is fitted and rendered with the same definition."""
    import cv2
    L = np.ascontiguousarray(lab_img[..., 0], np.float32); W = L.shape[1]; out = []
    if fast: return np.stack([fast_map(n, rgb01, L, lab_img) for n in names], -1) if names else np.zeros(L.shape + (0,), np.float32)
    for n in names:
        if n in ('g5', 'g20'):
            r = max(1, int(round((0.05 if n == 'g5' else 0.20) * W))); out.append((guided(L, L, r, 100.0) - L) / 20)
        elif n == 'mn': out.append(np.asarray(rgb01, np.float32).min(-1))
        elif n in ('m8', 'm32'): out.append((cv2.GaussianBlur(L, (0, 0), 8 if n == 'm8' else 32) - L) / 20)      # jpath_fit features(): local means at 8 / 32 px
        elif n == 'd3': out.append((L - cv2.GaussianBlur(L, (0, 0), 3)) / 10)                                        # fine detail (L - g(L, 3))
        elif n == 'dk1':
            x = np.asarray(rgb01, np.float32); r = max(1, int(round(0.01 * W))); mn = np.ascontiguousarray(x.min(-1))
            Y = np.ascontiguousarray(x @ np.float32([0.2126, 0.7152, 0.0722])); out.append(guided(Y, cv2.erode(mn, np.ones((2 * r + 1,) * 2, np.uint8)), r, 1e-3))
        else: raise KeyError(n)
    return np.stack(out, -1) if out else np.zeros(L.shape + (0,), np.float32)


def vtents(v, knots):
    """Tents of the slider over the given knots (which include 0), without the tent at 0: no change at the default."""
    kn = np.asarray(knots, np.float64); t = tents(np.array([v]), len(kn), kn[0], kn[-1])[0]; return np.delete(t, int(np.argmin(np.abs(kn))))


def fast_map(n, rgb01, L, lab=None):
    """One local input in its fast definition (local_maps(fast=True)); L: float32 L* plane. Besides the session-2
    inputs: d1 = (L* - g(L*, 1 px)) / 10, the finest band; pa, pb = a* / 40, b* / 40 (colour multipliers; need lab)."""
    import cv2
    W = L.shape[1]
    if n == 'd1': return (L - cv2.GaussianBlur(L, (0, 0), 1)) / 10
    if n in ('pa', 'pb'): return np.asarray(lab[..., 1 if n == 'pa' else 2], np.float32) / 40
    if n in ('g5', 'g20'): r = max(1, int(round((0.05 if n == 'g5' else 0.20) * W))); return (guided_coarse(L, r, 100.0) - L) / 20
    if n in ('m8', 'm32'): return (blur_coarse(L, 8, 2) - L) / 20 if n == 'm8' else (blur_coarse(L, 32) - L) / 20
    if n == 'd3': return (L - cv2.GaussianBlur(L, (0, 0), 3)) / 10
    x = np.asarray(rgb01, np.float32)
    if n == 'mn': return np.minimum(np.minimum(x[..., 0], x[..., 1]), x[..., 2])
    if n == 'dk1':
        H = L.shape[0]; xs = cv2.pyrDown(np.ascontiguousarray(x)); r = max(1, int(round(0.005 * W)))
        mn = np.ascontiguousarray(xs.min(-1)); Y = np.ascontiguousarray(xs @ np.float32([0.2126, 0.7152, 0.0722]))
        g = guided(Y, cv2.erode(mn, np.ones((2 * r + 1,) * 2, np.uint8)), r, 1e-3); return cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    raise KeyError(n)


TABLE_RANGE = (-2.0, 2.0)  # local inputs of the 2-D tables are clamped to this range (g5, g20, m8, m32: +-40 L*)


class PixModel:
    """A per-image pixelwise model, linear in its weights W (one matrix per Lab channel):
         dLab_c(pixel) = Phi_c(pixel Lab, image key) . W_c . psi(image stats, v)
    spec['phi']: 'abs' = tents of L* (K); 'Lxm' = tents of L* x tents of the image key m (K x Km, a 2-D table over pixel
    L* and image key); 'rel' = tents of L* - m + 50. Each times (1, C*) for L*, (a*, 1) for a*, (b*, 1) for b*.
    spec['psi']: statistics entering linearly with the slider terms (v+, v-, v+^2, v-^2, v+^3, v-^3)."""
    def __init__(self, tool, spec, W=None, norm=None, span=None):
        self.tool, self.spec, self.W, self.norm, self.span = tool, spec, W, norm or {}, span

    def base(self, L, z):
        sp = self.spec; K = sp.get('K', 12)
        if sp['phi'] == 'abs': return tents(L, K)
        m = z[sp['m']]
        if sp['phi'] == 'rel': return tents(L - m + 50, K)
        lo, hi = self.norm['m_range']; Hm = tents(np.array([m]), sp.get('Km', 6), lo, hi)[0]
        return (tents(L, K)[:, :, None] * Hm[None, None, :]).reshape(len(L), -1)

    def phi(self, lab_px, z, loc=None):
        """loc: (P, k) local inputs (spec['local']); each adds tents(L*) x input to every channel's basis."""
        L, a, b = lab_px[:, 0], lab_px[:, 1] / 40, lab_px[:, 2] / 40; H = self.base(L, z); C = np.hypot(a, b)
        nt = len(self.spec.get('tables', [])); nl = len(self.spec.get('local', [])) - nt
        ex = [H * loc[:, j:j + 1] for j in range(nl)] if loc is not None and nl else []
        return [np.hstack([H, H * C[:, None]] + ex), np.hstack([H * a[:, None], H] + [e * a[:, None] for e in ex]), np.hstack([H * b[:, None], H] + [e * b[:, None] for e in ex])]

    def tphi(self, lab_px, loc):
        """2-D table blocks (spec['tables'] = [[input, Kf], ...], the last local inputs): tents(L*) x tents(input) for
        L*, and the same times a*, b* for the chroma channels. Their weights see the slider terms only (psi_v)."""
        sp = self.spec; tabs = sp.get('tables', [])
        if not tabs: return [np.zeros((len(lab_px), 0))] * 3
        L, a, b = lab_px[:, 0], lab_px[:, 1] / 40, lab_px[:, 2] / 40; H = tents(L, sp.get('KT', 10)); nl = len(sp['local']) - len(tabs); out = []
        for j, t in enumerate(tabs):
            Kf = t[1]; lo, hi = (t[2], t[3]) if len(t) > 3 else TABLE_RANGE
            T = tents(loc[:, nl + j], Kf, lo, hi); out.append((H[:, :, None] * T[:, None, :]).reshape(len(L), -1))
        X = np.hstack(out); return [X, X * a[:, None], X * b[:, None]]

    def psi_v(self, v):
        kn = self.spec.get('vt')
        if kn: return vtents(v, kn)
        u = v / 100; up, un = max(u, 0.0), min(u, 0.0); return np.array([up, un, up * up, un * un, up ** 3, un ** 3])

    def psi(self, z, v):
        kn = self.spec.get('vt')
        if kn:                                    # slider tents (distillation: the teacher is dense in v), each times every statistic
            b = vtents(v, kn); f = list(b)
            for k in self.spec.get('psi', []):
                q = float(np.clip((z[k] - self.norm['mu'][k]) / self.norm['sd'][k], -3, 3)); f += list(b * q)
            return np.array(f)
        u = v / 100; up, un = max(u, 0.0), min(u, 0.0); f = [up, un, up * up, un * un, up ** 3, un ** 3]
        pw = self.spec.get('psi_pow', 1)          # 3: every slider power (v+, v-, ^2, ^3) times each statistic
        for k in self.spec.get('psi', []):
            q = float(np.clip((z[k] - self.norm['mu'][k]) / self.norm['sd'][k], -3, 3)); f += [up * q, un * q]
            if pw >= 2: f += [up * up * q, un * un * q]
            if pw >= 3: f += [up ** 3 * q, un ** 3 * q]
        return np.array(f)

    def effect(self, lab_px, z, v, loc=None):
        F = self.phi(lab_px, z, loc); p = self.psi(z, v); T = self.tphi(lab_px, loc); q = self.psi_v(v); nf = [f.shape[1] for f in F]
        return np.stack([F[c] @ (self.W[c][:nf[c]] @ p) + (T[c] @ (self.W[c][nf[c]:, :len(q)] @ q) if T[c].shape[1] else 0) for c in range(3)], 1)

    def curves(self, z, v):
        """Render time: per channel, the (groups, K) curves over the tent coordinate for this photo (computed once);
        groups are the multipliers of the basis: L* (1, C*, local...), a* (a*, 1, a* x local...), b* likewise."""
        sp = self.spec; K = sp.get('K', 12); p = self.psi(z, v); out = []; n1 = self.n_phi1()
        for c in range(3):
            w = self.W[c][:n1[c], :len(p)] @ p
            if sp['phi'] == 'Lxm':
                lo, hi = self.norm['m_range']; Hm = tents(np.array([z[sp['m']]]), sp.get('Km', 6), lo, hi)[0]
                w = (w.reshape(-1, K, len(Hm)) * Hm).sum(-1)
            out.append(w.reshape(-1, K))
        return out

    def n_phi1(self):
        """Rows of W that belong to the 1-D (L* curve) blocks, per channel."""
        K = self.spec.get('K', 12) * (self.spec.get('Km', 6) if self.spec['phi'] == 'Lxm' else 1)
        nl = len(self.spec.get('local', [])) - len(self.spec.get('tables', [])); return [K * (2 + nl)] * 3

    def tables(self, v):
        """Per channel, the photo's 2-D tables (n_tables, KT, Kf) over (L*, local input); empty without tables."""
        tabs = self.spec.get('tables', [])
        if not tabs: return None
        KT = self.spec.get('KT', 10); q = self.psi_v(v); n1 = self.n_phi1(); out = []
        for c in range(3):
            w = self.W[c][n1[c]:, :len(q)] @ q; out.append([]); k = 0
            for t in tabs: Kf = t[1]; out[c].append(w[k:k + KT * Kf].reshape(KT, Kf)); k += KT * Kf
        return out

    def apply_points(self, lab_px, z, v, loc=None):
        """effect() through the photo's curves and tables (two-tap / four-tap interpolation): same values, far cheaper."""
        out = self._apply_curves(lab_px, z, v, loc); tb = self.tables(v)
        if tb is None: return out
        KT = self.spec.get('KT', 10); nl = len(self.spec['local']) - len(self.spec['tables'])
        t = np.clip(lab_px[:, 0], 0, 100) / 100 * (KT - 1); i = np.minimum(t.astype(np.int32), KT - 2); f = (t - i).astype(np.float32)
        mult = [1.0, lab_px[:, 1] / 40, lab_px[:, 2] / 40]
        for j, tab in enumerate(self.spec['tables']):
            Kf = tab[1]; lo, hi = (tab[2], tab[3]) if len(tab) > 3 else TABLE_RANGE
            u = (np.clip(loc[:, nl + j], lo, hi) - lo) / (hi - lo) * (Kf - 1); k = np.minimum(u.astype(np.int32), Kf - 2); g = (u - k).astype(np.float32)
            for c in range(3):
                T = tb[c][j]; val = (T[i, k] * (1 - f) * (1 - g) + T[i + 1, k] * f * (1 - g) + T[i, k + 1] * (1 - f) * g + T[i + 1, k + 1] * f * g)
                out[:, c] += mult[c] * val
        return out

    def _apply_curves(self, lab_px, z, v, loc=None):
        sp = self.spec; K = sp.get('K', 12); cv = self.curves(z, v)
        L = lab_px[:, 0] - (z[sp['m']] - 50 if sp['phi'] == 'rel' else 0)
        t = np.clip(L, 0, 100) / 100 * (K - 1); i = np.minimum(t.astype(np.int32), K - 2); f = (t - i).astype(np.float32)
        a, b = lab_px[:, 1] / 40, lab_px[:, 2] / 40; C = np.hypot(a, b); one = np.ones_like(a)
        nl = len(sp.get('local', [])) - len(sp.get('tables', []))
        locs = [loc[:, j] for j in range(nl)] if loc is not None and nl else []
        mult = [[one, C] + locs, [a, one] + [a * q for q in locs], [b, one] + [b * q for q in locs]]
        out = np.zeros(lab_px.shape, np.float32)
        for c in range(3):
            for g, m in enumerate(mult[c]):
                q = cv[c][g]; out[:, c] += m * (q[i] * (1 - f) + q[i + 1] * f)
        return out

    def to_json(self):
        return {'tool': self.tool, 'spec': self.spec, 'norm': self.norm, 'span': self.span, 'W': [w.tolist() for w in self.W]}

    @classmethod
    def from_json(cls, d):
        return cls(d['tool'], d['spec'], [np.array(w) for w in d['W']], d['norm'], d['span'])


FALLBACK_BLEND = 0.2      # PixK fallback: weights mix linearly from the fallback at support <= 0.8 x fallback_below to the
# kernel at >= 1.2 x (40-60 for Highlights' 50). None: the old switch at fallback_below, a jump of median 0.37 (up to 3.9)
# dE00 for a 0.01 EV Exposure step (JPATH_PROBE_FINDINGS_20261019.md, "What RL would do to the fast renderer").


class PixK(PixModel):
    """A per-image pixelwise model whose weights come from the photo, not from a linear formula in its statistics
    (session 3; s3_kernel.py). Each training photo has its own oracle weights W_i (spec with slider tents only,
    fitted on its teacher ladder and Lightroom render); a photo's weights are RBF kernel ridge over the training
    photos' standardised descriptors: W(z) = exp(-gamma |s(z) - s_i|^2) @ alpha + mean. Once per photo, a
    (n_photos x d) kernel row and one product; the map itself is PixModel's (same curves, tables, compiled pass)."""
    def __init__(self, tool, spec, keys, mu, sd, Zs, alpha, Wm, gamma, shapes, joint=None):
        super().__init__(tool, spec, None, {}, None)
        self.keys, self.mu, self.sd, self.Zs, self.alpha, self.Wm, self.gamma, self.shapes = keys, np.asarray(mu), np.asarray(sd), np.asarray(Zs), np.asarray(alpha), np.asarray(Wm), float(gamma), shapes
        self.joint = joint; self._zid = None     # joint: a PixModel in the same slider tents whose weights at z are the prior mean
        self.fallback, self.fallback_below = None, 0.0   # a PixK used instead when the photo's kernel support (sum of its kernel row) is below this

    def prepare(self, z):
        """Set W for this photo's descriptor z (dict with self.keys)."""
        zid = tuple(round(float(z[k]), 9) for k in self.keys)
        if zid == self._zid: return self
        s = np.clip((np.array(zid) - self.mu) / self.sd, -4, 4); k = np.exp(-self.gamma * ((self.Zs - s) ** 2).sum(1))
        lo, hi = (self.fallback_below, self.fallback_below) if FALLBACK_BLEND is None else (self.fallback_below * (1 - FALLBACK_BLEND), self.fallback_below * (1 + FALLBACK_BLEND))
        sup = k.sum()
        if self.fallback is not None and (sup < lo or (FALLBACK_BLEND is None and sup < self.fallback_below)):   # a photo unlike the training photos
            self.W = [w.copy() for w in self.fallback.prepare(z).W]; self._zid = zid; return self
        w = k @ self.alpha + self.Wm
        if self.joint is not None: w = w + np.concatenate([x.ravel() for x in joint_weights(self.joint, z)])
        self.W = []; i = 0
        for sh in self.shapes: n = int(np.prod(sh)); self.W.append(w[i:i + n].reshape(sh)); i += n
        if self.fallback is not None and FALLBACK_BLEND is not None and sup < hi:       # inside the band: a linear mix
            t = (sup - lo) / (hi - lo); Wf = self.fallback.prepare(z).W; self.W = [t * a + (1 - t) * b for a, b in zip(self.W, Wf)]
        self._zid = zid; return self

    def effect(self, lab_px, z, v, loc=None): return PixModel.effect(self.prepare(z), lab_px, z, v, loc)
    def apply_points(self, lab_px, z, v, loc=None): return PixModel.apply_points(self.prepare(z), lab_px, z, v, loc)
    def curves(self, z, v): return PixModel.curves(self.prepare(z), z, v)

    def to_json(self):
        return {'tool': self.tool, 'spec': self.spec, 'keys': self.keys, 'mu': self.mu.tolist(), 'sd': self.sd.tolist(), 'Zs': self.Zs.tolist(),
                'alpha': self.alpha.tolist(), 'Wm': self.Wm.tolist(), 'gamma': self.gamma, 'shapes': [list(s) for s in self.shapes],
                'joint': self.joint.to_json() if self.joint is not None else None,
                'fallback': self.fallback.to_json() if self.fallback is not None else None, 'fallback_below': self.fallback_below}

    @classmethod
    def from_json(cls, d):
        m = cls(d['tool'], d['spec'], d['keys'], d['mu'], d['sd'], d['Zs'], d['alpha'], d['Wm'], d['gamma'], [tuple(s) for s in d['shapes']],
                PixModel.from_json(d['joint']) if d.get('joint') else None)
        if d.get('fallback'): m.fallback, m.fallback_below = cls.from_json(d['fallback']), float(d['fallback_below'])
        return m


def joint_weights(J, z):
    """A joint PixModel with slider tents and statistics (psi = tents, then tents x each standardised statistic)
    reduced to one photo: per-channel weights over (basis, slider tents), PixK's layout."""
    nv = len(J.psi_v(50.0)); q = [float(np.clip((z[k] - J.norm['mu'][k]) / J.norm['sd'][k], -3, 3)) for k in J.spec.get('psi', [])]; n1 = J.n_phi1(); out = []
    for c, Wc in enumerate(J.W):
        w = np.zeros((Wc.shape[0], nv)); w[:n1[c]] = Wc[:n1[c], :nv] + sum(qk * Wc[:n1[c], nv * (k + 1):nv * (k + 2)] for k, qk in enumerate(q))
        w[n1[c]:] = Wc[n1[c]:, :nv]; out.append(w)
    return out


HIST_KEYS = tuple(f'Lh{i}' for i in range(16))      # 16-bin L* histogram of the probe (fractions), PixK descriptors


# ---------------------------------------------------------------- detail model (Clarity, Texture)
def lap_pyr(L, n):
    """Gaussian and Laplacian pyramids of a float32 image (cv2.pyrDown/pyrUp)."""
    import cv2
    G = [np.ascontiguousarray(L, np.float32)]
    for _ in range(n): G.append(cv2.pyrDown(G[-1]))
    up = lambda x, like: cv2.pyrUp(x, dstsize=(like.shape[1], like.shape[0]))
    return G, [G[l] - up(G[l + 1], G[l]) for l in range(n)], up


class DetailModel:
    """Local contrast change on L* at the 512-px scale, linear in W:
         dL = sum_l Up_l(lap_l * sum_{m,k} g_lmk * rho_m(A_l) * h_k(base_l)) + T(L)
    lap_l: Laplacian level l (n levels); A_l: local amplitude (|lap_l| blurred once at level l); rho_m: amplitude gates
    (1, exp(-A / tau)); base_l: the next coarser Gaussian level upsampled to level l (h_k: Kb tents of it); T: tents
    of the pixel's L*. Each g and T is linear in the slider terms psi(v). Chroma: a*, b* scaled by tents of L* and by
    the level sums, each times psi(v)."""
    def __init__(self, tool, spec, W=None):
        self.tool, self.spec, self.W = tool, spec, W

    def psi(self, v):
        u = v / 100; up, un = max(u, 0.0), min(u, 0.0); return np.array([up, un, up * up, un * un, up ** 3, un ** 3])

    def level_terms(self, L):
        """[(level, list of level-size maps lap * rho * h)] and the up operator."""
        import cv2
        sp = self.spec; n = sp.get('levels', 6); G, Lp, up = lap_pyr(L, n); taus = sp.get('taus', [3.0, 10.0]); Kb = sp.get('Kb', 3); out = []
        for l in range(n):
            A = cv2.pyrUp(cv2.pyrDown(np.abs(Lp[l])), dstsize=(Lp[l].shape[1], Lp[l].shape[0]))
            gates = [np.ones_like(A)] + [np.exp(-A / t) for t in taus]
            base = up(G[l + 1], G[l]); hb = tents(base.ravel(), Kb).reshape(*base.shape, Kb) if Kb > 1 else np.ones(base.shape + (1,), np.float32)
            out.append((l, [Lp[l] * g * hb[..., k] for g in gates for k in range(Kb)]))
        return out, up, G

    def maps(self, lab_img):
        """(H, W, F_L) full-size feature maps for dL and (H, W, F_c) for the chroma scale (training)."""
        L = lab_img[..., 0]; terms, up, G = self.level_terms(L); H, W = L.shape; FL, sums = [], []
        def to_full(x, l):
            for k in range(l, 0, -1): x = up(x, G[k - 1])
            return x
        for l, ms in terms:
            full = [to_full(m, l) for m in ms]; FL += full; sums.append(full[0] if self.spec.get('Kb', 3) == 1 else sum(full[:self.spec.get('Kb', 3)]))
        T = tents(L.ravel(), self.spec.get('K', 12)).reshape(H, W, -1)
        FL = np.concatenate([np.stack(FL, -1), T], -1)
        FC = np.concatenate([T, np.stack(sums, -1) / 20], -1)
        return FL.astype(np.float32), FC.astype(np.float32)

    def effect(self, lab_img, v):
        FL, FC = self.maps(lab_img); p = self.psi(v); a, b = lab_img[..., 1], lab_img[..., 2]
        dL = FL @ (self.W[0] @ p); sc = FC @ (self.W[1] @ p)
        return np.stack([dL, a * sc, b * sc], -1)

    def effect_fast(self, lab_img, v):
        """effect() computed level by level (gains at each level's own size, one Laplacian collapse): same values."""
        import cv2
        sp = self.spec; n = sp.get('levels', 6); taus = sp.get('taus', [3.0, 10.0]); Kb = sp.get('Kb', 3); K = sp.get('K', 12)
        p = self.psi(v); wL = self.W[0] @ p; wC = self.W[1] @ p; ng = 1 + len(taus)
        L = np.ascontiguousarray(lab_img[..., 0], np.float32); G, Lp, up = lap_pyr(L, n); accL = accC = None
        for l in range(n - 1, -1, -1):
            A = cv2.pyrUp(cv2.pyrDown(np.abs(Lp[l])), dstsize=(Lp[l].shape[1], Lp[l].shape[0])); base = up(G[l + 1], G[l])
            hb = tents(base.ravel(), Kb).reshape(*base.shape, Kb) if Kb > 1 else np.ones(base.shape + (1,), np.float32)
            gates = [np.ones_like(A)] + [np.exp(-A / t) for t in taus]; w = wL[l * ng * Kb:(l + 1) * ng * Kb].reshape(ng, Kb)
            gain = sum(gates[m] * (hb @ w[m]) for m in range(ng))
            rL = Lp[l] * gain; rC = Lp[l] * (wC[K + l] / 20)
            accL = rL if accL is None else up(accL, Lp[l]) + rL; accC = rC if accC is None else up(accC, Lp[l]) + rC
        Lf = L.ravel(); T = tents(Lf, K)
        dL = accL + (T @ wL[n * ng * Kb:]).reshape(L.shape); sc = accC + (T @ wC[:K]).reshape(L.shape)
        return np.stack([dL, lab_img[..., 1] * sc, lab_img[..., 2] * sc], -1)

    def to_json(self):
        return {'tool': self.tool, 'spec': self.spec, 'W': [w.tolist() for w in self.W]}

    @classmethod
    def from_json(cls, d):
        return cls(d['tool'], d['spec'], [np.array(w) for w in d['W']])


def prep_detail(rows, m, n_px=3000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for f, v, n, r in rows:
        N, R = load(n), load(r)
        if N.shape != R.shape: continue
        Nl, Rl = lab(N), lab(R); FL, FC = m.maps(Nl); i = rng.choice(FL.shape[0] * FL.shape[1], n_px, replace=False)
        D = (Rl - Nl).reshape(-1, 3)[i]; ab = Nl.reshape(-1, 3)[i, 1:]
        out.append((f, v, FL.reshape(-1, FL.shape[-1])[i], FC.reshape(-1, FC.shape[-1])[i], D, ab))
    return out


def fit_detail(tool, data, spec, lam=1e-3):
    m = DetailModel(tool, spec); W = []
    for which in (0, 1):
        nf = data[0][2 + which].shape[1]; npsi = 6; A = np.zeros((nf * npsi,) * 2); B = np.zeros(nf * npsi)
        for f, v, FL, FC, D, ab in data:
            p = m.psi(v)
            if which == 0: X = (FL[:, :, None] * p[None, None, :]).reshape(len(FL), -1); y = D[:, 0]
            else:                       # a*, b* changes: both channels share the chroma scale sc (da = a * sc, db = b * sc)
                X0 = (FC[:, :, None] * p[None, None, :]).reshape(len(FC), -1)
                X = np.vstack([X0 * ab[:, :1], X0 * ab[:, 1:]]); y = np.concatenate([D[:, 1], D[:, 2]])
            A += X.T @ X; B += X.T @ y
        A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A); W.append(np.linalg.solve(A, B).reshape(nf, npsi))
    m.W = W; return m


def score_detail(m, rows):
    out = []
    for f, v, n, r in rows:
        N, R = load(n), load(r)
        if N.shape != R.shape: continue
        Nl, Rl = lab(N), lab(R); out.append({'family': f[:8], 'v': v, 'model': de00(Nl + m.effect(Nl, v), Rl), 'nothing': de00(Nl, Rl)})
    return out


def cmd_dsweep(tool, specs, lam):
    fit_rows, val_rows = split_rows(tool)
    for spec in specs:
        t0 = time.time(); m = DetailModel(tool, spec); m = fit_detail(tool, prep_detail(fit_rows, m), spec, lam)
        print(json.dumps({'tool': tool, 'spec': spec, 'lam': lam, 'fit_s': round(time.time() - t0), **summ(score_detail(m, val_rows))}), flush=True)


def cmd_dfinal(tool, spec, lam, out):
    fit_rows, val_rows = split_rows(tool); m = DetailModel(tool, spec); m = fit_detail(tool, prep_detail(fit_rows + val_rows, m), spec, lam)
    test = score_detail(m, [r for c in TEST_CHUNKS for r in render_rows(tool, [c], 'test')])
    res = {'tool': tool, 'spec': spec, 'lam': lam, 'test_ladder': by_value(test, ('model', 'nothing')), 'test_rows': test}
    print(json.dumps({k: v for k, v in res.items() if k != 'test_rows'}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / f'detail_{tool}.json').write_text(json.dumps(m.to_json()))
    (Path(out) / f'detail_{tool}_test.json').write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- per-photo grid model (GB evaluated on a grid, once per photo)
GRID_AXES = {'L': (0.0, 100.0, 13), 'g5': (-2.0, 2.0, 7), 'g20': (-2.0, 2.0, 7)}


class GridModel:
    """A per-photo 3-D table over (pixel L*, g5, g20) -> (dL*, chroma scale s), where a* and b* scale by (1 + s).
    The table is a small gradient-boosted model of (L*, g5, g20, image statistics, slider) evaluated once per photo
    on GRID_AXES' 13 x 7 x 7 grid points; pixels then read it by trilinear lookup. No model runs per pixel."""
    def __init__(self, tool, spec, models=None):
        self.tool, self.spec, self.models = tool, spec, models

    def x(self, L, g5, g20, z, v):
        st = np.array([z[k] for k in self.spec['stats']], np.float32)
        return np.hstack([np.stack([L, g5, g20], 1), np.tile(st, (len(L), 1)), np.full((len(L), 1), v, np.float32)]).astype(np.float32)

    def table(self, z, v):
        ax = [np.linspace(*GRID_AXES[k]) for k in ('L', 'g5', 'g20')]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
        X = self.x(G[:, 0], G[:, 1], G[:, 2], z, v); out = np.stack([m.predict(X) for m in self.models], 1)
        return out.reshape(len(ax[0]), len(ax[1]), len(ax[2]), 2).astype(np.float32)

    def apply_points(self, lab_px, z, v, loc):
        """loc: (P, 2) = g5, g20 (local_maps). Returns dLab."""
        T = self.table(z, v); n = [GRID_AXES[k][2] for k in ('L', 'g5', 'g20')]; lo = [GRID_AXES[k][0] for k in ('L', 'g5', 'g20')]; hi = [GRID_AXES[k][1] for k in ('L', 'g5', 'g20')]
        q = [np.clip((c - lo[k]) / (hi[k] - lo[k]), 0, 1) * (n[k] - 1) for k, c in enumerate((lab_px[:, 0], loc[:, 0], loc[:, 1]))]
        i = [np.minimum(c.astype(np.int32), n[k] - 2) for k, c in enumerate(q)]; f = [(c - i[k]).astype(np.float32) for k, c in enumerate(q)]
        out = 0
        for d0 in (0, 1):
            w0 = f[0] if d0 else 1 - f[0]
            for d1 in (0, 1):
                w1 = w0 * (f[1] if d1 else 1 - f[1])
                for d2 in (0, 1):
                    out = out + (w1 * (f[2] if d2 else 1 - f[2]))[:, None] * T[i[0] + d0, i[1] + d1, i[2] + d2]
        return np.stack([out[:, 0], lab_px[:, 1] * out[:, 1], lab_px[:, 2] * out[:, 1]], 1)


def fit_grid(tool, rows, spec, n_px=6000, seed=0):
    """Pixels of the training renders: features (L*, g5, g20, statistics, v), targets dL* and the chroma scale
    s = C_render / C_noop - 1 (pixels with C_noop >= 4 only); plus v = 0 rows with zero change."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = GridModel(tool, spec); rng = np.random.default_rng(seed); X, YL, XC, YC = [], [], [], []
    for f, v, n, r in rows:
        N, R = load(n), load(r)
        if N.shape != R.shape: continue
        Nl, Rl = lab(N), lab(R); z = descriptor(probe_of(N) / 255.0); M = local_maps(N / 255.0, Nl, ('g5', 'g20')).reshape(-1, 2)
        P = Nl.reshape(-1, 3); Q = Rl.reshape(-1, 3); i = rng.choice(len(P), min(n_px, len(P)), replace=False)
        F = m.x(P[i, 0], M[i, 0], M[i, 1], z, v); X.append(F); YL.append(Q[i, 0] - P[i, 0])
        Cn, Cr = np.hypot(P[i, 1], P[i, 2]), np.hypot(Q[i, 1], Q[i, 2]); ok = Cn >= 4; XC.append(F[ok]); YC.append(np.clip(Cr[ok] / Cn[ok] - 1, -1, 2))
        j = rng.choice(len(P), 1500, replace=False); F0 = m.x(P[j, 0], M[j, 0], M[j, 1], z, 0.0); X.append(F0); YL.append(np.zeros(len(j))); XC.append(F0); YC.append(np.zeros(len(j)))
    kw = dict(max_iter=spec.get('iters', 300), learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    m.models = [HistGradientBoostingRegressor(**kw).fit(np.concatenate(X), np.concatenate(YL)), HistGradientBoostingRegressor(**kw).fit(np.concatenate(XC), np.concatenate(YC))]
    return m


def score_grid(m, rows):
    out = []
    for f, v, n, r in rows:
        N, R = load(n), load(r)
        if N.shape != R.shape: continue
        Nl, Rl = lab(N), lab(R); z = descriptor(probe_of(N) / 255.0); M = local_maps(N / 255.0, Nl, ('g5', 'g20')).reshape(-1, 2)
        E = m.apply_points(Nl.reshape(-1, 3), z, v, M).reshape(Nl.shape)
        out.append({'family': f[:8], 'v': v, 'model': de00(Nl + E, Rl), 'nothing': de00(Nl, Rl)})
    return out


def cmd_gsweep(tool, specs):
    fit_rows, val_rows = split_rows(tool)
    for spec in specs:
        t0 = time.time(); m = fit_grid(tool, fit_rows, spec)
        print(json.dumps({'tool': tool, 'spec': spec, 'fit_s': round(time.time() - t0), **summ(score_grid(m, val_rows))}), flush=True)


def cmd_gfinal(tool, spec, out):
    import pickle
    fit_rows, val_rows = split_rows(tool); m = fit_grid(tool, fit_rows + val_rows, spec)
    test = score_grid(m, [r for c in TEST_CHUNKS for r in render_rows(tool, [c], 'test')])
    res = {'tool': tool, 'spec': spec, 'test_ladder': by_value(test, ('model', 'nothing')), 'test_rows': test}
    print(json.dumps({k: v for k, v in res.items() if k != 'test_rows'}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / f'grid_{tool}.pkl').write_bytes(pickle.dumps(m))
    (Path(out) / f'grid_{tool}_test.json').write_text(json.dumps(res, indent=1))


def render_rows(tool, chunks, split):
    """[(family, value, noop path, render path)] for one tool over the chunks' renders of one split."""
    return [(f, v[0], n, r) for f, s, v, n, r in jf.pairs(chunks, tool) if s == split]


def prep(rows, n_px=3000, seed=0, local=()):
    """Per render: (family, v, descriptor, sampled input Lab, sampled target dLab, sampled local inputs)."""
    rng = np.random.default_rng(seed); out = []
    for f, v, n, r in rows:
        N, R = load(n), load(r)
        if N.shape != R.shape: continue
        Nl, Rl = lab(N), lab(R); z = descriptor(probe_of(N) / 255.0); M = local_maps(N / 255.0, Nl, local)
        i = rng.choice(Nl.shape[0] * Nl.shape[1], min(n_px, Nl.shape[0] * Nl.shape[1]), replace=False)
        out.append((f, v, z, Nl.reshape(-1, 3)[i], (Rl - Nl).reshape(-1, 3)[i], M.reshape(-1, M.shape[-1])[i]))
    return out


def fit_pix(tool, data, spec, lam=1e-2):
    Z = {k: np.array([d[2][k] for d in data]) for k in STATS}
    norm = {'mu': {k: float(Z[k].mean()) for k in STATS}, 'sd': {k: float(Z[k].std() + 1e-9) for k in STATS}}
    if spec.get('m'): norm['m_range'] = [float(np.percentile(Z[spec['m']], 2)), float(np.percentile(Z[spec['m']], 98))]
    m = PixModel(tool, spec, None, norm); W = []
    n_phi = [F.shape[1] for F in m.phi(data[0][3][:2], data[0][2], data[0][5][:2])]; n_psi = len(m.psi(data[0][2], 50.0))
    n_t = [T.shape[1] for T in m.tphi(data[0][3][:2], data[0][5][:2])]; n_q = len(m.psi_v(50.0))
    for c in range(3):
        nA = n_phi[c] * n_psi + n_t[c] * n_q; A = np.zeros((nA, nA)); B = np.zeros(nA)
        for f, v, z, X, Y, M in data:
            F = m.phi(X, z, M)[c]; p = m.psi(z, v); D = (F[:, :, None] * p[None, None, :]).reshape(len(F), -1)
            if n_t[c]: T = m.tphi(X, M)[c]; q = m.psi_v(v); D = np.hstack([D, (T[:, :, None] * q[None, None, :]).reshape(len(T), -1)])
            A += D.T @ D; B += D.T @ Y[:, c]
        A[np.diag_indices_from(A)] += lam * np.trace(A) / len(A); w = np.linalg.solve(A, B)
        Wc = np.zeros((n_phi[c] + n_t[c], max(n_psi, n_q))); Wc[:n_phi[c], :n_psi] = w[:n_phi[c] * n_psi].reshape(n_phi[c], n_psi)
        if n_t[c]: Wc[n_phi[c]:, :n_q] = w[n_phi[c] * n_psi:].reshape(n_t[c], n_q)
        W.append(Wc)
    vals = [d[1] for d in data]; m.W = W; m.span = [float(min(vals)), float(max(vals))]; return m


def score(m, rows):
    """Per render: model dE00 and doing nothing, full 512-px image."""
    out = []
    for f, v, n, r in rows:
        N, R = load(n), load(r)
        if N.shape != R.shape: continue
        Nl, Rl = lab(N), lab(R); z = descriptor(probe_of(N) / 255.0); X = Nl.reshape(-1, 3)
        M = local_maps(N / 255.0, Nl, m.spec.get('local', ())); M = M.reshape(-1, M.shape[-1])
        out.append({'family': f[:8], 'v': v, 'model': de00(Nl + m.effect(X, z, v, M).reshape(Nl.shape), Rl), 'nothing': de00(Nl, Rl)})
    return out


def by_value(rows, cols=('model', 'nothing')):
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows: g[r['v']].append(r)
    return {f'{v:+g}': {'n': len(rs), **{c: round(float(np.median([r[c] for r in rs])), 3) for c in cols if c in rs[0]},
                        **{c + '_T3P0': round(float(np.median([r[c] for r in rs if r.get('chunk') in ('T3', 'P0')])), 3) for c in cols[:1] if any(r.get('chunk') in ('T3', 'P0') for r in rs)}}
            for v, rs in sorted(g.items())}


def bands(rows):
    out = {}
    for name, sel in (('neg', lambda v: v < 0), ('+1..+40', lambda v: 0 < v <= 40), ('+41..+100', lambda v: v > 40)):
        rs = [r for r in rows if sel(r['v'])]
        if rs: out[name] = {'n': len(rs), **{c: round(float(np.median([r[c] for r in rs])), 3) for c in ('model', 'nothing') if c in rs[0]}}
    return out


def split_rows(tool):
    rows = render_rows(tool, TRAIN_CHUNKS, 'train'); hold = jf.held_out([r[0] for r in rows])
    return [r for r in rows if r[0] not in hold], [r for r in rows if r[0] in hold]


def summ(val):
    ext = [r['model'] for r in val if abs(r['v']) >= 70]
    return {'median': round(float(np.median([r['model'] for r in val])), 3), 'mean': round(float(np.mean([r['model'] for r in val])), 3), 'bands': bands(val),
            'extreme_70': {'n': len(ext), 'median': round(float(np.median(ext)), 3) if ext else None}}


def cmd_sweep(tool, specs, lam):
    """Model selection on the held-out training photos (every fifth photo)."""
    fit_rows, val_rows = split_rows(tool); data = {}
    for spec in specs:
        loc = tuple(spec.get('local', ()))
        if loc not in data: data[loc] = prep(fit_rows, local=loc)
        m = fit_pix(tool, data[loc], spec, lam); print(json.dumps({'tool': tool, 'spec': spec, 'lam': lam, **summ(score(m, val_rows))}), flush=True)


def cmd_final(tool, spec, lam, out):
    """Refit on every training photo, then score the test ladders (report only)."""
    fit_rows, val_rows = split_rows(tool); m = fit_pix(tool, prep(fit_rows + val_rows, local=tuple(spec.get('local', ()))), spec, lam)
    test = score(m, [r for c in TEST_CHUNKS for r in render_rows(tool, [c], 'test')])
    res = {'tool': tool, 'spec': spec, 'lam': lam, 'renders_fit': len(fit_rows) + len(val_rows), 'test_ladder': by_value(test, ('model', 'nothing')), 'test_rows': test}
    print(json.dumps({k: v for k, v in res.items() if k != 'test_rows'}), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / f'pix_{tool}.json').write_text(json.dumps(m.to_json()))
    (Path(out) / f'pix_{tool}_test.json').write_text(json.dumps(res, indent=1))
    return m, res


# ---------------------------------------------------------------- ensembles (members' effects averaged)
def fit_member(tool, rows, spec):
    kind = spec.get('kind', 'pix')
    if kind == 'grid': return kind, fit_grid(tool, rows, spec)
    if kind == 'detail': m = DetailModel(tool, spec); return kind, fit_detail(tool, prep_detail(rows, m), spec, spec.get('lam', 1e-3))
    return kind, fit_pix(tool, prep(rows, local=tuple(spec.get('local', ()))), spec, spec.get('lam', 1e-2))


def member_effect(kind, m, N, Nl, z, v):
    """One member's Lab effect on a 512-px no-op render N (uint8) with Lab Nl (training/scoring path)."""
    X = Nl.reshape(-1, 3)
    if kind == 'grid': return m.apply_points(X, z, v, local_maps(N / 255.0, Nl, ('g5', 'g20')).reshape(-1, 2)).reshape(Nl.shape)
    if kind == 'detail': return m.effect(Nl, v)
    M = local_maps(N / 255.0, Nl, m.spec.get('local', ()), m.spec.get('maps') == 'fast'); return m.effect(X, z, v, M.reshape(len(X), M.shape[-1])).reshape(Nl.shape)


def save_member(kind, m, path):
    import pickle
    if kind == 'grid': path.with_suffix('.pkl').write_bytes(pickle.dumps(m)); return path.with_suffix('.pkl').name
    path.with_suffix('.json').write_text(json.dumps(m.to_json())); return path.with_suffix('.json').name


def cmd_efinal(tool, members, out):
    """Fit every member on all training photos, save them, record the ensemble in OUT/fast_models.json, and score
    the test ladders (each member and the average; report only)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); fit_rows, val_rows = split_rows(tool); fitted = []
    for k, spec in enumerate(members):
        kind, m = fit_member(tool, fit_rows + val_rows, spec); f = save_member(kind, m, out / f'{tool}_{k}_{kind}'); fitted.append((kind, m, f, spec))
    rows = []
    for f_, v, n, r in [r for c in TEST_CHUNKS for r in render_rows(tool, [c], 'test')]:
        N, R = load(n), load(r)
        if N.shape != R.shape: continue
        Nl, Rl = lab(N), lab(R); z = descriptor(probe_of(N) / 255.0); E = [member_effect(kind, m, N, Nl, z, v) for kind, m, _, _ in fitted]
        row = {'family': f_[:8], 'chunk': Path(n).parent.parent.name, 'v': v, 'nothing': de00(Nl, Rl), 'model': de00(Nl + sum(E) / len(E), Rl)}
        for k, e in enumerate(E): row[f'm{k}'] = de00(Nl + e, Rl)
        rows.append(row)
    cols = ('model', 'nothing') + tuple(f'm{k}' for k in range(len(fitted)))
    res = {'tool': tool, 'members': [{'kind': kd, 'file': f, 'spec': sp} for kd, _, f, sp in fitted], 'test_ladder': by_value(rows, cols), 'test_rows': rows}
    print(json.dumps({k: v for k, v in res.items() if k != 'test_rows'}), flush=True)
    (out / f'ens_{tool}_test.json').write_text(json.dumps(res, indent=1))
    mp = out / 'fast_models.json'; man = json.loads(mp.read_text()) if mp.exists() else {}
    man[tool] = [{'kind': kd, 'file': f, 'spec': sp} for kd, _, f, sp in fitted]; mp.write_text(json.dumps(man, indent=1))


def main(argv):
    cmd, a = argv[1], argv[2:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if cmd == 'sweep': cmd_sweep(a[0], [json.loads(x) for x in opt('--specs').split(';')], float(opt('--lam', 1e-2)))
    elif cmd == 'final': cmd_final(a[0], json.loads(opt('--spec')), float(opt('--lam', 1e-2)), opt('--out', str(OUT)))
    elif cmd == 'efinal': cmd_efinal(a[0], json.loads(opt('--members')), opt('--out', str(OUT)))
    elif cmd == 'gsweep': cmd_gsweep(a[0], [json.loads(x) for x in opt('--specs').split(';')])
    elif cmd == 'gfinal': cmd_gfinal(a[0], json.loads(opt('--spec')), opt('--out', str(OUT)))
    elif cmd == 'dsweep': cmd_dsweep(a[0], [json.loads(x) for x in opt('--specs').split(';')], float(opt('--lam', 1e-3)))
    elif cmd == 'dfinal': cmd_dfinal(a[0], json.loads(opt('--spec')), float(opt('--lam', 1e-3)), opt('--out', str(OUT)))
    else: sys.exit(__doc__)


if __name__ == '__main__':
    import jpath_fast_fit                  # run from the module so pickles name jpath_fast_fit.GridModel, not __main__
    jpath_fast_fit.main(sys.argv)
