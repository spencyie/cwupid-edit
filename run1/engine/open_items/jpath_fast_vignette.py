"""Non-neural post-crop vignette for the fast JPEG-path renderer (exploratory, WR4 candidate, 20 Oct 2026).

Replaces the frozen positional network (fit_point_ops 'vignette', 178 ms single-core at 512 px) in jpath_fast.py.
Structure identified from the batch's Lightroom vignette renders (JPATH_PROBE_FINDINGS_20261019.md, "Fast renderer,
session 3: the vignette"); Highlight Priority only (style 1, as recipe_renderer.plan requires):

  mask   m = P((rho - cen) / w),  rho = ((|x|^p + |y|^p) / 2)^(1/p),  x = u e^{la bx(R)},  y = v e^{-la by(R)}
         u, v: frame coordinates in [-1, 1]; la = log(W / H); R = roundness / 100. Roundness > 0 warps the frame
         ellipse toward a pixel-space circle (bx = by = R / 2 in the data); roundness < 0 raises the superellipse
         exponent p. cen and log w are additive 1-D tables of midpoint, feather and roundness; P is a learned
         monotone profile from 0 to 1.
  tone   amount < 0: a per-channel gain in linear ProPhoto, 2^(-S(|A|) m q_k), q_k a table of the channel's level and
         the vignette's Highlights slider (brighter channels are darkened less, much less at Highlights 100);
         amount > 0: a blend toward white in a learned gamma space with weight S+(A) m;
         plus a residual 9^3 LUT family over s = A m (13 levels) and the Highlights slider (3 levels), zero at s = 0.

Every parameter is a small table (vignette.npz, ~90k numbers, mostly the residual LUTs). torch is used only offline,
as the optimiser of those tables; rendering is numpy + cv2:
  - the mask is separable up to one table lookup: |x|^p per column, |y|^p per row, m = Pq(rho^p) tabulated per recipe;
  - the colour response for the recipe is tabulated as K 3D LUTs at mask levels m_k = k / (K - 1), applied per pixel
    by trilinear lookup in the two levels around m (four cv2.remap slices) and linear blending.

Data: the 330 vignette renders of the batch (jpath_batch TRAIN_PLAN/TEST_DRAWS; 300 training photos, 30 test photos),
each against the photo's own Lightroom no-op render, at the 512-px scoring scale (jpath_fast_fit.load). Model
selection on every fifth training photo (jpath_fit.held_out); the final tables are refitted on all 300.

Usage (Mac, open_items/):
  jpath_fast_vignette.py prep [--n 4000]                       sample pixels -> VIG_DIR/vsamples<n>.npz
  jpath_fast_vignette.py fit CFG_JSON TAG [--steps 2000] [--all]  fit (on train, or train + held-out with --all)
  jpath_fast_vignette.py export TAG OUT_DIR                    tables -> OUT_DIR/vignette.npz (jpath_fast loads it)
  jpath_fast_vignette.py score OUT_DIR [--split test]          full-image dE00 vs Lightroom: tables, frozen MLP, nothing
"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import recipe_renderer as rr

VIG_DIR = Path(os.environ.get('JPATH_VIG_DIR', '/path/to/jpath_20261019/fast/vignette'))   # samples, fits, cached pairs (not committed);
# moved to the burner on 21 Oct (Mac disk floor): user@burner:~/lrxm/jpath/fast_vignette
KEYS = ['PostCropVignetteAmount', 'PostCropVignetteMidpoint', 'PostCropVignetteFeather', 'PostCropVignetteRoundness', 'PostCropVignetteHighlightContrast']
TO_PP = np.array([[0.52934585, 0.3300728, 0.14058124], [0.0983744, 0.87346108, 0.0281647], [0.01688319, 0.11767247, 0.86544427]])   # looks.TO_PP[0]
FINAL_CFG = {'qmode': 'chan', 'geo': 'add', 'space': 'pp', 'lut': [9, 13, 3], 'lreg': 3e-3}     # model selection: findings, session 3
LEVELS = 17                 # mask levels of the per-recipe LUT stack (stack check in the findings)
# Clarity changes the vignette in whole recipes (order probes VO1 and VO2: Lightroom's combined render against the
# tables on its Clarity render, best amount factor at Clarity -60/-30/+30/+60/+100: x0.88/0.91/1.21/1.49/1.94 for
# -50, x0.76/0.87/1.15/1.30/1.43 for +40). CLARITY_RULE, with c = Clarity / 100:
#   amount < 0: exp(0.66 c) for c > 0, 1 + 0.22 c for c < 0;   amount > 0: 1 + 0.45 c for c > 0, 1 + 0.41 c for c < 0.
# CLARITY_MODE 'linear' = the first rule from VO1 alone, 1 + CLARITY_GAIN c for either sign; 'off' = no factor.
CLARITY_RULE = {'neg': (0.66, 0.22), 'pos': (0.45, 0.41)}
CLARITY_MODE = 'rule'
CLARITY_GAIN = 0.75
CLARITY_NEG = True


def clarity_factor(a, cl):
    """The vignette amount's factor for amount a and Clarity cl (both / 100)."""
    if CLARITY_MODE == 'off' or not cl or not a: return 1.0
    if CLARITY_MODE == 'linear': return 1 + CLARITY_GAIN * cl if (cl > 0 or CLARITY_NEG) else 1.0
    kp, kn = CLARITY_RULE['neg' if a < 0 else 'pos']
    if cl < 0: return 1 + kn * cl
    return math.exp(kp * cl) if a < 0 else 1 + kp * cl
LUT_N = 17                  # colour grid of each level


def settings(s):
    """The five sliders / 100, defaults as recipe_renderer (midpoint 50, feather 50, roundness 0, highlights 0)."""
    return np.array([rr.num(s.get(k), rr.DEFAULTS.get(k, 0.0)) / 100 for k in KEYS], np.float64)


# ---------------------------------------------------------------- data
def pairs():
    """Every vignette render of the batch with its photo's no-op render: [{chunk, family, split, s, noop, render}]."""
    import jpath_fit as jf, jpath_fast_data as fd
    jf.CHUNKS = fd.ROOT; out = []
    for c in fd.ALL:
        man = jf.load_chunk(c); noop = {j['family']: j['export'] for j in man['jobs'] if j['tool'] == 'noop' and j['export']}
        for j in man['jobs']:
            if j['tool'] == 'vignette' and j['export'] and j['family'] in noop:
                out.append({'chunk': c, 'family': j['family'], 'split': j['split'], 's': {k: rr.num(v) for k, v in j['setting'].items()},
                            'noop': noop[j['family']], 'render': j['export']})
    hold = jf.held_out([p['family'] for p in out if p['split'] == 'train'])
    for p in out:
        if p['split'] == 'train' and p['family'] in hold: p['split'] = 'val'
    return out


def frame_uv(H, W):
    return (np.arange(W) + 0.5) / W * 2 - 1, (np.arange(H) + 0.5) / H * 2 - 1


def prep(n=4000, seed=0):
    import jpath_fast_fit as ff
    P = pairs(); rng = np.random.default_rng(seed); cols = {k: [] for k in ('cin', 'cout', 'u', 'v', 'la', 'S', 'rid')}
    for i, p in enumerate(P):
        N, Y = ff.load(p['noop']), ff.load(p['render']); H, W = N.shape[:2]
        idx = rng.choice(H * W, min(n, H * W), replace=False); yy, xx = np.divmod(idx, W); u, v = frame_uv(H, W)
        cols['cin'].append(N.reshape(-1, 3)[idx]); cols['cout'].append(Y.reshape(-1, 3)[idx]); cols['u'].append(u[xx].astype(np.float32))
        cols['v'].append(v[yy].astype(np.float32)); cols['la'].append(np.full(len(idx), math.log(W / H), np.float32))
        cols['S'].append(np.tile(settings(p['s']).astype(np.float32), (len(idx), 1))); cols['rid'].append(np.full(len(idx), i, np.int32))
    VIG_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(VIG_DIR / f'vsamples{n}.npz', split=np.array([p['split'] for p in P]), **{k: np.concatenate(v) for k, v in cols.items()})
    print({s: sum(p['split'] == s for p in P) for s in ('train', 'val', 'test')})


# ---------------------------------------------------------------- the model (torch: offline optimiser only)
def _torch_model(cfg):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    TP = torch.tensor(TO_PP, dtype=torch.float32); TPi = torch.linalg.inv(TP); LUM = torch.tensor([0.2126, 0.7152, 0.0722])
    dec = lambda c: torch.where(c > 0.04045, ((c.clamp(min=0) + 0.055) / 1.055) ** 2.4, c / 12.92)
    enc = lambda l: torch.where(l > 0.0031308, 1.055 * l.clamp(min=1e-12) ** (1 / 2.4) - 0.055, 12.92 * l)

    def i1(x, tab, lo=0.0, hi=1.0):
        K = tab.shape[0]; f = ((x - lo) / (hi - lo)).clamp(0, 1) * (K - 1); i0 = f.detach().floor().clamp(max=K - 2).long(); t = f - i0
        return tab[i0] * (1 - t) + tab[i0 + 1] * t

    def i2(x, y, tab):
        Kx, Ky = tab.shape; fx = x.clamp(0, 1) * (Kx - 1); fy = y.clamp(0, 1) * (Ky - 1)
        ix = fx.detach().floor().clamp(max=Kx - 2).long(); iy = fy.detach().floor().clamp(max=Ky - 2).long(); tx = fx - ix; ty = fy - iy
        return tab[ix, iy] * (1 - tx) * (1 - ty) + tab[ix + 1, iy] * tx * (1 - ty) + tab[ix, iy + 1] * (1 - tx) * ty + tab[ix + 1, iy + 1] * tx * ty

    def tri(c, D, i, j):
        n = D.shape[2]; f = c.detach().clamp(0, 1) * (n - 1); k0 = f.floor().clamp(max=n - 2).long(); t = f - k0; out = 0
        for dr in (0, 1):
            for dg in (0, 1):
                for db in (0, 1):
                    w = (t[:, 0] if dr else 1 - t[:, 0]) * (t[:, 1] if dg else 1 - t[:, 1]) * (t[:, 2] if db else 1 - t[:, 2])
                    out = out + w[:, None] * D[i, j, k0[:, 0] + dr, k0[:, 1] + dg, k0[:, 2] + db]
        return out

    class Vig(nn.Module):
        def __init__(self):
            super().__init__(); R = torch.linspace(-1, 1, 21); g = torch.linspace(0, 1, 11)
            self.bx = nn.Parameter(0.5 * R.clamp(min=0)); self.by = nn.Parameter(0.5 * R.clamp(min=0))
            self.tp = nn.Parameter(torch.log(torch.exp(1 + 3 * (-R).clamp(min=0)) - 1))              # p = 1 + softplus(tp)
            if cfg.get('geo', 'add') == '2d':                                                       # rejected: overfits (findings)
                self.cen = nn.Parameter((0.35 + 0.5 * g)[:, None].repeat(1, 11).clone()); self.lw = nn.Parameter(torch.log(0.05 + 0.4 * g)[None, :].repeat(11, 1).clone())
            else:
                self.cm = nn.Parameter(0.45 + 0.5 * g); self.cf = nn.Parameter(torch.zeros(11)); self.cr = nn.Parameter(torch.zeros(21))
                self.wf = nn.Parameter(torch.log(0.05 + 0.4 * g)); self.wm = nn.Parameter(torch.zeros(11)); self.wr = nn.Parameter(torch.zeros(21))
            tk = torch.linspace(-1, 1, 41); ss = 0.5 - 0.5 * torch.cos(math.pi * (tk + 1) / 2); inc = torch.diff(ss).clamp(min=1e-3)
            self.tP = nn.Parameter(torch.log(torch.expm1(inc / inc.sum() * 40)))
            self.Sn = nn.Parameter(6.5 * torch.linspace(0, 1, 11)); self.Sp = nn.Parameter(0.7 * torch.linspace(0, 1, 11))
            if cfg.get('str2d'):      # strength as a table over (|amount|, mask level), zero on both axes' first knot
                a, mm = torch.linspace(0, 1, 11)[:, None], torch.linspace(0, 1, 17)[None, :]
                self.Tn = nn.Parameter(6.5 * a * mm); self.Tp = nn.Parameter(0.7 * a * mm)
            self.Q = nn.Parameter(torch.ones(17, 6)); self.Qp = nn.Parameter(torch.ones(17, 3)); self.lg = nn.Parameter(torch.tensor(0.0))
            if cfg.get('lut'): n, ns, nh = cfg['lut']; self.D = nn.Parameter(torch.zeros(ns, nh, n, n, n, 3))

        def T(self, tab):
            z = tab.clone(); z[0] = 0; z[:, 0] = 0; return z

        def Pk(self):
            inc = Fn.softplus(self.tP); P = torch.cat([torch.zeros(1), torch.cumsum(inc, 0)]); return P / P[-1]

        def cen_w(self, mid, fea, R):
            if cfg.get('geo', 'add') == '2d': return i2(mid, fea, self.cen), torch.exp(i2(mid, fea, self.lw)) + 1e-3
            return (i1(mid, self.cm) + i1(fea, self.cf) + i1(R, self.cr, -1, 1),
                    torch.exp(i1(fea, self.wf) + i1(mid, self.wm) + i1(R, self.wr, -1, 1)) + 1e-3)

        def mask(self, u, v, la, S):
            R = S[:, 3]; x = u * torch.exp(la * i1(R, self.bx, -1, 1)); y = v * torch.exp(-la * i1(R, self.by, -1, 1))
            p = 1 + Fn.softplus(i1(R, self.tp, -1, 1)); rho = (((x.abs() + 1e-6) ** p + (y.abs() + 1e-6) ** p) / 2) ** (1 / p)
            cen, w = self.cen_w(S[:, 1], S[:, 2], R); return i1((rho - cen) / w, self.Pk(), -1.0, 1.0)

        def forward(self, c, u, v, la, S):
            A, h = S[:, 0], S[:, 4]; m = self.mask(u, v, la, S); lin = dec(c)
            e = -i2(A.abs(), m, self.T(self.Tn)) if cfg.get('str2d') else -i1(A.abs(), self.Sn) * m
            qmode = cfg.get('qmode', 'chan')
            if cfg.get('space') == 'pp':
                pp = lin @ TP.T
                q = (torch.stack([i2(enc(pp[:, k].clamp(0, 1)), h, self.Q) for k in range(3)], 1) if qmode == 'chan'
                     else i2(enc((lin @ LUM).clamp(0, 1)), h, self.Q)[:, None])
                neg = enc(((pp * torch.exp2(e[:, None] * q)) @ TPi.T).clamp(0, 1))
            else:
                q = (torch.stack([i2(c[:, k], h, self.Q) for k in range(3)], 1) if qmode == 'chan' else
                     i2(c.max(1).values, h, self.Q)[:, None] if qmode == 'max' else i2(enc((lin @ LUM).clamp(0, 1)), h, self.Q)[:, None])
                neg = enc((lin * torch.exp2(e[:, None] * q)).clamp(0, 1))
            gam = 2.2 * torch.exp(self.lg); z = lin.clamp(min=0) ** (1 / gam)
            wp = i2(A.clamp(min=0), m, self.T(self.Tp)) if cfg.get('str2d') else i1(A.clamp(min=0), self.Sp) * m
            qp = torch.stack([i1(z[:, k], self.Qp[:, k]) for k in range(3)], 1)
            out = torch.where((A < 0)[:, None], neg, enc(((z + wp[:, None] * (1 - z) * qp).clamp(0, 1)) ** gam))
            if cfg.get('lut'):
                ns, nh = self.D.shape[:2]; D = self.D.clone(); D[(ns - 1) // 2] = 0                      # identity at s = 0
                fs = ((A * m).clamp(-1, 1) + 1) / 2 * (ns - 1); i0 = fs.detach().floor().clamp(max=ns - 2).long(); ts = fs - i0
                fh = h.clamp(0, 1) * (nh - 1); j0 = fh.detach().floor().clamp(max=nh - 2).long(); th = fh - j0; d = 0
                for di, wi in ((0, 1 - ts), (1, ts)):
                    for dj, wj in ((0, 1 - th), (1, th)): d = d + (wi * wj)[:, None] * tri(c, D, i0 + di, j0 + dj)
                out = (out + d).clamp(0, 1)
            return out
    return Vig()


def torch_lab(rgb):
    import torch
    lin = torch.where(rgb > 0.04045, ((rgb.clamp(0, 1) + 0.055) / 1.055) ** 2.4, rgb.clamp(0, 1) / 12.92)
    xyz = lin @ torch.tensor(rr.M_SRGB, dtype=torch.float32).T / torch.tensor(rr.WHITE, dtype=torch.float32)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-9) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def fit(cfg, tag, steps=2000, fit_on=('train',), n=4000, seed=0, bs=32768):
    """Adam on mean dE76 of sampled pixels, plus smoothness of the slider tables and a ridge on the residual LUTs.
    Reports per-render median/mean dE76 on the sampled pixels of each split."""
    import torch
    torch.manual_seed(seed); z = np.load(VIG_DIR / f'vsamples{n}.npz'); split = z['split'][z['rid']]; rid = z['rid']
    T = {k: torch.tensor(z[k].astype(np.float32) / (255 if k in ('cin', 'cout') else 1)) for k in ('cin', 'cout', 'u', 'v', 'la', 'S')}
    m = _torch_model(cfg); opt = torch.optim.Adam(m.parameters(), lr=cfg.get('lr', 0.02))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.get('lr', 0.02), total_steps=steps, pct_start=0.05)
    tr = np.where(np.isin(split, fit_on))[0]; rng = np.random.default_rng(seed)
    d2 = lambda t: ((t[2:] - 2 * t[1:-1] + t[:-2]) ** 2).sum()
    s2 = lambda t: ((t[2:] - 2 * t[1:-1] + t[:-2]) ** 2).mean() + ((t[:, 2:] - 2 * t[:, 1:-1] + t[:, :-2]) ** 2).mean()
    run = lambda i: m(T['cin'][i], T['u'][i], T['v'][i], T['la'][i], T['S'][i])

    def ev(idx):
        with torch.no_grad():
            o = torch.cat([run(i) for i in np.array_split(idx, max(1, len(idx) // 65536))])
            d = torch.linalg.norm(torch_lab(o) - torch_lab(T['cout'][idx]), dim=1).numpy()
        cnt = np.bincount(rid[idx]); per = (np.bincount(rid[idx], d) / np.maximum(cnt, 1))[cnt > 0]
        return [round(float(np.median(per)), 3), round(float(per.mean()), 3)]
    t0 = time.time()
    for st in range(steps):
        i = rng.choice(tr, bs); loss = torch.linalg.norm(torch_lab(run(i)) - torch_lab(T['cout'][i]), dim=1).mean()
        geo = (s2(m.cen) + s2(m.lw)) if cfg.get('geo', 'add') == '2d' else 0.1 * sum(d2(t) for t in (m.cm, m.cf, m.cr, m.wf, m.wm, m.wr, m.tp, m.by))
        reg = cfg.get('reg', 1.0) * (geo + s2(m.Q)) + 0.1 * d2(m.bx)
        if cfg.get('str2d'): reg = reg + cfg.get('sreg', 1.0) * (s2(m.Tn) + 10 * s2(m.Tp))
        if cfg.get('lut'): reg = reg + cfg.get('lreg', 1e-3) * 1e3 * (m.D ** 2).mean()
        opt.zero_grad(); (loss + reg).backward(); opt.step(); sch.step()
        if st % 500 == 0: print(st, round(loss.item(), 3), f'{time.time() - t0:.0f}s', flush=True)
    res = {'cfg': cfg, 'fit_on': list(fit_on), 'steps': steps, **{sp: ev(np.where(split == sp)[0]) for sp in ('train', 'val', 'test')}}
    print(json.dumps(res), flush=True)
    torch.save(m.state_dict(), VIG_DIR / f'{tag}.pt'); (VIG_DIR / f'{tag}.json').write_text(json.dumps(res)); return m, res


def export(tag, out_dir):
    """The fitted tables -> out_dir/vignette.npz (plain arrays; the softplus/normalisation of P already applied)."""
    import torch, torch.nn.functional as Fn
    res = json.loads((VIG_DIR / f'{tag}.json').read_text()); cfg = res['cfg']
    assert cfg.get('geo', 'add') == 'add' and cfg.get('space') == 'pp' and cfg.get('qmode') == 'chan' and cfg.get('lut'), 'the render-time operator implements the selected model only'
    m = _torch_model(cfg); m.load_state_dict(torch.load(VIG_DIR / f'{tag}.pt')); g = lambda t: t.detach().numpy().astype(np.float64)
    D = g(m.D); D[(D.shape[0] - 1) // 2] = 0
    tabs = {'bx': g(m.bx), 'by': g(m.by), 'tp': g(m.tp), 'cm': g(m.cm), 'cf': g(m.cf), 'cr': g(m.cr), 'wf': g(m.wf), 'wm': g(m.wm),
            'wr': g(m.wr), 'P': g(m.Pk()), 'Sn': g(m.Sn), 'Sp': g(m.Sp), **({'Tn': g(m.T(m.Tn)), 'Tp': g(m.T(m.Tp))} if cfg.get('str2d') else {}), 'Q': g(m.Q), 'Qp': g(m.Qp), 'gamma': np.array(2.2 * math.exp(m.lg.item())), 'D': D}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'vignette.npz', meta=np.array(json.dumps({'tag': tag, **res})), **tabs); print(out / 'vignette.npz')


# ---------------------------------------------------------------- render time (numpy + cv2)
def _bilin(x, y, tab):
    """Bilinear lookup of tab (Kx, Ky) on [0, 1]^2 at arrays x and scalar y."""
    Ky = tab.shape[1]; fy = min(max(y, 0.0), 1.0) * (Ky - 1); j0 = min(int(fy), Ky - 2); t = fy - j0
    col = tab[:, j0] * (1 - t) + tab[:, j0 + 1] * t; return np.interp(np.clip(x, 0, 1), np.linspace(0, 1, len(col)), col)


def _enc01(l):
    """sRGB encoding of linear values already in [0, 1]."""
    return np.where(l > 0.0031308, 1.055 * l ** np.float32(1 / 2.4) - 0.055, 12.92 * l)


class Vignette:
    """The fitted operator. apply(c, s): c float sRGB (H, W, 3) in [0, 1] at any size; s the recipe's settings."""
    def __init__(self, path):
        z = np.load(path); self.t = {k: z[k] for k in z.files if k != 'meta'}; self.meta = json.loads(str(z['meta']))
        self.dec, self.enc = rr.srgb_dec, rr.srgb_enc

    def strength(self, k2, k1, a, m):
        """Stops (negative branch) or white-blend weight (positive) at amount a and mask levels m: the 2-D table over
        (amount, mask level) when the fit has one, else the 1-D amount table times m."""
        t = self.t
        if k2 in t:
            T = t[k2]; fa = min(max(a, 0.0), 1.0) * (T.shape[0] - 1); i = min(int(fa), T.shape[0] - 2); w = fa - i
            row = T[i] * (1 - w) + T[i + 1] * w; return np.interp(m, np.linspace(0, 1, len(row)), row)
        return np.interp(a, np.linspace(0, 1, len(t[k1])), t[k1]) * m

    def mask(self, H, W, S):
        """(H, W) float32 mask in [0, 1]: |x|^p per column, |y|^p per row; m is a function of their sum (rho^p),
        tabulated per recipe on 4097 points and read with one single-channel cv2.remap."""
        import cv2
        t = self.t; mid, fea, R = S[1], S[2], S[3]; la = math.log(W / H); u, v = frame_uv(H, W)
        i = lambda x, k, lo=0.0, hi=1.0: float(np.interp(x, np.linspace(lo, hi, len(t[k])), t[k]))
        p = 1 + math.log1p(math.exp(i(R, 'tp', -1, 1))); ax = (np.abs(u * math.exp(la * i(R, 'bx', -1, 1))) + 1e-6) ** p; ay = (np.abs(v * math.exp(-la * i(R, 'by', -1, 1))) + 1e-6) ** p
        cen = i(mid, 'cm') + i(fea, 'cf') + i(R, 'cr', -1, 1); w = math.exp(i(fea, 'wf') + i(mid, 'wm') + i(R, 'wr', -1, 1)) + 1e-3
        qmax = (ax.max() + ay.max()) / 2; qg = np.linspace(0, qmax, 4097)
        mg = np.interp((qg ** (1 / p) - cen) / w, np.linspace(-1, 1, len(t['P'])), t['P']).astype(np.float32)[None]
        k = 4096 / qmax / 2; mx = (ay * k).astype(np.float32)[:, None] + (ax * k).astype(np.float32)[None, :]
        return cv2.remap(mg, mx, np.zeros_like(mx), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def response(self, c, m, S):
        """The colour response at points c (P, 3) and mask levels m (P,) (float64): the reference, point by point
        (stack() builds the same values per recipe without per-point table lookups)."""
        t = self.t; A, h = S[0], S[4]; lin = self.dec(np.clip(c, 0, 1))
        if A < 0:
            e = -self.strength('Tn', 'Sn', abs(A), m); pp = lin @ TO_PP.T
            q = np.stack([_bilin(self.enc(np.clip(pp[:, k], 0, 1)), h, t['Q']) for k in range(3)], 1)
            out = self.enc(np.clip((pp * np.exp2(e[:, None] * q)) @ np.linalg.inv(TO_PP).T, 0, 1))
        else:
            gam = float(t['gamma']); z = np.maximum(lin, 0) ** (1 / gam); wp = self.strength('Tp', 'Sp', A, m)
            qp = np.stack([np.interp(z[:, k], np.linspace(0, 1, 17), t['Qp'][:, k]) for k in range(3)], 1)
            out = np.clip(z + wp[:, None] * (1 - z) * qp, 0, 1) ** gam; out = self.enc(out)
        D = t['D']; ns, nh, n = D.shape[0], D.shape[1], D.shape[2]
        fs = (np.clip(A * m, -1, 1) + 1) / 2 * (ns - 1); i0 = np.minimum(fs.astype(int), ns - 2); ts = fs - i0
        fh = min(max(h, 0.0), 1.0) * (nh - 1); j0 = min(int(fh), nh - 2); th = fh - j0
        f = np.clip(c, 0, 1) * (n - 1); k0 = np.minimum(f.astype(int), n - 2); tc = f - k0; d = 0
        for di, wi in ((0, 1 - ts), (1, ts)):
            for dj, wj in ((0, 1 - th), (1, th)):
                for dr in (0, 1):
                    for dg in (0, 1):
                        for db in (0, 1):
                            w = wi * wj * (tc[:, 0] if dr else 1 - tc[:, 0]) * (tc[:, 1] if dg else 1 - tc[:, 1]) * (tc[:, 2] if db else 1 - tc[:, 2])
                            d = d + w[:, None] * D[i0 + di, j0 + dj, k0[:, 0] + dr, k0[:, 1] + dg, k0[:, 2] + db]
        return np.clip(out + d, 0, 1)

    def stack(self, S, levels=LEVELS, n=LUT_N):
        """(levels, n, n, n, 3) float32: response() on the colour grid at mask levels m_k = k / (levels - 1). The grid's
        colour terms are computed once; the residual LUTs are reduced to this recipe's Highlights value and the levels'
        s = A m_k on their own 9^3 grid, then upsampled to n^3 separably (exact for trilinear)."""
        t = self.t; A, h = S[0], S[4]; g = np.linspace(0, 1, n); G = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        mk = np.linspace(0, 1, levels); lin = self.dec(G)
        if A < 0:
            pp = lin @ TO_PP.T; q = np.stack([_bilin(self.enc(np.clip(pp[:, k], 0, 1)), h, t['Q']) for k in range(3)], 1)
            e = -self.strength('Tn', 'Sn', abs(A), mk)
            out = _enc01(np.clip((pp[None] * np.exp2(e[:, None, None] * q[None])) @ np.linalg.inv(TO_PP).T, 0, 1).astype(np.float32))
        else:
            gam = float(t['gamma']); z = lin ** (1 / gam); wp = self.strength('Tp', 'Sp', A, mk)
            qp = np.stack([np.interp(z[:, k], np.linspace(0, 1, 17), t['Qp'][:, k]) for k in range(3)], 1)
            out = _enc01((np.clip(z[None] + wp[:, None, None] * ((1 - z) * qp)[None], 0, 1) ** gam).astype(np.float32))
        D = t['D']; ns, nh, nd = D.shape[:3]
        fh = min(max(h, 0.0), 1.0) * (nh - 1); j0 = min(int(fh), nh - 2); th = fh - j0; Dh = D[:, j0] * (1 - th) + D[:, j0 + 1] * th
        fs = (np.clip(A * mk, -1, 1) + 1) / 2 * (ns - 1); i0 = np.minimum(fs.astype(int), ns - 2); ts = (fs - i0)[:, None, None, None, None]
        Dk = Dh[i0] * (1 - ts) + Dh[i0 + 1] * ts                                     # (levels, nd, nd, nd, 3)
        f = g * (nd - 1); j = np.minimum(f.astype(int), nd - 2); U = np.zeros((n, nd)); U[np.arange(n), j] = 1 - (f - j); U[np.arange(n), j + 1] = f - j
        d = np.einsum('ai,bj,ck,lijkd->labcd', U, U, U, Dk, optimize=True)
        return np.clip(out.reshape(levels, n, n, n, 3) + d, 0, 1).astype(np.float32)

    def apply(self, c, s, levels=LEVELS, n=LUT_N):
        S = settings(s); c = np.ascontiguousarray(np.clip(c, 0, 1), np.float32); cl = rr.num(s.get('Clarity2012')) / 100
        S[0] = float(np.clip(S[0] * clarity_factor(S[0], cl), -1, 1))
        if S[0] == 0: return c
        return lut4_image(c, self.mask(*c.shape[:2], S), self.stack(S, levels, n))


def lut4_image(img, m, st):
    """Per pixel: trilinear lookup in the two LUTs of st (K, n, n, n, 3) around the pixel's level m * (K - 1), blended
    linearly. The K LUTs are laid out as one atlas (rows g, columns (k * n + b) * (n + 1) + r, one duplicated column per
    slice, as jpath_fast.lut_image), sampled with four cv2.remap slices."""
    import cv2
    K, n = st.shape[:2]; Wa = n + 1; A = np.empty((n, K, n, Wa, 3), np.float32)
    A[:, :, :, :n] = st.transpose(2, 0, 3, 1, 4); A[:, :, :, n] = st[:, n - 1].transpose(1, 0, 2, 3); A = A.reshape(n, K * n * Wa, 3)
    f = img * (n - 1); b0 = np.minimum(f[..., 2].astype(np.int32), n - 2); tb = (f[..., 2] - b0)[..., None]
    fk = np.clip(m, 0, 1) * (K - 1); k0 = np.minimum(fk.astype(np.int32), K - 2); tk = (fk - k0)[..., None]
    mx = ((k0 * n + b0) * Wa).astype(np.float32) + f[..., 0]; my = np.ascontiguousarray(f[..., 1], np.float32)
    r = lambda dx: cv2.remap(A, mx + dx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    l0, h0, l1, h1 = r(0), r(Wa), r(n * Wa), r(n * Wa + Wa)
    h0 -= l0; h0 *= tb; l0 += h0; h1 -= l1; h1 *= tb; l1 += h1                   # the two levels, b interpolated (in place)
    l1 -= l0; l1 *= tk; l0 += l1; return l0


# ---------------------------------------------------------------- scoring
def score(out_dir, split='test', levels=LEVELS, n=LUT_N, frozen=True):
    """Full-image dE00 (512 px) against Lightroom: the tables, the frozen MLP (recipe_renderer._vignette_run), nothing;
    plus single-thread CPU time of apply()."""
    import cv2, jpath_fast_fit as ff
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(1); V = Vignette(Path(out_dir) / 'vignette.npz'); rows = []
    if frozen: mo = rr.Models(rr_cfg()); ctx = rr.Ctx(mo)
    for p in pairs():
        if p['split'] != split: continue
        N, Y = ff.load(p['noop']), ff.load(p['render'])
        if N.shape != Y.shape: continue
        x = N / 255.0; Yl = ff.lab(Y)
        with threadpool_limits(1):
            t0 = time.process_time(); o = V.apply(x, p['s'], levels, n); dt = time.process_time() - t0
        row = {'family': p['family'], 'chunk': p['chunk'], 's': {k[16:]: p['s'].get(k) for k in KEYS}, 'tables': ff.de00(ff.lab(rr.to_u8(o)), Yl),
               'nothing': ff.de00(ff.lab(N), Yl), 'cpu_ms': round(1000 * dt, 2)}
        if frozen: row['frozen_mlp'] = ff.de00(ff.lab(rr.to_u8(np.clip(rr._vignette_run(x, p['s'], ctx), 0, 1))), Yl)
        rows.append(row)
    cols = [c for c in ('tables', 'frozen_mlp', 'nothing') if c in rows[0]]
    summ = {'split': split, 'n': len(rows), **{c: {'median': round(float(np.median([r[c] for r in rows])), 3), 'mean': round(float(np.mean([r[c] for r in rows])), 3)} for c in cols},
            'tables_better_than_mlp': sum(r['tables'] < r['frozen_mlp'] for r in rows) if frozen else None,
            'cpu_ms_median': round(float(np.median([r['cpu_ms'] for r in rows])), 2), 'cpu_ms_max': max(r['cpu_ms'] for r in rows), 'levels': levels, 'lut_n': n}
    print(json.dumps(summ, indent=1)); return summ, rows


# ---------------------------------------------------------------- order probe (Lightroom)
VIG_N = {'PostCropVignetteAmount': -50, 'PostCropVignetteMidpoint': 50, 'PostCropVignetteFeather': 50, 'PostCropVignetteRoundness': 0,
         'PostCropVignetteStyle': 1, 'PostCropVignetteHighlightContrast': 0}
VIG_P = {**VIG_N, 'PostCropVignetteAmount': 40}
PROBE_TOOLS = {'Dehaze': 50, 'Clarity2012': 60, 'Shadows2012': 60, 'Highlights2012': -60, 'Contrast2012': 50, 'Exposure2012': 1.0,
               'Blacks2012': -40, 'Whites2012': 40, 'Texture': 60}


def probe_plans():
    """[(label, attrs)]: the no-op, the two vignettes, every tool alone, the negative vignette with every tool, the
    positive one with Dehaze and Clarity, and Dehaze + Clarity with and without the negative vignette."""
    T = {t: {t: v} for t, v in PROBE_TOOLS.items()}
    return ([('noop', {}), ('V-', VIG_N), ('V+', VIG_P)] + [(t, a) for t, a in T.items()] + [(f'V-+{t}', {**VIG_N, **a}) for t, a in T.items()]
            + [('V++Dehaze', {**VIG_P, **T['Dehaze']}), ('V++Clarity2012', {**VIG_P, **T['Clarity2012']}),
               ('Dehaze+Clarity2012', {**T['Dehaze'], **T['Clarity2012']}), ('V-+Dehaze+Clarity2012', {**VIG_N, **T['Dehaze'], **T['Clarity2012']})])


def probe_plans_clarity(values=(-60, -30, 30, 100)):
    """VO2: Clarity at other values (VO1 had +60 only), alone and with each vignette; labels 'Clarity2012@v'."""
    out = [('noop', {}), ('V-', VIG_N), ('V+', VIG_P)]
    for v in values:
        t = f'Clarity2012@{v:+d}'; out += [(t, {'Clarity2012': v}), (f'V-+{t}', {**VIG_N, 'Clarity2012': v}), (f'V++{t}', {**VIG_P, 'Clarity2012': v})]
    return out


def probe_jobs(chunk, test_slice, plans=None):
    """Vignette order probe (jpath_batch.order_jobs pattern) on held-out test photos -> JOBS/CHUNK and its manifest.
    Run where the photo cache lives (the burner: JPATH_ON_BURNER=1, LR_STUDY_ROOT=~/lrxm/jpath/study); render with
    lr_locked.sh + run_jobs.py; check with jpath_batch.py check."""
    import jpath_batch as jb
    from common import jpeg_packet
    sel = jb.load_photos(); phs = [p for p in sel['photos'] if p['split'] == 'test'][jb.sl(test_slice)]
    jd = jb.JOBS / chunk; mp = jb.SSD / 'jobs' / f'JP{chunk}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists')
    fetched = jb.pull_befores(phs); jd.mkdir(parents=True, exist_ok=True); man = []
    for ph in phs:
        b = jb.before_jpg(ph)
        for k, (label, attrs) in enumerate((plans or probe_plans)()):
            a = {kk: jb.fmt(kk, float(vv)) for kk, vv in attrs.items()}
            data, _, mode = jpeg_packet(b, jb.packet(a, '')); name = f"JP{chunk}_te_{ph['family'][:8]}_{k:02d}.jpg"; p = jd / name
            if not p.exists(): p.write_bytes(data)
            man.append({'job': name, 'path': str(p), 'family': ph['family'], 'variant': ph['variant'], 'split': 'test', 'tool': label, 'setting': a,
                        'xmp_storage': mode, 'input_sha256': jb.wr.sha(data)})
    mp.write_text(json.dumps({'tag': jb.TAG, 'chunk': chunk, 'kind': 'vignette order probe', 'photos': [p['family'] for p in phs], 'jobs': man}, indent=1))
    for f in fetched: f.unlink(); f.parent.rmdir() if not any(f.parent.iterdir()) else None
    print(f'{len(man)} vignette-probe jobs for {len(phs)} photos -> {mp}')


PROBE_STAGE = {'Dehaze': 'dehaze', 'Clarity2012': 'clarity', 'Shadows2012': 'shadows', 'Highlights2012': 'highlights', 'Contrast2012': 'contrast',
               'Exposure2012': 'exposure', 'Blacks2012': 'blacks', 'Whites2012': 'whites', 'Texture': 'texture'}


def probe_score(chunk, tables_dir, chunks_root=None, out=None):
    """Per photo and combination 'V+T' (T: one tool or Dehaze + Clarity), dE00 at 512 px against Lightroom's combined
    render R_VT of:
      nothing     R_T, Lightroom's render without the vignette (the vignette's effect size)
      last        the table vignette applied to R_T (Lightroom applies the vignette after T)
      first       the frozen operators of T applied to R_V, Lightroom's vignette-only render (vignette before T);
                  first_floor = the same operators on the no-op render against R_T, their own error
      add         Lab(R_T) + Lab(R_V) - Lab(N)
      gain        R_T times the vignette's own linear-light gain on this photo, R_V / N per channel
    plus the corner darkening (mean L* where the mask > 0.5): Lightroom's R_VT - R_T, the tables' last - R_T, and the
    standalone R_V - N. The standalone floor is the tables on N against R_V."""
    import jpath_fit as jf, jpath_fast_fit as ff, jpath_fast_data as fd
    from collections import defaultdict
    jf.CHUNKS = Path(chunks_root or fd.ROOT); man = jf.load_chunk(chunk); V = Vignette(Path(tables_dir) / 'vignette.npz')
    mo = rr.Models(rr_cfg()); ctx = rr.Ctx(mo); by = defaultdict(dict)
    for j in man['jobs']:
        if j['export']: by[j['family']][j['tool']] = j
    lab = lambda u8: ff.lab(u8); de = lambda a, b: ff.de00(a, b); rows = []

    def frozen(names, x, s):
        for n in names:
            st = rr.STAGE[n]
            if st.float_native: x = np.asarray(st.run(x, s, ctx), np.float32)
            else: c = np.clip(x, 0, 1); x = (x + (np.asarray(st.run(c, s, ctx), np.float32) - c)).astype(np.float32)
        return np.clip(x, 0, 1)
    for fam, J in by.items():
        if 'noop' not in J: continue
        N = ff.load(J['noop']['export']); Nl = lab(N); H, W = N.shape[:2]
        for vl, vs in (('V-', VIG_N), ('V+', VIG_P)):
            if vl not in J: continue
            RV = ff.load(J[vl]['export']); m = V.mask(H, W, settings(vs)); corner = m > 0.5
            floor = de(lab(rr.to_u8(V.apply(N / 255.0, vs))), lab(RV))
            for t in [k[len(vl) + 1:] for k in J if k.startswith(vl + '+')]:
                RT, RVT = ff.load(J[t]['export']), ff.load(J[f'{vl}+{t}']['export'])
                if not (N.shape == RV.shape == RT.shape == RVT.shape): continue
                Tl, VTl = lab(RT), lab(RVT); last = V.apply(RT / 255.0, vs); Ll = lab(rr.to_u8(last))
                gain = rr.srgb_enc(np.clip(rr.srgb_dec(RT / 255.0) * (rr.srgb_dec(RV / 255.0) + 1e-4) / (rr.srgb_dec(N / 255.0) + 1e-4), 0, 1))
                tools = [x.split('@')[0] for x in t.split('+')]; s = {k: rr.num(v) for k, v in J[t]['setting'].items()}; s['_jpath'] = True; s['_look'] = None
                names = [st.name for st in rr.STAGES if st.name in {PROBE_STAGE[x] for x in tools}]          # the renderer's stage order
                first = frozen(names, RV / 255.0, s); first_floor = frozen(names, N / 255.0, s)
                r = {'family': fam[:8], 'vig': vl, 'tool': t, 'nothing': de(Tl, VTl), 'last': de(Ll, VTl), 'first': de(lab(rr.to_u8(first)), VTl),
                     'first_floor': de(lab(rr.to_u8(first_floor)), Tl), 'add': de(Tl + lab(RV) - Nl, VTl), 'gain': de(lab(rr.to_u8(gain)), VTl), 'floor': floor,
                     'depth_lr': float((VTl - Tl)[..., 0][corner].mean()), 'depth_last': float((Ll - Tl)[..., 0][corner].mean()),
                     'depth_alone': float((lab(RV) - Nl)[..., 0][corner].mean())}
                rows.append(r); print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    cols = ('nothing', 'last', 'first', 'first_floor', 'add', 'gain', 'floor', 'depth_lr', 'depth_last', 'depth_alone')
    summ = {f'{v}+{t}': {c: round(float(np.median([r[c] for r in rows if r['vig'] == v and r['tool'] == t])), 3) for c in cols}
            for v, t in sorted({(r['vig'], r['tool']) for r in rows})}
    for k, v in summ.items(): print(k, v)
    if out: Path(out).write_text(json.dumps({'chunk': chunk, 'tables': str(tables_dir), 'summary': summ, 'rows': rows}, indent=1))
    return summ, rows


def placed(before):
    """A recipe_renderer.plan wrapper that moves the vignette stage to just before the first of the stages named in
    `before` that the recipe runs (last when none run)."""
    orig = rr.plan
    def plan(recipe, models, *a, **k):
        s, run, pr, w = orig(recipe, models, *a, **k)
        if any(st.name == 'vignette' for st in run):
            v = next(st for st in run if st.name == 'vignette'); run = [st for st in run if st.name != 'vignette']
            idx = [i for i, st in enumerate(run) if st.name in before]; run.insert(idx[0] if idx else len(run), v)
        return s, run, pr, w
    return plan


def probe_scale(chunks, tables_dir, chunks_root=None, scales=(0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0), out=None):
    """Clarity's amplification of the vignette: for every combination 'V-+…' / 'V++…' whose base render has Clarity,
    the tables applied to Lightroom's base render with the amount scaled by each factor, median dE00 over photos against
    Lightroom's combined render; the best factor and the gain it implies, (factor - 1) / (Clarity / 100)."""
    import jpath_fit as jf, jpath_fast_fit as ff, jpath_fast_data as fd
    from collections import defaultdict
    jf.CHUNKS = Path(chunks_root or fd.ROOT); V = Vignette(Path(tables_dir) / 'vignette.npz'); res = defaultdict(lambda: defaultdict(list))
    for chunk in chunks:
        by = defaultdict(dict)
        for j in jf.load_chunk(chunk)['jobs']:
            if j['export']: by[j['family']][j['tool']] = j
        for fam, J in by.items():
            for k, j in J.items():
                if not (k.startswith('V-+') or k.startswith('V++')): continue
                base = k[3:]; cl = rr.num(j['setting'].get('Clarity2012'))
                if not cl or base not in J: continue
                RB, Cl = ff.load(J[base]['export']), ff.lab(ff.load(j['export'])); vs = VIG_N if k.startswith('V-') else VIG_P
                old = 1 + 0.75 * cl / 100; rule = clarity_factor(vs['PostCropVignetteAmount'] / 100, cl / 100)
                for sc in (*scales, ('rule', rule), ('old', old)):
                    tag, sc = sc if isinstance(sc, tuple) else (sc, sc)
                    v2 = {**vs, 'PostCropVignetteAmount': float(np.clip(vs['PostCropVignetteAmount'] * sc, -100, 100))}
                    res[(k[:2], base, cl)][tag].append(ff.de00(ff.lab(rr.to_u8(V.apply(RB / 255.0, v2))), Cl))
    summ = []
    for (vg, base, cl), d in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        med = {sc: round(float(np.median(v)), 3) for sc, v in d.items()}; best = min((k for k in med if not isinstance(k, str)), key=med.get)
        summ.append({'vignette': vg, 'base': base, 'clarity': cl, 'n': len(d[1.0]), 'by_scale': med, 'best_scale': best,
                     'implied_gain': round((best - 1) / (cl / 100), 3), 'rule': med['rule'], 'old_linear_0.75': med['old'], 'none': med[1.0]})
        print(vg, f'{base:22s}', f'Clarity {cl:+5.0f}', 'best x%.1f (%.3f); rule %.3f, old %.3f, none %.3f' % (best, med[best], med['rule'], med['old'], med[1.0]), flush=True)
    if out: Path(out).write_text(json.dumps(summ, indent=1))
    return summ


def dev_compare(root, models_a, models_b, only_vignette=True, out=None, place_b=None):
    """A whole-recipe dev set (DEV / DEV2 layout: selection.json, cases/<variant>/, lightroom/*<pid>.jpg) rendered by
    the fast path with two models folders (e.g. models_v2 = frozen MLP vignette, models_v2_vig1 = tables), scored
    as jpath_fast_eval.dev (512 px, whole_recipe_check.metrics, dE00 mean vs Lightroom and vs the human final)."""
    import jpath_fast as fx, jpath_fast_eval as fe, whole_recipe_check as wr
    from dng_wb import CameraProfile
    from translate import translate
    from xtools_data import open_rgb
    root = Path(root); FA, FB = fx.Fast(fast_dir=models_a), fx.Fast(fast_dir=models_b); rows = []; plan0 = rr.plan
    for r in json.loads((root / 'selection.json').read_text())['pairs']:
        if only_vignette and 'vignette' not in r.get('stages', ['vignette']): continue
        d = root / 'cases' / r['variant']; pid = r['family'][:8] + '_jpeg'; lrp = list((root / 'lightroom').glob(f'*{pid}.jpg'))
        if not lrp: continue
        t = translate((d / 'preview_after_settings.xmp').read_bytes(), (d / 'preview_before_settings.xmp').read_bytes(), CameraProfile(json.loads((d / 'dng_tags.json').read_text())))
        recipe = rr.recipe_from_translation(t); x = fe.before512(d); lr, final = wr.at_scale(open_rgb(str(lrp[0]))), wr.at_scale(open_rgb(str(d / 'preview_after.jpg')))
        row = {'pid': pid, 'vignette': {k[16:]: rr.plan(recipe, FA.models)[0].get(k) for k in KEYS}}
        for nm, F in (('a', FA), ('b', FB)):
            rr.plan = placed(place_b) if (nm == 'b' and place_b) else plan0
            try: y, _ = fx.render(x, recipe, F)
            finally: rr.plan = plan0
            row[f'{nm}_vs_lr'], row[f'{nm}_to_final'] = fe.score_img(y, lr, final)
        rows.append(row); print(json.dumps(row), flush=True)
    d = np.array([r['b_vs_lr'] - r['a_vs_lr'] for r in rows])
    summ = {'root': str(root), 'a': str(models_a), 'b': str(models_b), 'place_b': place_b, 'n': len(rows),
            **{c: {'median': round(float(np.median([r[c] for r in rows])), 3), 'mean': round(float(np.mean([r[c] for r in rows])), 3)} for c in ('a_vs_lr', 'b_vs_lr', 'a_to_final', 'b_to_final')},
            'b_minus_a_vs_lr_mean': round(float(d.mean()), 3), 'b_better': int((d < 0).sum())}
    print(json.dumps(summ, indent=1))
    if out: Path(out).write_text(json.dumps({'summary': summ, 'rows': rows}, indent=1))
    return summ, rows


def rr_cfg():
    import jpath_fast as fx
    return fx.CFG


if __name__ == '__main__':
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ''), sys.argv[2:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if cmd == 'prep': prep(int(opt('--n', 4000)))
    elif cmd == 'fit': fit(json.loads(a[0]), a[1], int(opt('--steps', 2000)), ('train', 'val') if '--all' in a else ('train',))
    elif cmd == 'export': export(a[0], a[1])
    elif cmd == 'probe-jobs': probe_jobs(a[0], opt('--test', '0:8'), probe_plans_clarity if '--clarity' in a else None)
    elif cmd == 'probe-score': probe_score(a[0], a[1], opt('--chunks-root'), opt('--out'))
    elif cmd == 'probe-scale': probe_scale(a[0].split(','), a[1], opt('--chunks-root'), out=opt('--out'))
    elif cmd == 'dev-compare':
        import jpath_fast_vignette as me                  # the module jpath_fast loads (not __main__)
        me.CLARITY_MODE = opt('--clarity-mode', me.CLARITY_MODE); me.CLARITY_GAIN = float(opt('--clarity-gain', me.CLARITY_GAIN))
        me.CLARITY_NEG = '--clarity-pos-only' not in a
        dev_compare(a[0], a[1], a[2], '--all' not in a, opt('--out'), opt('--place-b') and tuple(opt('--place-b').split(',')))
    elif cmd == 'score':
        summ, rows = score(a[0], opt('--split', 'test'), int(opt('--levels', LEVELS)), int(opt('--n', LUT_N)), '--no-frozen' not in a)
        if opt('--out'): Path(opt('--out')).write_text(json.dumps({'summary': summ, 'rows': rows}, indent=1))
    else: sys.exit(__doc__)
