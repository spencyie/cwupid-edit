"""JPEG-path colour tools as parameter-conditioned pointwise operators, learned from Lightroom's raw renders.

Vibrance/Saturation, HSL (hue/saturation/luminance, 24 sliders), colour grading, calibration, black & white mixer,
white-balance shift and post-crop vignette all act on a pixel's colour (and, for the vignette, its position) once the
rest of the render is fixed. For each family a small MLP maps (pixel colour, [position], slider vector) to the change
in display sRGB; it is trained on pairs (Lightroom's raw no-op render -> the same photo rendered with the tool) from
the 64 X-batch training photos (tools_check.py) and never sees a test photo. At render time the MLP is baked into a
33^3 sRGB LUT for the requested sliders (position-free families) and applied to the before JPEG at native size.
Loss = mean per-pixel CIELAB distance, the quantity the score uses. Usage:
  fit_point_ops.py extract            training pixels -> ROOT/point/<family>.npz
  fit_point_ops.py train FAMILY       -> ROOT/point/<family>.pt   (env DEVICE=mps|cpu)
  fit_point_ops.py eval [FAMILY..]    held-out test photos, ours vs Lightroom's JPEG path -> ROOT/point/eval_<family>.json
"""
import hashlib, json, math, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xtools_data import ROOT, XBatch, open_rgb, prep_u8, rel, to_lab

OUT = ROOT / 'point'
COLOURS = ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')
HSL_KEYS = [f'{p}Adjustment{c}' for p in ('Hue', 'Saturation', 'Luminance') for c in COLOURS]
WHEELS = [('SplitToningShadowHue', 'SplitToningShadowSaturation'), ('ColorGradeMidtoneHue', 'ColorGradeMidtoneSat'),
          ('SplitToningHighlightHue', 'SplitToningHighlightSaturation'), ('ColorGradeGlobalHue', 'ColorGradeGlobalSat')]
CALIB = ['ShadowTint', 'RedHue', 'RedSaturation', 'GreenHue', 'GreenSaturation', 'BlueHue', 'BlueSaturation']
MIXER = [f'GrayMixer{c}' for c in COLOURS]
VIGN = ['PostCropVignetteAmount', 'PostCropVignetteMidpoint', 'PostCropVignetteFeather', 'PostCropVignetteRoundness', 'PostCropVignetteHighlightContrast']
# training label -> family; test labels map onto the same family's slider vector
FAMILY = {'vibsat': 'vibsat', 'vibrance': 'vibsat', 'saturation': 'vibsat', 'hsl': 'hsl', 'hsl_hue': 'hsl', 'hsl_saturation': 'hsl',
          'hsl_luminance': 'hsl', 'grade': 'grade', 'calib': 'calib', 'bw': 'bw', 'wb': 'wb', 'vignette': 'vignette'}
POSITIONAL = {'vignette'}
# WB is scored against a zero-shift render (Custom at the computed as-shot white / at D50 on the JPEG path, X2
# controls), so the as-shot computation's own few-kelvin error is not counted as the tool's effect.
BASE_TOOL = {'wb': 'wb_base'}
TRAIN_W = 768
N_PER_RENDER = 8000


def g(s, k, d=0.0):
    v = s.get(k, d); return d if v is None else float(v)


def params(family, s):
    if family == 'vibsat': return [g(s, 'Vibrance') / 100, g(s, 'Saturation') / 100]
    if family == 'hsl': return [g(s, k) / 100 for k in HSL_KEYS]
    if family == 'grade':
        v = []
        for hk, sk in WHEELS:
            h, sat = math.radians(g(s, hk)), g(s, sk) / 100; v += [sat * math.cos(h), sat * math.sin(h)]
        v += [g(s, k) / 100 for k in ('ColorGradeShadowLum', 'ColorGradeMidtoneLum', 'ColorGradeHighlightLum', 'ColorGradeGlobalLum')]
        return v + [g(s, 'SplitToningBalance') / 100, g(s, 'ColorGradeBlending', 50) / 100]
    if family == 'calib': return [g(s, k) / 100 for k in CALIB]
    if family == 'bw': return [g(s, k) / 100 for k in MIXER]
    if family == 'wb': return [g(s, 'dmired') / 50, g(s, 'dtint') / 25]
    if family == 'vignette': return [g(s, k) / 100 for k in VIGN]
    raise KeyError(family)


def positions(h, w):
    """Frame-normalised coordinates: u, v in [-1, 1] and log aspect."""
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (u + 0.5) / w * 2 - 1; v = (v + 0.5) / h * 2 - 1
    return np.stack([u, v, np.full_like(u, math.log(w / h))], -1)


def resize_w(im, w):
    return im.resize((w, round(w * im.height / im.width)), Image.LANCZOS)


# ---------------- extraction ----------------
def extract():
    X = XBatch(os.environ.get('XTOOLS_MIRROR')); OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0); data = {}
    for b, a in X.train:
        rs = [j for j in X.renders(a, 'R') if j['tool'] in FAMILY]
        if not rs: continue
        n_noop = np.asarray(resize_w(open_rgb(X.noop(b, a, 'raw')), TRAIN_W)); H, W = n_noop.shape[:2]; pos = positions(H, W).reshape(-1, 3)
        bases = {j['tool']: np.asarray(resize_w(open_rgb(X.out(j)), TRAIN_W)) for j in X.renders(a, 'R') if j['tool'] in BASE_TOOL.values()}
        for j in rs:
            fam = FAMILY[j['tool']]; o = np.asarray(resize_w(open_rgb(X.out(j)), TRAIN_W))
            n0 = bases.get(BASE_TOOL.get(fam), n_noop) if fam in BASE_TOOL else n_noop
            if fam in BASE_TOOL and BASE_TOOL[fam] not in bases: continue
            if o.shape != n0.shape: continue
            sel = rng.choice(H * W, N_PER_RENDER, replace=False)
            d = data.setdefault(fam, {'x': [], 'y': [], 'p': [], 'pos': [], 'photo': []})
            d['x'].append(n0.reshape(-1, 3)[sel]); d['y'].append(o.reshape(-1, 3)[sel]); d['pos'].append(pos[sel])
            d['p'].append(np.tile(np.float32(params(fam, j['setting'])), (len(sel), 1))); d['photo'].append(np.full(len(sel), X.train.index((b, a))))
        print(a[:8], {k: len(v['x']) for k, v in data.items()}, flush=True)
    for fam, d in data.items():
        np.savez_compressed(OUT / f'{fam}.npz', **{k: np.concatenate(v) for k, v in d.items()})


# ---------------- model ----------------
def torch_lab(rgb):
    """sRGB in [0,1] -> CIELAB (D65), as skimage.color.rgb2lab."""
    import torch
    lin = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055).clamp(min=0) ** 2.4, rgb / 12.92)
    M = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]], device=rgb.device)
    xyz = lin @ M.T / torch.tensor([0.95047, 1.0, 1.08883], device=rgb.device)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-9) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


_PRIOR = []


def prior():
    """Chart prior (chart_prior.py) when the XC chart renders exist and USE_PRIOR is not 0; else None."""
    if not _PRIOR:
        pr = None
        if os.environ.get('USE_PRIOR', '1') != '0' and (ROOT / 'charts.npz').exists():
            import charts
            from chart_prior import ChartPrior
            pr = ChartPrior(charts.luts())
        _PRIOR.append(pr)
    return _PRIOR[0]


def prior_out(fam, setting, rgb01):
    """Lightroom's JPEG-path colour map from the charts applied to float sRGB (N, 3); identity without a prior."""
    pr = prior()
    if pr is None or fam in POSITIONAL: return rgb01
    from chart_prior import apply_delta
    return np.clip(rgb01 + apply_delta(rgb01, pr.delta(fam, setting)), 0, 1)


def split_params(fam, p):
    """Slider vector -> (phi: features the change is linear in, cond: shape inputs the basis functions see).
    Every phi term is 0 at the default slider, so the operator is exactly the identity there; |x| x terms let the
    response bend with the slider. Grading's balance/blending and the vignette's midpoint/feather/roundness/highlight
    priority change where an effect lands rather than its size, so they condition the basis instead."""
    import torch
    sq = lambda x: x * x.abs()
    if fam == 'vibsat':
        V, S = p[:, :1], p[:, 1:2]; pos, neg = (lambda x: x.clamp(min=0)), (lambda x: x.clamp(max=0))
        # desaturation is linear toward grey; only the boosting side bends
        return torch.cat([pos(V), neg(V), pos(V) ** 2, pos(S), neg(S), pos(S) ** 2, V * S], 1), p[:, :0]
    if fam in ('hsl', 'calib'): return torch.cat([p, sq(p)], 1), p[:, :0]
    if fam == 'bw': return torch.cat([torch.ones_like(p[:, :1]), p, sq(p)], 1), p[:, :0]
    if fam == 'grade':
        w = p[:, :12]; return torch.cat([w, sq(w)], 1), p[:, 12:]
    if fam == 'wb':
        m, t = p[:, :1], p[:, 1:2]; return torch.cat([m, sq(m), t, sq(t), m * t], 1), p[:, :0]
    if fam == 'vignette':
        A = p[:, :1]; Ap, An = A.clamp(min=0), A.clamp(max=0); return torch.cat([Ap, An, Ap ** 2, An ** 2], 1), p[:, 1:]
    raise KeyError(fam)


N_PHI_COND = {'vibsat': (7, 0), 'hsl': (48, 0), 'calib': (14, 0), 'bw': (17, 0), 'grade': (24, 2), 'wb': (5, 0), 'vignette': (4, 4)}


def make_model(fam, hidden=192, depth=3):
    """Change in display sRGB = sum_k phi_k(sliders) * B_k(colour[, position, shape sliders]), B from a small MLP."""
    import torch
    import torch.nn as nn
    n_phi, n_cond = N_PHI_COND[fam]; npos = n_pos(fam)

    class PointOp(nn.Module):
        def __init__(self):
            super().__init__()
            n_in = 3 + 3 + 3 + 3 + n_cond + npos
            layers, d = [], n_in
            for _ in range(depth): layers += [nn.Linear(d, hidden), nn.SiLU()]; d = hidden
            self.body = nn.Sequential(*layers); self.head = nn.Linear(d, 3 * n_phi)
            nn.init.normal_(self.head.weight, std=1e-3); nn.init.zeros_(self.head.bias)

        def forward(self, rgb, p, pos=None, base=None):
            """base = the chart prior's output for these pixels (rgb itself without a prior); the network adds a
            slider-linear correction on top of it."""
            base = rgb if base is None else base
            phi, cond = split_params(fam, p)
            lab = torch_lab(rgb); c = torch.sqrt(lab[:, 1:2] ** 2 + lab[:, 2:3] ** 2 + 1e-6)
            feats = [rgb, lab / torch.tensor([100.0, 80.0, 80.0], device=rgb.device), lab[:, 1:2] / c * (c / (c + 4)), lab[:, 2:3] / c * (c / (c + 4)), c / 80, (base - rgb) * 5, cond]
            if pos is not None: feats += [pos, (pos[:, :2] ** 2).sum(1, keepdim=True)]
            B = self.head(self.body(torch.cat(feats, 1))).view(-1, n_phi, 3)
            return (base + (phi[:, :, None] * B).sum(1)).clamp(0, 1)
    return PointOp()


def n_pos(fam): return 4 if fam in POSITIONAL else 0


def train(fam):
    import torch
    dev = os.environ.get('DEVICE', 'cpu'); torch.manual_seed(0)
    z = np.load(OUT / f'{fam}.npz'); photos = np.unique(z['photo'])
    rng = np.random.default_rng(1); val_photos = set(rng.choice(photos, max(4, len(photos) // 8), replace=False).tolist())
    isval = np.isin(z['photo'], list(val_photos))
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    x, y, p = T(z['x'] / 255.0).float(), T(z['y'] / 255.0).float(), T(z['p']).float()
    pos = T(z['pos']).float() if fam in POSITIONAL else None
    from chart_prior import setting_from_params
    pr_np = z['x'] / 255.0
    if prior() is not None and fam not in POSITIONAL:
        keys, inv = np.unique(np.round(z['p'], 5), axis=0, return_inverse=True)
        for g, row in enumerate(keys):
            m = inv.ravel() == g; pr_np[m] = prior_out(fam, setting_from_params(fam, row), pr_np[m])
    base_t = T(pr_np).float()
    tr, va = np.where(~isval)[0], np.where(isval)[0]
    model = make_model(fam).to(dev)
    steps = int(os.environ.get('STEPS', '12000')); bs = 8192
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05)
    def loss_on(idx, reduce=True):
        idx = torch.as_tensor(idx, device=dev)
        out = model(x[idx], p[idx], None if pos is None else pos[idx], base_t[idx])
        d = torch.linalg.norm(torch_lab(out) - torch_lab(y[idx]), dim=1)
        return d.mean() if reduce else d
    # validation = median over held-out renders of the per-render mean error (one extreme render must not decide)
    render_id = np.unique(np.stack([z['photo'], np.round(z['p'] * 1000).astype(int).sum(1)], 1), axis=0, return_inverse=True)[1].ravel()
    va_groups = [va[render_id[va] == g] for g in np.unique(render_id[va])]
    best, log = 1e9, []
    model.eval()
    with torch.no_grad():         # step 0 = the chart prior alone (residual head starts near zero)
        v0 = float(np.median([loss_on(gi).item() for gi in va_groups]))
    log.append({'step': 0, 'val': round(v0, 3)}); print(fam, log[-1], flush=True); best = v0
    torch.save({'state': model.state_dict(), 'family': fam, 'step': 0}, OUT / f'{fam}.pt')
    for step in range(steps):
        model.train(); l = loss_on(rng.choice(tr, bs)); opt.zero_grad(); l.backward(); opt.step(); sched.step()
        if step % 1000 == 999 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                vl = float(np.median([loss_on(gi).item() for gi in va_groups]))
                base = float(np.median([torch.linalg.norm(torch_lab(x[torch.as_tensor(gi)]) - torch_lab(y[torch.as_tensor(gi)]), dim=1).mean().item() for gi in va_groups]))
            log.append({'step': step + 1, 'train': round(l.item(), 3), 'val': round(vl, 3), 'val_identity': round(base, 3)}); print(fam, log[-1], flush=True)
            if vl < best: best = vl; torch.save({'state': model.state_dict(), 'family': fam, 'step': step + 1}, OUT / f'{fam}.pt')
    (OUT / f'{fam}_train_log.json').write_text(json.dumps({'val_photos': sorted(int(v) for v in val_photos), 'log': log}, indent=1))


# ---------------- application ----------------
_MODELS = {}


def load_model(fam):
    import torch
    if fam not in _MODELS:
        ck = torch.load(OUT / f'{fam}.pt', map_location='cpu'); m = make_model(fam); m.load_state_dict(ck['state']); m.eval(); _MODELS[fam] = m
    return _MODELS[fam]


def bake_lut(fam, setting, n=33, prior_only=False):
    """The operator for one setting as an n^3 sRGB LUT: chart prior + learned correction (or the prior alone)."""
    import torch
    g_ = np.linspace(0, 1, n, dtype=np.float32); grid = np.stack(np.meshgrid(g_, g_, g_, indexing='ij'), -1).reshape(-1, 3)
    base = np.float32(prior_out(fam, setting, grid.astype(np.float64)))
    if prior_only: return base.reshape(n, n, n, 3)
    p = np.tile(np.float32(params(fam, setting)), (len(grid), 1))
    with torch.no_grad(): out = load_model(fam)(torch.tensor(grid), torch.tensor(p), None, torch.tensor(base)).numpy()
    return out.reshape(n, n, n, 3)


def apply_lut(u8, lut):
    """Trilinear lookup of uint8 RGB in an n^3 LUT indexed [r, g, b]."""
    n = lut.shape[0]; f = u8.reshape(-1, 3).astype(np.float32) / 255 * (n - 1)
    i0 = np.clip(np.floor(f).astype(int), 0, n - 2); t = f - i0; out = np.zeros_like(f)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (t[:, 0] if dr else 1 - t[:, 0]) * (t[:, 1] if dg else 1 - t[:, 1]) * (t[:, 2] if db else 1 - t[:, 2])
                out += w[:, None] * lut[i0[:, 0] + dr, i0[:, 1] + dg, i0[:, 2] + db]
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8).reshape(u8.shape)


def render(fam, setting, before_u8, prior_only=False):
    """Our JPEG-path operator on a uint8 sRGB image (any size)."""
    if fam not in POSITIONAL: return apply_lut(before_u8, bake_lut(fam, setting, prior_only=prior_only))
    import torch
    H, W = before_u8.shape[:2]; m = load_model(fam); out = np.empty((H * W, 3), np.float32)
    x = before_u8.reshape(-1, 3).astype(np.float32) / 255; pos = positions(H, W).reshape(-1, 3)
    p = np.float32(params(fam, setting))
    with torch.no_grad():
        for i in range(0, H * W, 262144):
            xs = torch.tensor(x[i:i + 262144]); out[i:i + 262144] = m(xs, torch.tensor(np.tile(p, (len(xs), 1))), torch.tensor(pos[i:i + 262144])).numpy()
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8).reshape(H, W, 3)


def evaluate(fams):
    X = XBatch(os.environ.get('XTOOLS_MIRROR')); res = {}
    for b, a in X.test:
        rn, jn = X.noop(b, a, 'raw'), X.noop(b, a, 'jpg'); size = Image.open(rn).size
        RN0 = to_lab(prep_u8(open_rgb(rn), size, 'tone')); JN0 = to_lab(prep_u8(open_rgb(jn), size, 'tone'))
        cb = {(j['tool'], j['domain']): to_lab(prep_u8(open_rgb(X.out(j)), size, 'tone')) for j in X.renders(a, 'T') if j['tool'] in BASE_TOOL.values()}
        bim = open_rgb(X.before(b, a)); bim = bim.resize(size, Image.LANCZOS) if bim.size != size else bim
        BF = to_lab(prep_u8(bim, size, 'tone')); b768 = np.asarray(resize_w(bim, TRAIN_W)); bnat = np.asarray(bim)
        pairs = {}
        for j in X.renders(a, 'T'): pairs.setdefault(j['job'].rsplit('_', 1)[0], {})[j['domain']] = j
        for k, d in sorted(pairs.items()):
            if 'raw' not in d or 'jpg' not in d or FAMILY.get(d['raw']['tool']) not in fams: continue
            j = d['raw']; fam = FAMILY[j['tool']]
            if fam in BASE_TOOL and (BASE_TOOL[fam], 'raw') not in cb: continue
            RN = cb.get((BASE_TOOL.get(fam), 'raw'), RN0); JN = cb.get((BASE_TOOL.get(fam), 'jpg'), JN0)
            Er = to_lab(prep_u8(open_rgb(X.out(j)), size, 'tone')) - RN; Ej = to_lab(prep_u8(open_rgb(X.out(d['jpg'])), size, 'tone')) - JN
            ours = render(fam, j['setting'], b768 if fam in POSITIONAL else bnat)
            Eo = to_lab(prep_u8(Image.fromarray(ours), size, 'tone')) - BF
            Ep = (to_lab(prep_u8(Image.fromarray(render(fam, j['setting'], bnat, prior_only=True)), size, 'tone')) - BF
                  if prior() is not None and fam not in POSITIONAL else None)
            row = {'asset': a[:8], 'batch': b, 'tool': j['tool'], 'setting': {kk: v for kk, v in j['setting'].items() if kk != 'curves'},
                   'effect_dE': round(float(np.linalg.norm(Er, axis=-1).mean()), 3), 'ours': round(rel(Eo, Er), 4), 'lightroom_jpeg_path': round(rel(Ej, Er), 4),
                   'chart_prior_only': None if Ep is None else round(rel(Ep, Er), 4)}
            res.setdefault(fam, []).append(row); print(row['tool'], row['asset'], row['effect_dE'], row['ours'], row['lightroom_jpeg_path'], flush=True)
    for fam, rows in res.items(): (OUT / f'eval_{fam}.json').write_text(json.dumps(rows, indent=1))
    return res


# ---------------- image-conditioned colour operators (XM batch; REPORT §24 addendum) ----------------
# Vibrance/Saturation, HSL, grading and calibration, refitted on the XM photos (tools_check.more_colour: 310 T3/T4
# photos) with an optional global colour descriptor of the input image as an extra input of the basis network. On the
# X training photos Lightroom's raw path acts almost pointwise within a photo, but its map differs between photos: a
# kNN map fitted to one render's own pixels (cross-fitted on block halves) cuts the §24 model's error by about a third
# to a half, while a per-render gain does nothing and a 3x3 map of the effect only helps grading/calibration
# (diagnostic in the REPORT addendum). Outputs go to ROOT/point2; the §24 models in ROOT/point stay as published.
# Variants: 'base' = the §24 network on the new data; 'z' = + descriptor. The variant per family and its checkpoint are
# checkpoint selection uses sampled raw-no-op pixels on validation photos (1 in 8 duplicate clusters);
# final variant selection uses only aligned validation before JPEGs, scored at 384 px exactly like the test.
#   fit_point_ops.py extract2 | train2 FAMILY VARIANT | validate2 FAMILY.. | eval2 FAMILY..
OUT2 = Path(os.environ.get('XTOOLS_POINT2', ROOT / 'point2'))
COLOUR_FAMS = ('vibsat', 'hsl', 'grade', 'calib')
VARIANTS = ('base', 'z')
N_DESC = 31


def descriptor(u8):
    """Global colour statistics of a uint8 sRGB image at the 384-px scoring scale (31 numbers): Lab means and spreads,
    L* histogram (8), chroma histogram (5), chroma-weighted hue-sector histogram (8), mean chroma per L* third (3),
    fraction of clipped pixels."""
    lab = to_lab(u8).reshape(-1, 3); L, A, B = lab.T; C = np.hypot(A, B); n = len(L)
    f = [L.mean() / 100, A.mean() / 20, B.mean() / 20, L.std() / 30, A.std() / 10, B.std() / 10]
    f += list(np.histogram(L, bins=8, range=(0, 100))[0] / n)
    f += list(np.histogram(C, bins=[0, 5, 10, 20, 40, 1e9])[0] / n)
    m = C > 5; sec = np.floor((np.arctan2(B, A) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    f += list(np.bincount(sec[m], weights=C[m], minlength=8) / n / 10)
    for lo, hi in ((0, 100 / 3), (100 / 3, 200 / 3), (200 / 3, 101)):
        s = (L >= lo) & (L < hi); f.append(C[s].mean() / 20 if s.any() else 0.0)
    u = np.asarray(u8).reshape(-1, 3); f.append(((u <= 2) | (u >= 253)).any(1).mean())
    return np.float32(f)


_CL = []


def val_photo(b, a):
    """1 in 8 duplicate clusters (tone_net_dup_clusters.json) validates, so no validation photo has a near-duplicate
    among the training photos."""
    import hashlib
    if not _CL: _CL.append(json.loads(Path(__file__).with_name('tone_net_dup_clusters.json').read_text())['cluster'])
    key = f'{b}_{a[:8]}'; cid = _CL[0].get(key, key)
    return int(hashlib.sha256(str(cid).encode()).hexdigest()[:8], 16) % 8 == 0


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False)); tmp.replace(path)


def check_colour_split(X):
    """REPORT §24 addendum: protect test assets and known near-duplicate clusters before fit/selection."""
    clusters = json.loads(Path(__file__).with_name('tone_net_dup_clusters.json').read_text())['cluster']
    def cid(b, a):
        key = f"{'T' if b == 'O' else b}_{a[:8]}"
        if key not in clusters: raise ValueError(f'Unknown duplicate cluster: {key}')
        return clusters[key]
    train = X.train + X.train_more
    if len(set(train)) != len(train): raise ValueError('Duplicate training photo entries')
    if {a for _, a in train} & {a for _, a in X.test}: raise ValueError('Test asset entered training')
    if {cid(*x) for x in train} & {cid(*x) for x in X.test}: raise ValueError('Test cluster entered training')
    fit = {cid(b, a) for b, a in train if not val_photo(b, a)}
    val = {cid(b, a) for b, a in train if val_photo(b, a)}
    if fit & val: raise ValueError('Validation cluster entered fitting')
    return {'training_photos': len(train), 'test_photos': len(X.test), 'fit_clusters': len(fit), 'validation_clusters': len(val)}


def aligned(before_im, noop_im):
    """tools_check.aligned on decoded images: aspect within 2% and 32x32 grey thumbnail corr > 0.97."""
    a, b = before_im.convert('L'), noop_im.convert('L')
    if abs(a.width / a.height - b.width / b.height) > 0.02 * b.width / b.height: return False
    x, y = (np.asarray(im.resize((32, 32), Image.BILINEAR), float).ravel() for im in (a, b))
    return float(np.corrcoef(x, y)[0, 1]) > 0.97


def extract2():
    X = XBatch(os.environ.get('XTOOLS_MIRROR')); check_colour_split(X)
    expected = [j['job'] for j in X.man['jobs'] if j['job'].startswith('XM_')]
    missing = sorted(set(expected) - set(X.rec))
    if missing and os.environ.get('XM_ALLOW_PARTIAL') != '1':
        raise ValueError(f'XM is incomplete: {len(missing)}/{len(expected)} missing; partial data is smoke-only')
    if prior() is None: raise ValueError('XM requires the frozen XC chart prior')
    OUT2.mkdir(parents=True, exist_ok=True)
    if (OUT2 / 'choice.json').exists(): raise ValueError('Selection is frozen in this output directory')
    rng = np.random.default_rng(0); photos = X.train + X.train_more
    data = {f: {'x': [], 'y': [], 'base': [], 'rid': []} for f in COLOUR_FAMS}; meta = {f: [] for f in COLOUR_FAMS}; Z, info = [], []
    for pi, (b, a) in enumerate(photos):
        rs = [j for j in X.renders(a, 'R') if FAMILY.get(j['tool']) in COLOUR_FAMS]
        nim = open_rgb(X.noop(b, a, 'raw')); size = nim.size; n_noop = np.asarray(resize_w(nim, TRAIN_W)); H, W = n_noop.shape[:2]
        z_noop = descriptor(prep_u8(nim, size, 'tone'))
        try:
            bim = open_rgb(X.before(b, a)); z_bef = descriptor(prep_u8(bim, size, 'tone')); al = aligned(bim, nim)
        except OSError:
            z_bef, al = z_noop, False
        Z.append(np.stack([z_noop, z_bef])); info.append({'batch': b, 'asset': a, 'val': val_photo(b, a), 'before_aligned': al})
        for j in rs:
            fam = FAMILY[j['tool']]; oim = open_rgb(X.out(j)); o = np.asarray(resize_w(oim, TRAIN_W))
            if o.shape != n_noop.shape: continue
            sel = rng.choice(H * W, N_PER_RENDER, replace=False); x = n_noop.reshape(-1, 3)[sel]
            eff = float(np.linalg.norm(to_lab(prep_u8(oim, size, 'tone')) - to_lab(prep_u8(nim, size, 'tone')), axis=-1).mean())
            d = data[fam]; d['x'].append(x); d['y'].append(o.reshape(-1, 3)[sel])
            d['base'].append(np.float16(prior_out(fam, j['setting'], x / 255.0))); d['rid'].append(np.full(len(sel), len(meta[fam]), np.int32))
            meta[fam].append({'photo': pi, 'job': j['job'], 'setting': j['setting'], 'p': params(fam, j['setting']), 'effect384': round(eff, 3)})
        print(pi, a[:8], {f: len(v) for f, v in meta.items()}, flush=True)
    np.save(OUT2 / 'z.npy', np.stack(Z)); (OUT2 / 'photos.json').write_text(json.dumps(info, indent=1))
    for fam in COLOUR_FAMS:
        np.savez(OUT2 / f'{fam}.npz', **{k: np.concatenate(v) for k, v in data[fam].items()})
        (OUT2 / f'{fam}_renders.json').write_text(json.dumps(meta[fam]))
    atomic_json(OUT2 / 'extraction.json', {'status': 'partial_smoke' if missing else 'complete',
        'xm_expected': len(expected), 'xm_completed': len(expected) - len(missing),
        'manifest_sha256': hashlib.sha256(json.dumps(X.man, sort_keys=True).encode()).hexdigest(),
        'chart_sha256': file_sha256(ROOT / 'charts.npz'), 'split': check_colour_split(X),
        'files': {p.name: file_sha256(p) for p in sorted(OUT2.iterdir()) if p.suffix in ('.npz', '.npy') or p.name.endswith('_renders.json') or p.name == 'photos.json'}})


def make_model2(fam, use_z, hidden=192, depth=3, zdim=16):
    """make_model's network with, for use_z, an encoded image descriptor among the basis network's inputs."""
    import torch
    import torch.nn as nn
    n_phi, n_cond = N_PHI_COND[fam]

    class PointOpZ(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_z = use_z
            self.zenc = nn.Sequential(nn.Linear(N_DESC, 64), nn.SiLU(), nn.Linear(64, zdim)) if use_z else None
            layers, d = [], 12 + n_cond + (zdim if use_z else 0)
            for _ in range(depth): layers += [nn.Linear(d, hidden), nn.SiLU()]; d = hidden
            self.body = nn.Sequential(*layers); self.head = nn.Linear(d, 3 * n_phi)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
            self.register_buffer('zm', torch.zeros(N_DESC)); self.register_buffer('zs', torch.ones(N_DESC))

        def forward(self, rgb, p, z=None, base=None):
            base = rgb if base is None else base
            phi, cond = split_params(fam, p)
            lab = torch_lab(rgb); c = torch.sqrt(lab[:, 1:2] ** 2 + lab[:, 2:3] ** 2 + 1e-6)
            feats = [rgb, lab / torch.tensor([100.0, 80.0, 80.0]), lab[:, 1:2] / c * (c / (c + 4)), lab[:, 2:3] / c * (c / (c + 4)), c / 80, (base - rgb) * 5, cond]
            if self.use_z: feats.append(self.zenc((z - self.zm) / self.zs))
            B = self.head(self.body(torch.cat(feats, 1))).view(-1, n_phi, 3)
            return (base + (phi[:, :, None] * B).sum(1)).clamp(0, 1)
    return PointOpZ()


def train2(fam, variant):
    """Loss = per-pixel Lab error of the effect, divided per render by max(its mean effect, 1 dE) (LOSS=rel, default:
    the score is relative per render) or not (LOSS=lab). Descriptor augmentation: the before JPEG's or the no-op's
    descriptor at random (the test sees the before JPEG's) plus Gaussian noise (ZNOISE, normalised units). Checkpoint =
    lowest median per-render rel on the validation photos' sampled pixels (effect >= 0.5 dE at 384 px); step 0 = the
    chart prior alone."""
    import torch
    torch.manual_seed(0); torch.set_num_threads(int(os.environ.get('THREADS', '6'))); rng = np.random.default_rng(1)
    if fam not in COLOUR_FAMS or variant not in VARIANTS: raise ValueError((fam, variant))
    if (OUT2 / 'choice.json').exists(): raise ValueError('Selection is frozen in this output directory')
    receipt = json.loads((OUT2 / 'extraction.json').read_text())
    if receipt['status'] != 'complete' and os.environ.get('XM_ALLOW_PARTIAL') != '1': raise ValueError('Partial extraction is smoke-only')
    for name in (f'{fam}.npz', f'{fam}_renders.json', 'photos.json', 'z.npy'):
        if file_sha256(OUT2 / name) != receipt['files'][name]: raise ValueError(f'Changed extraction: {name}')
    if file_sha256(ROOT / 'charts.npz') != receipt['chart_sha256']: raise ValueError('Changed chart prior')
    use_z = variant == 'z'; loss_kind = os.environ.get('LOSS', 'rel'); znoise = float(os.environ.get('ZNOISE', '0.1'))
    if loss_kind not in ('rel', 'lab'): raise ValueError(loss_kind)
    d = np.load(OUT2 / f'{fam}.npz'); R = json.loads((OUT2 / f'{fam}_renders.json').read_text())
    info = json.loads((OUT2 / 'photos.json').read_text()); Zall = np.load(OUT2 / 'z.npy')
    rphoto = np.array([r['photo'] for r in R]); rp = torch.tensor(np.float32([r['p'] for r in R]))
    isval = np.array([info[ph]['val'] for ph in rphoto]); eff384 = np.array([r['effect384'] for r in R])
    ztr = Zall[[i for i, ph in enumerate(info) if not ph['val']]].reshape(-1, N_DESC)
    zm, zs = torch.tensor(ztr.mean(0)), torch.tensor(ztr.std(0) + 1e-2)
    Zt = torch.tensor(Zall); rph_t = torch.tensor(rphoto)
    rid_np = d['rid'].astype(np.int64); rid = torch.tensor(rid_np); x = torch.tensor(d['x'] / np.float32(255))
    base = torch.tensor(d['base'].astype(np.float32)); y_u8 = d['y']; CH = 1 << 20
    with torch.no_grad():
        lx = torch.cat([torch_lab(x[i:i + CH]) for i in range(0, len(x), CH)])
        Et = torch.cat([torch_lab(torch.tensor(y_u8[i:i + CH] / np.float32(255))) for i in range(0, len(x), CH)]) - lx
    del d, y_u8
    n_r = len(R); cnt = np.bincount(rid_np, minlength=n_r); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    assert (np.diff(rid_np) >= 0).all()                     # extract2 writes each render's pixels as one block
    eff_r = torch.zeros(n_r).index_add_(0, rid, Et.norm(dim=1)) / torch.tensor(cnt).clamp(min=1)
    wr = 1 / eff_r.clamp(min=1.0) if loss_kind == 'rel' else torch.ones(n_r)
    tr = torch.where(torch.tensor(~isval)[rid])[0]
    va_r = [g for g in np.where(isval & (eff384 >= 0.5))[0]]; va_idx = [torch.arange(start[g], start[g] + cnt[g]) for g in va_r]
    if not len(tr) or not va_idx: raise ValueError('Need nonempty fit and validation renders')
    model = make_model2(fam, use_z); model.zm.copy_(zm); model.zs.copy_(zs)
    steps = int(os.environ.get('STEPS', '20000')); bs = 8192
    if steps < 10: raise ValueError('OneCycle requires at least 10 steps')
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05)

    def predict(idx, train_z=False):
        r = rid[idx]; z = None
        if use_z:
            which = torch.randint(0, 2, (len(idx),)) if train_z else torch.ones(len(idx), dtype=torch.long)
            z = Zt[rph_t[r], which]
            if train_z and znoise: z = z + znoise * zs * torch.randn_like(z)
        out = model(x[idx], rp[r], z, base[idx])
        return torch_lab(out) - lx[idx]

    def val():
        model.eval()
        with torch.no_grad():
            v = [float((predict(i) - Et[i]).norm(dim=1).mean() / Et[i].norm(dim=1).mean()) for i in va_idx]
        model.train()
        if not np.isfinite(v).all(): raise FloatingPointError('Nonfinite validation score')
        return float(np.median(v))
    tag = f'{fam}_{variant}'; v0 = val(); best, log = v0, [{'step': 0, 'val_rel': round(v0, 4)}]; print(tag, log[-1], flush=True)
    torch.save({'state': model.state_dict(), 'family': fam, 'variant': variant, 'step': 0}, OUT2 / f'{tag}.pt')
    for step in range(steps):
        idx = tr[torch.randint(0, len(tr), (bs,))]
        l = ((predict(idx, True) - Et[idx]).norm(dim=1) * wr[rid[idx]]).mean()
        if not torch.isfinite(l): raise FloatingPointError(f'{tag} nonfinite loss at step {step}')
        opt.zero_grad(); l.backward(); opt.step(); sched.step()
        if step % 1000 == 999 or step == steps - 1:
            vl = val(); log.append({'step': step + 1, 'train': round(l.item(), 4), 'val_rel': round(vl, 4)}); print(tag, log[-1], flush=True)
            if vl < best: best = vl; torch.save({'state': model.state_dict(), 'family': fam, 'variant': variant, 'step': step + 1}, OUT2 / f'{tag}.pt')
    (OUT2 / f'{tag}_train_log.json').write_text(json.dumps({'loss': loss_kind, 'znoise': znoise, 'steps': steps, 'seed': 0,
                                                             'checkpoint_selection': 'median sampled raw-no-op validation relative Lab effect error',
                                                             'extraction_sha256': file_sha256(OUT2 / 'extraction.json'), 'n_val_renders': len(va_r),
                                                             'n_train_renders': int((~isval).sum()), 'log': log}, indent=1))


_MODELS2 = {}


def load_model2(fam, variant):
    import torch
    if (fam, variant) not in _MODELS2:
        ck = torch.load(OUT2 / f'{fam}_{variant}.pt', map_location='cpu'); m = make_model2(fam, variant == 'z')
        m.load_state_dict(ck['state']); m.eval(); _MODELS2[(fam, variant)] = m
    return _MODELS2[(fam, variant)]


def bake_lut2(fam, variant, setting, z=None, n=33):
    """One setting (and, for 'z', one image's descriptor) as an n^3 sRGB LUT: chart prior + learned correction."""
    import torch
    g_ = np.linspace(0, 1, n, dtype=np.float32); grid = np.stack(np.meshgrid(g_, g_, g_, indexing='ij'), -1).reshape(-1, 3)
    base = np.float32(prior_out(fam, setting, grid.astype(np.float64)))
    p = np.tile(np.float32(params(fam, setting)), (len(grid), 1))
    zt = torch.tensor(np.tile(np.float32(z), (len(grid), 1))) if variant == 'z' else None
    with torch.no_grad(): out = load_model2(fam, variant)(torch.tensor(grid), torch.tensor(p), zt, torch.tensor(base)).numpy()
    return out.reshape(n, n, n, 3)


def render2(fam, variant, setting, before_u8, z=None):
    """The XM operator on a uint8 sRGB image; z = descriptor(before at the 384-px scoring scale) for 'z'."""
    if variant == 'prior': return apply_lut(before_u8, bake_lut(fam, setting, prior_only=True))
    return apply_lut(before_u8, bake_lut2(fam, variant, setting, z))


def _score_photo(X, b, a, items, variants):
    """Rows for one photo: items = [(fam, setting, raw render path, jpg render path or None)], scored as evaluate()."""
    rn = X.noop(b, a, 'raw'); nim = open_rgb(rn); size = nim.size; RN = to_lab(prep_u8(nim, size, 'tone'))
    bim = open_rgb(X.before(b, a)); bim = bim.resize(size, Image.LANCZOS) if bim.size != size else bim
    bt = prep_u8(bim, size, 'tone'); BF = to_lab(bt); z = descriptor(bt); bnat = np.asarray(bim); rows = []
    JN = None
    for fam, setting, rpath, jpath in items:
        Er = to_lab(prep_u8(open_rgb(rpath), size, 'tone')) - RN
        row = {'effect_dE': round(float(np.linalg.norm(Er, axis=-1).mean()), 3)}
        for v in variants:
            Eo = to_lab(prep_u8(Image.fromarray(render2(fam, v, setting, bnat, z)), size, 'tone')) - BF; row[v] = round(rel(Eo, Er), 4)
        if jpath is not None:
            if JN is None: JN = to_lab(prep_u8(open_rgb(X.noop(b, a, 'jpg')), size, 'tone'))
            row['lightroom_jpeg_path'] = round(rel(to_lab(prep_u8(open_rgb(jpath), size, 'tone')) - JN, Er), 4)
        rows.append(row)
    return rows


def validate2(fams):
    """Validation photos with an aligned before JPEG, scored as the test is (before JPEG in, rel at 384 px): prior,
    'base' and 'z' per render -> OUT2/validate_<fam>.json and the variant choice OUT2/choice.json (lowest median)."""
    X = XBatch(os.environ.get('XTOOLS_MIRROR')); check_colour_split(X)
    info = json.loads((OUT2 / 'photos.json').read_text()); jobs = {j['job']: j for j in X.jobs}
    if any(OUT2.glob('eval_*.json')): raise ValueError('Test was already opened; do not reselect')
    receipt = json.loads((OUT2 / 'extraction.json').read_text())
    if receipt['status'] != 'complete': raise ValueError('Cannot select on a partial smoke pack')
    choice_p = OUT2 / 'choice.json'; choice = json.loads(choice_p.read_text()) if choice_p.exists() else {}
    for fam in fams:
        R = json.loads((OUT2 / f'{fam}_renders.json').read_text()); variants = ['prior'] + [v for v in VARIANTS if (OUT2 / f'{fam}_{v}.pt').exists()]
        by = {}
        for r in R:
            ph = info[r['photo']]
            if ph['val'] and ph['before_aligned'] and r['effect384'] >= 0.5: by.setdefault(r['photo'], []).append(r)
        rows = []
        for pi, rr in by.items():
            ph = info[pi]
            items = [(fam, r['setting'], X.out(jobs[r['job']]), None) for r in rr]
            for r, row in zip(rr, _score_photo(X, ph['batch'], ph['asset'], items, variants)):
                rows.append({'asset': ph['asset'][:8], 'job': r['job'], **row})
        if not rows: raise ValueError(f'No aligned validation renders for {fam}')
        med = {v: float(np.median([r[v] for r in rows])) for v in variants}
        if not all(np.isfinite(list(med.values()))): raise FloatingPointError(med)
        choice[fam] = {'variant': min(variants, key=lambda v: med[v]), 'median_rel': med, 'n_renders': len(rows), 'n_photos': len(by),
                       'extraction_sha256': file_sha256(OUT2 / 'extraction.json'),
                       'chart_sha256': file_sha256(ROOT / 'charts.npz'),
                       'checkpoints': {v: file_sha256(OUT2 / f'{fam}_{v}.pt') for v in variants if v != 'prior'}}
        print(fam, choice[fam], flush=True)
        (OUT2 / f'validate_{fam}.json').write_text(json.dumps(rows, indent=1)); atomic_json(choice_p, choice)


def evaluate2(fams):
    """Test photos, as evaluate(): every variant's score plus 'ours' = the variant validate2 chose (chosen before this
    runs; the test never feeds back into a choice)."""
    X = XBatch(os.environ.get('XTOOLS_MIRROR')); check_colour_split(X)
    choice = json.loads((OUT2 / 'choice.json').read_text()); res = {}
    for fam in fams:
        if (OUT2 / f'eval_{fam}.json').exists(): raise ValueError(f'Test already scored for {fam}; preserve the result')
        c = choice[fam]
        if c['chart_sha256'] != file_sha256(ROOT / 'charts.npz'): raise ValueError('Changed chart prior')
        if c['extraction_sha256'] != file_sha256(OUT2 / 'extraction.json'): raise ValueError('Changed extraction')
        for v, digest in c['checkpoints'].items():
            if file_sha256(OUT2 / f'{fam}_{v}.pt') != digest: raise ValueError('Changed selected checkpoint')
    for b, a in X.test:
        pairs = {}
        for j in X.renders(a, 'T'): pairs.setdefault(j['job'].rsplit('_', 1)[0], {})[j['domain']] = j
        sel = [(k, dd) for k, dd in sorted(pairs.items()) if 'raw' in dd and 'jpg' in dd and FAMILY.get(dd['raw']['tool']) in fams]
        by_fam = {}
        for k, dd in sel: by_fam.setdefault(FAMILY[dd['raw']['tool']], []).append(dd)
        for fam, dds in by_fam.items():
            variants = ['prior'] + [v for v in VARIANTS if (OUT2 / f'{fam}_{v}.pt').exists()]
            items = [(fam, dd['raw']['setting'], X.out(dd['raw']), X.out(dd['jpg'])) for dd in dds]
            for dd, row in zip(dds, _score_photo(X, b, a, items, variants)):
                j = dd['raw']; ch = choice[fam]['variant']
                out = {'asset': a[:8], 'batch': b, 'tool': j['tool'], 'setting': j['setting'], 'effect_dE': row['effect_dE'],
                       'ours': row[ch], 'ours_variant': ch, 'lightroom_jpeg_path': row['lightroom_jpeg_path'], 'chart_prior_only': row['prior'],
                       'variants': {v: row[v] for v in variants}}
                res.setdefault(fam, []).append(out); print(out['tool'], a[:8], out['effect_dE'], out['ours'], out['lightroom_jpeg_path'], out['variants'], flush=True)
    for fam, rows in res.items(): (OUT2 / f'eval_{fam}.json').write_text(json.dumps(rows, indent=1))
    return res


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'extract': extract()
    elif cmd == 'train': train(sys.argv[2])
    elif cmd == 'eval': evaluate(sys.argv[2:] or sorted(set(FAMILY.values())))
    elif cmd == 'extract2': extract2()
    elif cmd == 'train2': train2(sys.argv[2], sys.argv[3])
    elif cmd == 'validate2': validate2(sys.argv[2:] or COLOUR_FAMS)
    elif cmd == 'eval2': evaluate2(sys.argv[2:] or COLOUR_FAMS)
