"""Fast JPEG-path renderer: a per-photo 3D LUT plus a few blur passes (exploratory, WR4 candidate, 20 Oct 2026).

Owner's design (20 Oct): a few image statistics per photo; one combined per-photo LUT for the recipe's pixelwise
stages, i.e. the measured global tools plus per-image maps for Highlights/Shadows/Dehaze predicted from those
statistics; applied once; blur passes for the local detail tools; no per-pixel GB or neural nets.

The frozen renderer (recipe_renderer.py c2a8b77b with cfg_final.json) is untouched and still renders exactly as
before. This module reuses its plan() (stage choice, order, refusals) and the measured operators' own functions,
evaluated on the LUT's grid points instead of the image's pixels.

How a render runs:
  - The plan's stages split into segments at the stages that are not pixelwise (texture, clarity, noise reduction,
    sharpening, vignette, grain).
  - Within a segment, every stage acts on an array holding the n^3 LUT grid points plus a probe: the working image
    subsampled by PROBE_STEP. Each stage is applied with the frozen loop's delta rule, x + f(clip x) - clip x.
  - The probe follows the chain, so the image-adaptive stages read statistics of the image as it is at their own
    stage: Contrast's pivot, and the descriptor the per-image Highlights/Shadows/Dehaze models use.
  - The grid points' outputs are the segment's LUT, applied to the image once (trilinear, two cv2.remap slices).

Look hook (jpath_looks.py, 21 Oct): with looks.npz (+ looks_manifest.json) in the fast models folder, the folder is the
config's 'looks' key, so plan() admits the measured JPEG-origin creative looks; the 'look' stage is pixelwise and
folds into its segment's LUT (recipe_renderer.look_apply on the grid points). Without the file plan() refuses looks.

Tone-stack hook (session 3, for the tone-stack session's bounded joint map; jpath_tone_stack.py on its branch):
  - Put the map's JSON in the models folder as tone_stack.json. jpath_tone_stack must be importable (Fast loads it with
    ToneStackMap.from_json); without the file nothing changes.
  - When map.active(s), the LUT is split where the tone stack starts (the first of TONE_STAGES). The stack's input
    L* plane and probe (rgb_to_lab) are kept.
  - Contrast takes its pivot from that probe when map.input_pivot(s).
  - In the tone_joint slot the map runs as jpath_tone_stack.tone_joint_image (_tone_stack_pass): map.table(s, output
    probe Lab, input probe Lab) gives (dL, gain) on map.index's L* ('pre': the stack's input, else the chain's output).
  - The LUT cannot carry it: Highlights and Shadows are local passes between the tone stack's LUT segments, so a
    pixel's input L* is not a function of the later segment's input colour.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import recipe_renderer as rr

JHOME = Path(os.environ.get('JPATH_HOME', os.path.join(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'jpath')))
CFG = Path(os.environ.get('JPATH_CFG', JHOME / 'cfg_final.json'))        # the frozen configuration (measured operators)
FAST_DIR = JHOME / 'fast' / 'models'
GRID_N = 33                 # LUT grid size: composition check against the frozen chain (DEV, 12 pairs): 17 -> 0.73, 25 -> 0.45, 33 -> 0.39 median dE00
PROBE_STEP = 4              # the probe = working image[::4, ::4]; jpath_fast_fit.PROBE_STEP (descriptors) must match
PIXELWISE = {'wb', 'profile', 'look', 'calibration', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'tone_joint',
             'dehaze', 'vibsat', 'curves', 'hsl', 'bw', 'grade'}
MODEL_STAGES = {'highlights': 'Highlights2012', 'shadows': 'Shadows2012', 'dehaze': 'Dehaze'}


# ---------------------------------------------------------------- LUTs
SHAPER = 1.0                # LUT indexed on c ** SHAPER; a square-root shaper (0.5) was worse at 25 and 33 (composition check), so plain sRGB


def grid(n=GRID_N, shaper=1.0):
    """LUT grid points in sRGB: uniform in c ** shaper."""
    g = np.linspace(0, 1, n, dtype=np.float32) ** (1 / shaper); return np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)


def tri_points(x, lut):
    """Exact float trilinear lookup of points x (P, 3) in [0, 1] in an (n, n, n, 3) LUT (small point sets)."""
    n = lut.shape[0]; f = np.clip(x, 0, 1) * (n - 1); i0 = np.minimum(f.astype(np.int32), n - 2); t = f - i0
    flat = lut.reshape(-1, 3); base = (i0[:, 0] * n + i0[:, 1]) * n + i0[:, 2]; out = np.zeros(x.shape, np.float32)
    for dr in (0, 1):
        wr = t[:, 0] if dr else 1 - t[:, 0]
        for dg in (0, 1):
            wg = wr * (t[:, 1] if dg else 1 - t[:, 1])
            for db in (0, 1):
                out += (wg * (t[:, 2] if db else 1 - t[:, 2]))[:, None] * flat[base + (dr * n + dg) * n + db]
    return out


def lut_image(img, lut):
    """Trilinear lookup of a float image (H, W, 3) in an (n, n, n, 3) LUT via two cv2.remap slices: the LUT laid out
    as an atlas (rows g, columns b * (n + 1) + r, one duplicated column per slice so bilinear never reads the next
    slice), sampled at the two b slices around each pixel and blended. cv2's 1/32-cell coordinate precision is far
    below a code value at n = 17."""
    import cv2
    n = lut.shape[0]; A = np.empty((n, n, n + 1, 3), np.float32)                 # [g, b, r (+ duplicate), ch], one copy
    A[:, :, :n] = np.transpose(lut, (1, 2, 0, 3)); A[:, :, n] = lut[n - 1]; A = A.reshape(n, n * (n + 1), 3)
    f = np.clip(img, 0, 1) * (n - 1); b0 = np.minimum(f[..., 2].astype(np.int32), n - 2); tb = f[..., 2] - b0
    mx = (b0 * (n + 1)).astype(np.float32) + f[..., 0]; my = np.ascontiguousarray(f[..., 1], np.float32)
    lo = cv2.remap(A, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    hi = cv2.remap(A, mx + (n + 1), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return lo + (hi - lo) * tb[..., None]


def lut_points(x, lut, w=256):
    """Points (P, 3) through a LUT: lut_image on a padded rectangle."""
    P = len(x); h = -(-P // w); buf = np.zeros((h * w, 3), np.float32); buf[:P] = x
    return lut_image(buf.reshape(h, w, 3), lut).reshape(-1, 3)[:P]


# ---------------------------------------------------------------- fast versions of the measured stages
COLOUR_FAM = {'calibration': 'calib', 'hsl': 'hsl', 'bw': 'bw', 'grade': 'grade'}


def _jo():
    import jpath_ops as jo
    return jo


def _measured_lut(name, s):
    """The stage's measured 25^3 LUT (identity + delta) at this setting, or None when it has none here."""
    jo = _jo(); g = lambda k: rr.num(s.get(k))
    if name == 'wb': return jo.identity() + jo.wb_delta(g('IncrementalTemperature'), g('IncrementalTint'))
    if name in ('exposure', 'whites', 'blacks'):
        tool = {'exposure': 'Exposure2012', 'whites': 'Whites2012', 'blacks': 'Blacks2012'}[name]; return jo.identity() + jo.delta(tool, g(tool))
    if name == 'vibsat': return jo.identity() + jo.vibsat_delta(g('Vibrance'), g('Saturation'))
    return None


def _colour_prior(name, c, s, F):
    """Colour family on the JPEG path = its chart prior (recipe_renderer.colour_lut, prior_only): evaluated from the
    prior's own 25^3 delta instead of the frozen renderer's 33^3 re-bake of it."""
    fp = F.models.mod('fit_point_ops'); pr = fp.prior(); d = pr.delta(COLOUR_FAM[name], s).astype(np.float32)
    return np.clip(lut_points(c, _jo().identity() + d), 0, 1)          # = clip(c + apply_delta(c, d)): identity is trilinear-exact


def _contrast_fast(c, v, p):
    """jpath_ops.contrast with its neutral curve tabulated (4097 samples) instead of evaluated per point."""
    jo = _jo(); e = np.linspace(0, 1, 4097); fe = rr.srgb_enc(jo.contrast_neutral(rr.srgb_dec(e), v, p))
    m = rr.srgb_enc(np.clip(rr.to_prophoto_lin(np.clip(c, 0, 1)), 0, None))
    out = rr._rgbtone(m, lambda q: np.interp(np.clip(q, 0, 1), e, fe))
    return rr.from_prophoto_lin(rr.srgb_dec(np.clip(out, 0, None))).astype(np.float32)


# ---------------------------------------------------------------- per-image models and detail passes
DETAIL_STAGES = {'texture': 'Texture', 'clarity': 'Clarity2012'}
IDENTITY_AT_WORK = {'nr_luminance', 'nr_colour', 'sharpen', 'grain'}
# At the 512-px scoring scale these sit at the export noise (findings: sharpening at 512 px within 0.04 of doing nothing,
# both noise reductions within 0.03, grain renders as its mean), so the fast path leaves them out there. Full-size
# renders apply the analytic sharpening (sharpen.py) at native size.
WORK_W = 512                # the scale the per-image models and detail passes were fitted at (jpath_fit.FIT_W)


class Fast:
    """Loaded models: the frozen configuration's measured operators plus the fast folder's local-tool models. With
    fast_models.json ({tool: [{kind, file, spec}, ...]}) each tool is the average of its members' effects (kinds:
    'pix' per-image map, 'grid' per-photo grid table, 'detail' pyramid pass); otherwise pix_<tool>.json and
    detail_<tool>.json (one model each)."""
    def __init__(self, cfg=CFG, fast_dir=FAST_DIR):
        import pickle
        import jpath_fast_fit as ff
        self.models = rr.Models(cfg); self.dir = Path(fast_dir); self.members = {}
        load = {'pix': lambda f: ff.PixModel.from_json(json.loads(f.read_text())), 'detail': lambda f: ff.DetailModel.from_json(json.loads(f.read_text())),
                'pixk': lambda f: ff.PixK.from_json(json.loads(f.read_text())),
                'grid': lambda f: pickle.loads(f.read_bytes())}
        man = self.dir / 'fast_models.json'
        stage_of = {**{t: st for st, t in MODEL_STAGES.items()}, **{t: st for st, t in DETAIL_STAGES.items()}}
        if man.exists():
            for tool, ms in json.loads(man.read_text()).items():
                self.members[stage_of[tool]] = [(m['kind'], load[m['kind']](self.dir / m['file'])) for m in ms]
        else:
            for st, tool in MODEL_STAGES.items():
                p = self.dir / f'pix_{tool}.json'
                if p.exists(): self.members[st] = [('pix', load['pix'](p))]
            for st, tool in DETAIL_STAGES.items():
                p = self.dir / f'detail_{tool}.json'
                if p.exists(): self.members[st] = [('detail', load['detail'](p))]
        self.pix = {st: ms[0][1] for st, ms in self.members.items() if len(ms) == 1 and ms[0][0] == 'pix'}
        vf = self.dir / 'vignette.npz'           # the table vignette (jpath_fast_vignette.py); without it, the frozen network
        self.vig = __import__('jpath_fast_vignette').Vignette(vf) if vf.exists() else None
        tf = self.dir / 'tone_stack.json'         # the tone-stack session's bounded joint map (jpath_tone_stack.ToneStackMap); optional
        self.tone_stack = __import__('jpath_tone_stack').ToneStackMap.from_json(tf) if tf.exists() else None
        if (self.dir / 'looks.npz').exists() and not self.models.p.get('looks'):
            self.models.p['looks'] = self.dir    # measured JPEG-origin look tables (jpath_looks.py); without the file plan() refuses looks

    def in_lut(self, name):
        """Pixelwise stages fold into the LUT; a model stage does too when it is one per-image map without local
        inputs; every other local-tool model runs as its own image pass."""
        if name not in PIXELWISE: return False
        if name not in MODEL_STAGES: return True
        ms = self.members.get(name, [])
        return len(ms) == 1 and ms[0][0] == 'pix' and not ms[0][1].spec.get('local')


def lab_cv(x):
    import cv2
    return cv2.cvtColor(np.ascontiguousarray(np.clip(x, 0, 1), np.float32), cv2.COLOR_RGB2Lab)


def rgb_cv(lab):
    import cv2
    return cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_Lab2RGB)


def add_dlab(c, lab, E):
    """c (in-range sRGB) changed by the Lab effect E, as c + (Lab->RGB(lab + E) - Lab->RGB(lab)): OpenCV's Lab round
    trip carries ~1 code of error, which this form cancels."""
    return c + (rgb_cv(lab + E) - rgb_cv(lab))


def _model_points(name, pts, probe_shape, s, F):
    """A per-image map without local inputs, on the LUT's points; the descriptor comes from the probe part."""
    import jpath_fast_fit as ff
    m = F.pix.get(name)
    if m is None: raise rr.RenderError(f'{name}: no fast per-image model in {F.dir}')
    n_pr = probe_shape[0] * probe_shape[1]; z = ff.descriptor(pts[-n_pr:].reshape(*probe_shape, 3))
    lab = lab_cv(pts[:, None, :])[:, 0, :]
    return add_dlab(pts[:, None, :], lab[:, None, :], m.apply_points(lab, z, rr.num(s.get(MODEL_STAGES[name])))[:, None, :])[:, 0, :]


def _at_work(fn, c):
    """Run a Lab-effect pass fn(lab at the working scale) -> dLab; at larger sizes the effect is computed on a
    WORK_W downscale and upsampled (as recipe_renderer applies its GB effects), the colours then changed at full size."""
    import cv2
    H, W = c.shape[:2]
    if max(H, W) <= WORK_W * 1.05: lab = lab_cv(c); return add_dlab(c, lab, fn(c, lab))
    k = WORK_W / max(H, W); sm = cv2.resize(c, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
    E = cv2.resize(fn(sm, lab_cv(sm)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); return add_dlab(c, lab_cv(c), E)


def _sharpen_fast(c, s, ctx):
    """sharpen.op (the analytic unsharp mask on L*, constants from the frozen model folder) with cv2 filters and cv2
    Lab; applied at native size only."""
    import cv2
    sh = ctx.models.mod('sharpen'); p = ctx.models.cached('sharpen', lambda: json.loads((ctx.models.p['xtools_root'] / 'sharpen' / 'model.json').read_text())['params'])
    g, r0, tau0, tau1, m0 = p; lab = lab_cv(c); L = lab[..., 0]
    D = L - cv2.GaussianBlur(L, (0, 0), max(r0 * rr.num(s.get('SharpenRadius'), 1.0), 0.2))
    tau = max(tau0 * np.exp(tau1 * rr.num(s.get('SharpenDetail'), 25.0) / 100), 1e-3); dl = g * rr.num(s.get('Sharpness')) / 100 * tau * np.tanh(D / tau)
    mk = rr.num(s.get('SharpenEdgeMasking'))
    if mk > 0:
        G = cv2.GaussianBlur(L, (0, 0), 1.0); e = np.hypot(cv2.Sobel(G, cv2.CV_32F, 0, 1), cv2.Sobel(G, cv2.CV_32F, 1, 0)) / 8; t = abs(m0) * mk / 100
        dl = dl * np.clip((e - t) / (t + 1e-3), 0, 1)
    E = np.zeros_like(lab); E[..., 0] = dl; return add_dlab(c, lab, E)


VIGNETTE_BEFORE = ('whites', 'blacks', 'contrast')
# With the table vignette the stage runs just before the first of these that the recipe has: Lightroom applies the
# Highlight Priority vignette after Highlights/Shadows/Dehaze/Texture and before Contrast and Blacks (order probe VO1,
# JPATH_PROBE_FINDINGS_20261019.md, "Fast renderer, session 3"). The frozen network keeps the plan's place (last).


VIGNETTE_CONTINUOUS = True
VIGNETTE_PRE = ('wb', 'profile', 'calibration', 'exposure', 'highlights', 'shadows', 'local_pix')   # local_pix: jpath_masks (local tone before the vignette)
# With VIGNETTE_CONTINUOUS the vignette's slot no longer depends on Whites/Blacks/Contrast being exactly 0: when none of
# them runs it goes where they would be (after the last of VIGNETTE_PRE and an early look), not to the end of the plan.
# The old rule (False) moved it to the end, a jump of up to 2.5 dE00 for a one-unit step through 0 that a recipe search
# used (JPATH_PROBE_FINDINGS_20261019.md, "What RL would do to the fast renderer"). Plans with any of the three are
# placed exactly as before.


def _place_vignette(run, s=None):
    v = [st for st in run if st.name == 'vignette']
    if not v: return run
    run = [st for st in run if st.name != 'vignette']; i = [k for k, st in enumerate(run) if st.name in VIGNETTE_BEFORE]
    if i: k = i[0]
    elif VIGNETTE_CONTINUOUS:
        early_look = ((s or {}).get('_jlook') or {}).get('placement') == 'early'
        pre = [k for k, st in enumerate(run) if st.name in VIGNETTE_PRE or (st.name == 'look' and early_look)]
        k = pre[-1] + 1 if pre else 0
    else: k = len(run)
    run.insert(k, v[0]); return run


# Vignette operator (session 3, local-tools work): 'auto' = the table vignette when the models folder has vignette.npz,
# else the frozen network; 'mlp' = the frozen network at the working size; 'mlp_small' = the frozen network at VIG_SMALL_W
# px carried over as a gain map (_vignette_full). On DEV2 the table vignette cost 0.17 median dE00 against the network.
VIGNETTE_MODE = os.environ.get('JPATH_VIGNETTE', 'auto')
VIG_SMALL_W = 128


def _vignette_full(st, x, s, ctx, F, w=WORK_W):
    """Full-size vignette: the frozen operator at w px (the working size), carried to full size as a per-pixel
    linear-light gain (out / in per channel, upsampled). The vignette is smooth in position, so the gain map is too."""
    import cv2
    H, W = x.shape[:2]; k = w / max(H, W); c = np.clip(x, 0, 1); sm = cv2.resize(c, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
    y = np.clip(np.asarray(st.run(sm, s, ctx), np.float32), 0, 1); a, b = rr.srgb_dec(sm), rr.srgb_dec(y)
    gain = cv2.resize(((b + 1e-3) / (a + 1e-3)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return x + (rr.srgb_enc(np.clip((rr.srgb_dec(c) + 1e-3) * gain - 1e-3, 0, 1)).astype(np.float32) - c)


# ---------------------------------------------------------------- compiled local passes (session 3)
COMPILED = True             # local stages run as compiled passes (below); False: session 2's per-member loop in _fast_barrier
CHAIN_LAB = True            # consecutive local stages share one Lab conversion in and one out (no clip between them)
DESCRIPTOR_CV = False       # True: descriptors from the pass's cv2 Lab of the probe (~0.1 L* from rgb_to_lab; shifted v2 renders up to 0.24 dE00)
TABLE_REFINE = 8            # 2-D tables resampled 8x per axis before cv2.remap: its 1/32-cell coordinates then err < 0.01 L*


class PassIn:
    """A local stage's input at the working size and the work its members share: Lab planes (cv2), chroma, per-K knot
    indices (8-bit interval and fraction, for cv2.LUT curve lookups), local maps and the descriptor, each computed
    once. rgb: the stage input in sRGB, or a function returning it (later stages of a Lab chain need it only for the
    min-channel maps)."""
    def __init__(self, rgb, lab, probe_rgb, probe_lab):
        import cv2
        self._rgb, self.lab = rgb, lab; self.L, A, B = cv2.split(lab); self.A, self.B = A, B; self.a, self.b = A / 40, B / 40
        self.C = cv2.magnitude(self.a, self.b); self.probe = (probe_rgb, probe_lab); self._k, self._maps, self._z = {}, {}, {}

    @property
    def rgb(self):
        if callable(self._rgb): self._rgb = self._rgb()
        return self._rgb

    def knots(self, K, u=None, lo=0.0, hi=100.0, key=None):
        """(uint8 interval index, float32 fraction) of u (default L*) on K uniform knots over lo..hi, clamped: the
        tents() coordinates."""
        key = key or ('L', K, lo, hi)
        if key not in self._k:
            u = self.L if u is None else u; t = (np.clip(u, lo, hi) - lo) * np.float32((K - 1) / (hi - lo)); i = np.minimum(t, K - 2).astype(np.uint8)
            self._k[key] = (i, t - i)
        return self._k[key]

    def curve(self, q):
        """A K-knot tent curve of L* at every pixel: two cv2.LUT lookups on the interval index, exact linear interpolation."""
        import cv2
        q = np.asarray(q, np.float32); K = len(q); i, f = self.knots(K); lo = np.zeros(256, np.float32); d = np.zeros(256, np.float32)
        lo[:K] = q; d[:K - 1] = q[1:] - q[:-1]; return cv2.LUT(i, lo) + cv2.LUT(i, d) * f

    def map(self, name, fast):
        import jpath_fast_fit as ff
        key = (name, fast)
        if key not in self._maps: self._maps[key] = ff.fast_map(name, self.rgb, self.L, self.lab) if fast else ff.local_maps(self.rgb, self.lab, (name,))[..., 0]
        return self._maps[key]

    def z(self, keys):
        import jpath_fast_fit as ff
        need = [k for k in keys if k not in self._z]
        if need:
            pr, pl = self.probe; self._z.update(ff.descriptor(pr, pl if DESCRIPTOR_CV else None, need))
        return self._z


_RM = {}


def _refine(T, f):
    """A 2-D tent table (n0, n1) resampled on a grid f times finer per axis (exact: the original knots are on it),
    as R0 @ T @ R1' with cached linear-interpolation matrices."""
    def R(n):
        if (n, f) not in _RM:
            t = np.linspace(0, n - 1, (n - 1) * f + 1); i = np.minimum(t.astype(int), n - 2); u = t - i; M = np.zeros((len(t), n))
            M[np.arange(len(t)), i] = 1 - u; M[np.arange(len(t)), i + 1] = u; _RM[n, f] = M
        return _RM[n, f]
    return R(T.shape[0]) @ T @ R(T.shape[1]).T


def _stage_effect(st, inp, s, F):
    """One local stage's Lab effect (3 planes) on its PassIn: the members compiled into one program, weighted 1/n
    (the average the frozen ensembles use). Linear members (jpath_fast_fit.PixModel, phi 'abs') add their per-photo
    tent curves into shared (channel, multiplier) curves and their 2-D tables into shared tables, so a pair of
    members costs about one; detail members run their pyramid; grid members their per-photo table."""
    import cv2
    import jpath_fast_fit as ff
    if s.get('_local') is not None and st.name in s['_local'].param:      # masked local slider: per-pixel slider (jpath_masks)
        return s['_local'].param_effect(st, inp, s, F, _stage_effect)
    ms = F.members.get(st.name)
    if not ms: raise rr.RenderError(f'{st.name}: no fast model in {F.dir}')
    v = rr.num(s.get({**MODEL_STAGES, **DETAIL_STAGES}[st.name])); w = 1.0 / len(ms); curves, tables = {}, {}
    E = [np.zeros_like(inp.L) for _ in range(3)]
    keys = set()
    for kind, m in ms:
        if kind == 'pix': keys |= set(m.spec.get('psi', [])) | ({m.spec['m']} if m.spec.get('m') else set())
        elif kind == 'pixk': keys |= set(m.keys)
        elif kind == 'grid': keys |= set(m.spec['stats'])
    z = inp.z(sorted(keys)) if keys else {}
    for kind, m in ms:
        if kind == 'detail':
            dL, sc = _detail_eval(m, inp, v); E[0] += w * dL; E[1] += w * inp.A * sc; E[2] += w * inp.B * sc; continue
        if kind == 'grid' or m.spec['phi'] != 'abs':            # per-pixel reference evaluation (grid GB table; key-relative bases)
            X = inp.lab.reshape(-1, 3); names = ('g5', 'g20') if kind == 'grid' else tuple(m.spec.get('local', ()))
            fast = kind != 'grid' and m.spec.get('maps') == 'fast'
            M = np.stack([inp.map(n, fast).ravel() for n in names], 1) if names else None
            e = m.apply_points(X, z, v, M).reshape(inp.lab.shape)
            for c in range(3): E[c] += w * e[..., c]
            continue
        if kind == 'pixk': m.prepare(z)                          # this photo's kernel-predicted weights
        sp = m.spec; loc = list(sp.get('local', [])); nt = len(sp.get('tables', [])); lin = loc[:len(loc) - nt]; fast = sp.get('maps') == 'fast'
        mults = [['1', 'C'] + [('loc', n) for n in lin], ['a', '1'] + [('aloc', n) for n in lin], ['b', '1'] + [('bloc', n) for n in lin]]
        cv = m.curves(z, v)
        for c in range(3):
            for g, mu in enumerate(mults[c]):
                key = (c, mu, fast if isinstance(mu, tuple) else None, len(cv[c][g])); curves[key] = curves.get(key, 0) + w * np.asarray(cv[c][g], np.float64)
        tb = m.tables(v)
        if tb:
            KT = sp.get('KT', 10)
            for j, t in enumerate(sp['tables']):
                lo, hi = (t[2], t[3]) if len(t) > 3 else ff.TABLE_RANGE; key = (t[0], fast, KT, t[1], lo, hi)
                tables[key] = tables.get(key, 0) + w * np.stack([tb[c][j] for c in range(3)])
    plane = {'1': None, 'C': lambda f: inp.C, 'a': lambda f: inp.a, 'b': lambda f: inp.b}
    for (c, mu, fast, K), q in curves.items():
        val = inp.curve(q)
        if isinstance(mu, tuple):
            mp = inp.map(mu[1], fast); E[c] += val * (mp if mu[0] == 'loc' else (inp.a if mu[0] == 'aloc' else inp.b) * mp)
        elif plane[mu] is None: E[c] += val
        else: E[c] += val * plane[mu](fast)
    for (name, fast, KT, Kf, lo, hi), T in tables.items():
        f = TABLE_REFINE; img = np.ascontiguousarray(np.stack([_refine(T[c], f).T for c in range(3)], -1), np.float32)   # rows: input, columns: L*
        xm = np.clip(inp.L, 0, 100) * np.float32((KT - 1) * f / 100); ym = (np.clip(inp.map(name, fast), lo, hi) - lo) * np.float32((Kf - 1) * f / (hi - lo))
        R = cv2.remap(img, xm, ym.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        E[0] += R[..., 0]; E[1] += inp.a * R[..., 1]; E[2] += inp.b * R[..., 2]
    return E


def _detail_eval(m, inp, v):
    """jpath_fast_fit.DetailModel.effect_fast in plane operations: amplitude gates by cv2.exp, the base tents as hinge
    sums, the pixel-tone terms by PassIn.curve. Returns (dL, chroma scale): da = a* x scale, db = b* x scale."""
    import cv2
    import jpath_fast_fit as ff
    sp = m.spec; n = sp.get('levels', 6); taus = sp.get('taus', [3.0, 10.0]); Kb = sp.get('Kb', 3); K = sp.get('K', 12)
    p = m.psi(v); wL = (m.W[0] @ p).astype(np.float32); wC = (m.W[1] @ p).astype(np.float32); ng = 1 + len(taus)
    G, Lp, up = ff.lap_pyr(inp.L, n); accL = accC = None
    for l in range(n - 1, -1, -1):
        A = cv2.pyrUp(cv2.pyrDown(np.abs(Lp[l])), dstsize=(Lp[l].shape[1], Lp[l].shape[0])); wl = wL[l * ng * Kb:(l + 1) * ng * Kb].reshape(ng, Kb)
        if Kb > 1:
            t = np.clip(up(G[l + 1], G[l]), 0, 100) * np.float32((Kb - 1) / 100); hinge = [np.clip(t - k, 0, 1) for k in range(Kb - 1)]
            g = [wl[mm, 0] + sum((wl[mm, k + 1] - wl[mm, k]) * hinge[k] for k in range(Kb - 1)) for mm in range(ng)]
        else: g = [wl[mm, 0] for mm in range(ng)]
        gain = g[0] + sum(cv2.exp(A * np.float32(-1 / tau)) * g[mm + 1] for mm, tau in enumerate(taus))
        rL = Lp[l] * gain; rC = Lp[l] * (wC[K + l] / 20)
        accL = rL if accL is None else up(accL, Lp[l]) + rL; accC = rC if accC is None else up(accC, Lp[l]) + rC
    return accL + inp.curve(wL[n * ng * Kb:]), accC + inp.curve(wC[:K])


def _local_group(stages, x, s, F):
    """Consecutive local stages as compiled passes at the working size: one cv2 Lab conversion in, the stages'
    effects accumulated in Lab (each stage reading the previous ones' output), one conversion pair out (the
    round-trip-cancelling add_dlab form). Larger images: effects computed on a WORK_W downscale and upsampled.
    Returns (new x, {stage: seconds})."""
    import cv2
    c = np.clip(x, 0, 1); H, W = c.shape[:2]; big = max(H, W) > WORK_W * 1.05; times = {}
    sm = cv2.resize(c, (round(W * WORK_W / max(H, W)), round(H * WORK_W / max(H, W))), interpolation=cv2.INTER_AREA) if big else c
    lab0 = lab_cv(sm); k = probe_step(sm); pr0 = np.ascontiguousarray(sm[::k, ::k]); pl0 = np.ascontiguousarray(lab0[::k, ::k]); E = None
    for j, st in enumerate(stages):
        t0 = time.perf_counter()
        if E is None: inp = PassIn(sm, lab0, pr0, pl0)
        else:
            lab = lab0 + E; pl = np.ascontiguousarray(lab[::k, ::k]); pr = np.clip(pr0 + (rgb_cv(pl) - rgb_cv(pl0)), 0, 1)
            inp = PassIn(lambda lab=lab: np.clip(sm + (rgb_cv(lab) - rgb_cv(lab0)), 0, 1), lab, pr, pl)
        e = np.stack(_stage_effect(st, inp, s, F), -1); E = e if E is None else E + e; times[st.name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    if big: E = cv2.resize(E, (W, H), interpolation=cv2.INTER_LINEAR); lab0 = lab_cv(c)
    y = x + (rgb_cv(lab0 + E) - rgb_cv(lab0)); times['_convert'] = time.perf_counter() - t0
    return y.astype(np.float32), times


def _fast_barrier(st, x, s, ctx, F):
    """A non-pixelwise stage in the fast path: per-image map with local inputs, detail pass, identity at the working
    scale, or the vignette: the table operator when the models folder has vignette.npz (any size; it is defined in frame
    coordinates), otherwise the frozen operator."""
    import jpath_fast_fit as ff
    c = np.clip(x, 0, 1)
    if st.name in MODEL_STAGES or st.name in DETAIL_STAGES:
        ms = F.members.get(st.name)
        if not ms: raise rr.RenderError(f'{st.name}: no fast model in {F.dir}')
        k = probe_step(c); v = rr.num(s.get({**MODEL_STAGES, **DETAIL_STAGES}[st.name])); z = ff.descriptor(np.ascontiguousarray(c[::k, ::k]))
        def fn(img, lab):
            from threadpoolctl import threadpool_limits
            X = lab.reshape(-1, 3); E = 0; cache = {}
            def loc(names, fast=False):
                if (names, fast) not in cache: M = ff.local_maps(img, lab, names, fast); cache[names, fast] = M.reshape(-1, M.shape[-1])
                return cache[names, fast]
            for kind, m in ms:
                if kind == 'detail': E = E + m.effect_fast(lab, v)
                elif kind == 'grid':
                    with threadpool_limits(1): E = E + m.apply_points(X, z, v, loc(('g5', 'g20'))).reshape(lab.shape)
                else: E = E + m.apply_points(X, z, v, loc(tuple(m.spec.get('local', ())), m.spec.get('maps') == 'fast')).reshape(lab.shape)
            return E / len(ms)
        return x + (_at_work(fn, c) - c)
    if st.name in IDENTITY_AT_WORK:
        if st.name == 'sharpen' and max(x.shape[:2]) > WORK_W * 1.05: return x + (_sharpen_fast(c, s, ctx) - c)
        return x
    if st.name == 'vignette' and VIGNETTE_MODE == 'mlp_small': return _vignette_full(st, x, s, ctx, F, VIG_SMALL_W)
    if st.name == 'vignette' and F.vig is not None and VIGNETTE_MODE == 'auto': return x + (F.vig.apply(c, s) - c)
    if st.name == 'vignette' and max(x.shape[:2]) > WORK_W * 1.05: return _vignette_full(st, x, s, ctx, F)
    return _frozen_barrier(st, x, s, ctx, F)          # vignette at the working size without vignette.npz: the frozen positional network


def _contrast(pts, probe_shape, s, fast=True, pivot_probe=None, pivot_w=1.0):
    """pivot_probe: float sRGB probe whose mean L* sets the pivot instead of Contrast's own input (a tone-stack map
    with input_pivot(s): the pivot from the tone stack's input). pivot_w < 1 (a map fading in, jpath_tone_stack.GATE_RAMP):
    the pivot's L* is that mix of the input probe's and Contrast's own."""
    import jpath_ops as jo
    n_pr = probe_shape[0] * probe_shape[1]; probe = pts[-n_pr:] if pivot_probe is None else np.asarray(pivot_probe, np.float32).reshape(-1, 3)
    a, b = jo.PIVOT_MEAN_L; L = a * float(np.mean(rr.rgb_to_lab(probe.astype(np.float64))[..., 0])) + b       # jpath_ops.pivot_of
    if pivot_probe is not None and pivot_w < 1:
        Lo = a * float(np.mean(rr.rgb_to_lab(pts[-n_pr:].astype(np.float64))[..., 0])) + b; L = pivot_w * L + (1 - pivot_w) * Lo
    p = float(rr.srgb_dec(rr.lab_to_rgb(np.array([[L, 0.0, 0.0]]))[0, 0])); v = rr.num(s.get('Contrast2012'))
    return _contrast_fast(pts, v, p) if fast else jo.contrast(pts[:, None, :], v, p)[:, 0, :]


FAST_STAGES = True          # False: every measured stage through the frozen renderer's own function (reference)
TONE_STAGES = ('exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks')


def _tone_stack_pass(x, pre, s, F):
    """The tone-stack map (F.tone_stack) in the tone_joint slot: jpath_tone_stack.tone_joint_image, the tone-stack
    session's own image pass. pre = the image entering the tone stack, kept where the stack starts. The table comes
    from the sliders and the probes of pre and of the chain's output; it is applied on pre's L* (map index 'pre')
    or the output's, in the add_dlab form."""
    import jpath_tone_stack as ts
    if s.get('_local') is not None: return s['_local'].tone_stack_pass(pre, x, s, F)      # masked recipes: jpath_masks
    return ts.tone_joint_image(pre, x, s, F.tone_stack)



def _stage_points(st, x, probe_shape, s, ctx, F):
    """One pixelwise stage on the point array x (P, 3) with the frozen loop's rule; returns the new x."""
    if st.name == 'tone_joint': return x
    lut = _measured_lut(st.name, s) if FAST_STAGES else None
    if st.float_native:              # exposure: jpath_ops on the clipped carrier, no delta rule (recipe_renderer._exposure_run)
        if lut is not None: return lut_points(np.clip(x, 0, 1), lut)
        return np.asarray(st.run(x[:, None, :], s, ctx), np.float32)[:, 0, :]
    c = np.clip(x, 0, 1)
    if st.name in MODEL_STAGES: y = _model_points(st.name, c, probe_shape, s, F)
    elif st.name == 'look': y = rr.look_apply(c, s, ctx.models)
    elif st.name == 'contrast': y = _contrast(c, probe_shape, s, FAST_STAGES, getattr(ctx, 'tone_pre_probe', None) if getattr(ctx, 'tone_pivot', False) else None,
                                              getattr(ctx, 'tone_pivot_w', 1.0))
    elif lut is not None: y = lut_points(c, lut)
    elif FAST_STAGES and st.name in COLOUR_FAM: y = _colour_prior(st.name, c, s, F)
    else: y = np.asarray(st.run(c[:, None, :], s, ctx), np.float32)[:, 0, :]
    return (x + (y - c)).astype(np.float32)


def probe_step(img, step=PROBE_STEP):
    """The probe's stride: PROBE_STEP at the 512-px working size, scaled with the image so the probe (and the
    descriptors read from it) matches the training probe at any size."""
    return max(1, round(step * max(img.shape[:2]) / WORK_W))


def _segment_lut(stages, img, s, ctx, F, n, step, shaper=1.0):
    """Run a pixelwise segment on grid + probe; returns the (n, n, n, 3) LUT (indexed on c ** shaper)."""
    step = probe_step(img, step); G = grid(n, shaper); probe = np.ascontiguousarray(np.clip(img, 0, 1)[::step, ::step]); ps = probe.shape[:2]
    x = np.concatenate([G, probe.reshape(-1, 3)]).astype(np.float32); t = {}
    for st in stages:
        t0 = time.perf_counter(); x = _stage_points(st, x, ps, s, ctx, F); t[st.name] = time.perf_counter() - t0
    return x[:len(G)].reshape(n, n, n, 3), t


def render(before, recipe, F, n=GRID_N, step=PROBE_STEP, barrier=None, only=None, shaper=SHAPER, frozen_stages=(), masks=None, algorithmic_actions=None):
    """before: float sRGB at the working size (512 px for the scored path; any size works). barrier: how a stage that
    is not folded into a LUT runs (default: the fast passes; _frozen_barrier = the frozen renderer's own function, the
    reference for checking the composition). masks: jpath_masks.MaskInput for a recipe with local corrections
    (recipe['local'], jpath_masks.attach); a recipe without them renders exactly as before.
    algorithmic_actions: explicit versioned Dehaze/Clarity actions applied AFTER the
    legacy recipe. These use separate strength units, not native CRS settings, and
    do not replace or reinterpret recipe stages. See ALGORITHMIC_TOOL_DIRECTION_20261022 #3.
    Returns (float sRGB, receipt)."""
    L = None
    if recipe.get('local'):                                    # masked local adjustments (jpath_masks.py)
        import jpath_masks
        recipe, L = jpath_masks.prepare(recipe, F, masks, before)
    s, run, problems, warns = rr.plan(recipe, F.models)          # the frozen plan: same stages, order and refusals
    if L is not None: run = L.extend_run(run, s); s['_local'] = L
    if only is not None: run = [st for st in run if st.name in only]
    if F.vig is not None: run = _place_vignette(run, s)
    if problems: raise rr.RenderError('cannot render:\n  ' + '\n  '.join(problems))
    ctx = rr.Ctx(F.models); x = np.asarray(before, np.float32); seg, log = [], []
    barrier = barrier or _fast_barrier
    def flush(x, seg):
        if not seg: return x
        t0 = time.perf_counter(); lut, t = _segment_lut(seg, x, s, ctx, F, n, step, shaper); t1 = time.perf_counter()
        c = np.clip(x, 0, 1); y = x + (lut_image(c ** shaper if shaper != 1 else c, lut) - c)
        log.append({'lut': [st.name for st in seg], 'build_s': round(t1 - t0, 4), 'apply_s': round(time.perf_counter() - t1, 4),
                    'stage_s': {k: round(v, 4) for k, v in t.items()}})
        return y.astype(np.float32)
    grp = []
    def run_group(x, grp):
        if not grp: return x
        x, t = _local_group(grp, x, s, F); log.append({'local': [st.name for st in grp], 'stage_s': {k: round(v, 4) for k, v in t.items()},
                                                       'seconds': round(sum(t.values()), 4)})
        return x
    ts_on = getattr(F, 'tone_stack', None) is not None and F.tone_stack.active(s); pre = None
    t_first = next((st.name for st in run if st.name in TONE_STAGES), None) if ts_on else None
    for st in run:
        if st.name == t_first and pre is None:     # the tone stack's input, materialised once: the image and its probe
            x = run_group(x, grp); grp = []; x = flush(x, seg); seg = []; c = np.clip(x, 0, 1); k = probe_step(c); pp = np.ascontiguousarray(c[::k, ::k])
            pre = c.copy(); ctx.tone_pre_probe = pp; ctx.tone_pivot = bool(F.tone_stack.input_pivot(s)); ctx.tone_pivot_w = F.tone_stack.weight(s)
        if st.name == 'tone_joint' and ts_on:
            x = run_group(x, grp); grp = []; x = flush(x, seg); seg = []; t0 = time.perf_counter()
            x = np.asarray(_tone_stack_pass(x, pre, s, F), np.float32); log.append({'stage': 'tone_stack', 'seconds': round(time.perf_counter() - t0, 4)}); continue
        if st.name not in frozen_stages and F.in_lut(st.name) and (barrier is _fast_barrier or st.name not in MODEL_STAGES) and not (L is not None and st.name in L.param):
            x = run_group(x, grp); grp = []; seg.append(st); continue
        x = flush(x, seg); seg = []
        if COMPILED and barrier is _fast_barrier and st.name not in frozen_stages and (st.name in MODEL_STAGES or st.name in DETAIL_STAGES):
            grp.append(st)
            if not CHAIN_LAB: x = run_group(x, grp); grp = []
            continue
        x = run_group(x, grp); grp = []; t0 = time.perf_counter()
        if st.name in ('local_pix', 'local_late'): x = np.asarray(L.apply(st.name, x, s, ctx, F), np.float32); log.append({'stage': st.name, 'seconds': round(time.perf_counter() - t0, 4)}); continue
        x = np.asarray((_frozen_barrier if st.name in frozen_stages else barrier)(st, x, s, ctx, F), np.float32); log.append({'stage': st.name, 'seconds': round(time.perf_counter() - t0, 4)})
    x = run_group(x, grp); x = flush(x, seg)
    names = {st.name for st in run}
    if s.get('_jpath') and ('bw' in names or ('look' in names and rr.look_is_gray(s))) and 'grade' not in names:
        lab = lab_cv(x); E = np.zeros_like(lab); E[..., 1:] = -lab[..., 1:]; x = add_dlab(np.clip(x, 0, 1), lab, E)      # B&W neutral, as recipe_renderer.render
    receipt = {'log': log, 'warnings': warns, 'stages': [st.name for st in run], **({'local': L.receipt} if L is not None else {})}
    if algorithmic_actions is not None:
        from algorithmic_tools_20261022 import render as render_actions
        carrier = np.clip(x, 0, 1)
        edited, action_receipt = render_actions(carrier, algorithmic_actions)
        # Keep the existing renderer's delta rule and exact identity at zero;
        # residual out-of-range values remain the final exporter's responsibility.
        x = x + (edited-carrier)
        receipt['algorithmic'] = {**action_receipt, 'placement': 'after legacy recipe', 'carrier': 'clipped sRGB with residual-preserving delta rule'}
    return x, receipt


def _frozen_barrier(st, x, s, ctx, F):
    if st.float_native: return st.run(x, s, ctx)
    c = np.clip(x, 0, 1); return x + (np.asarray(st.run(c, s, ctx), np.float32) - c)
