"""Masked local adjustments for the fast JPEG-path renderer (exploratory, masked-renderer work, 22 Oct 2026).

The measured model (Lightroom Classic 15.6, JPEG path; probes MKAI-MKL4, JPATH_PROBE_FINDINGS_20261019.md,
"Masked local adjustments"):

Masks (per correction, at the raster size; local_geometry.json holds the tables)
  linear     w = ramp(t), t = projection on Zero -> Full in pixel coordinates (an S-shaped measured ramp)
  radial     w = feather_table(rho, Feather), rho = elliptical radius of the rotated corner-pair ellipse
             (radial_model); Flipped, Midpoint and Roundness had no effect (Version 2, every corpus radial)
  brush      strokes paint one canvas from 0, dab by dab: w += a (MaskValue - w), a = flow_table(flow) x
             dab_profile(d / R, CenterWeight), R = r x long edge (r, f, d tokens of the stroke)
  AI         an empty mask when Lightroom recorded ErrorReason and no raster (nothing found, e.g. 'Teeth');
             the recipe's raster stretched over the frame (Lightroom's own rule on a JPEG; rasters of cropped pairs
             must be re-embedded in the before frame first: ai_mask_embed.reembed) or a segmenter's map
  range      colour (Type 1): range_masks_v4 on the before image; luminance (Type 2): trapezoid of LumRange on the
             before image's L*/100
  combining  in component order: add = screen 1 - (1 - w)(1 - c), subtract = w (1 - c); MaskInverted = 1 - c;
             an inverted linear gradient runs Full -> Zero; MaskValue is ignored except for brush dabs; CorrectionAmount
             multiplies the correction's parameters
Parameters (parameter map, not a blend)
  per slider s:  P_s(x) = sum over corrections of CorrectionAmount x w(x) x value; corrections add
  Highlights, Shadows, Clarity, Texture, Dehaze: the global operator at the per-pixel slider g + 100 P_s(x), i.e.
             the fast renderer's own local pass evaluated at a few slider levels and interpolated per pixel
  Exposure, Contrast, Whites, Blacks, Saturation, Temperature, Tint, Hue: their own local operators (they differ from
             the global ones), measured as 25^3 LUT ladders at full mask (local_ops.npz), interpolated per pixel at
             P_s(x); beyond the ladder (stacked corrections) in equal composed steps; one stage after the global
             Exposure/Highlights/Shadows and before Whites/Blacks/Contrast and the colour tools (order probes on the cube)
  local curves: the global curve operator, blended by w in linear light; toning: the measured toning family, blended
             by w in linear light; both after the global curves
  Sharpness, LuminanceNoise, Moire, Defringe, Grain: identity at the 512-px working scale, as their global
             counterparts in jpath_fast (IDENTITY_AT_WORK); full size is not modelled (recorded in the receipt)
  tone-stack map (jpath_tone_stack): its statistics and chain curve come from pixels outside every local mask
Refused (RenderError): heal/remove, lens blur and Point Color (recipe_renderer keeps refusing them), LocalPointColors,
  PV2010 local sliders, unknown mask kinds, multi-point colour ranges (range_masks_v4 refuses them).

Interface
  attach(recipe, xmp)                 the recipe (recipe_renderer format) with its local corrections parsed from xmp
  MaskInput(rasters=None, ai=None)    where AI masks come from: precomputed rasters {MaskDigest: array in the before
                                      frame} or a callable ai(component, H, W) -> float map (a deployment segmenter);
                                      default: the recipe's own tables
  prepare(recipe, F, masks)           (recipe without the supported local elements, LocalPlan) or (recipe, None)
jpath_fast.render calls prepare() only when the recipe carries recipe['local']; global-only recipes take the
unchanged path.
"""
import json, math, os, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import local_xmp as lx

GROUP_ELEMENT = {g: g for g in lx.GROUPS}
PARAM_TOOLS = {'LocalHighlights2012': ('highlights', 'Highlights2012'), 'LocalShadows2012': ('shadows', 'Shadows2012'),
               'LocalClarity2012': ('clarity', 'Clarity2012'), 'LocalTexture': ('texture', 'Texture'), 'LocalDehaze': ('dehaze', 'Dehaze')}
PIX_ORDER = ['LocalTemperature', 'LocalTint', 'LocalExposure2012', 'LocalContrast2012', 'LocalWhites2012', 'LocalBlacks2012', 'LocalSaturation', 'LocalHue']
IDENTITY_AT_WORK = {'LocalSharpness', 'LocalLuminanceNoise', 'LocalMoire', 'LocalDefringe', 'LocalGrain'}
IGNORED = {'LocalCurveRefineSaturation', 'LocalCorrectedDepth'}      # refine saturation of a local curve: not modelled, recorded
TONING = {'LocalToningHue', 'LocalToningSaturation'}
REFUSED_SLIDERS = {'LocalExposure': 'PV2010 local slider', 'LocalContrast': 'PV2010 local slider', 'LocalClarity': 'PV2010 local slider',
                   'LocalBrightness': 'PV2010 local slider'}
CURVE_MAP = {'MainCurve': 'ToneCurvePV2012', 'RedCurve': 'ToneCurvePV2012Red', 'GreenCurve': 'ToneCurvePV2012Green', 'BlueCurve': 'ToneCurvePV2012Blue'}
MASK_SIDE = 1024            # masks are rasterized at the carrier size up to this long edge, else at this size and upsampled
PIX_STAGE_AFTER = tuple(os.environ.get('JPATH_LOCAL_PIX_AFTER', 'wb,profile,calibration,exposure,highlights,shadows').split(','))
LATE_STAGE_AFTER = ('curves',)
PARAM_STEP = 50.0           # slider units between the levels a per-pixel local pass is evaluated at
PARAM_MAX_LEVELS = 4
LOCAL_DIR_ENV = 'JPATH_LOCAL_DIR'


# ---------------------------------------------------------------- the measured tables
class LocalModel:
    """local_geometry.json and local_ops.npz (local_fit.py), from the fast models folder or JPATH_LOCAL_DIR."""
    def __init__(self, folder):
        folder = Path(folder); self.dir = folder
        self.g = json.loads((folder / 'local_geometry.json').read_text())
        z = np.load(folder / 'local_ops.npz'); self.ops = {k: z[k] for k in z.files}
        man = json.loads((folder / 'local_manifest.json').read_text()); self.levels = man['levels']
        import recipe_renderer as rr
        for f in ('local_ops.npz', 'local_geometry.json'):
            if rr.file_sha256(folder / f) != man[f]: raise rr.RenderError(f'{folder / f} differs from local_manifest.json')
        L = self.g['linear']; self.lin_t, self.lin_w = np.asarray(L['t'], np.float32), np.asarray(L['w'], np.float32)
        R = self.g['radial']; self.rad_rho = np.asarray(R['rho'], np.float32); self.rad_f = np.asarray(R['feather'], np.float32); self.rad_w = np.asarray(R['w'], np.float32)
        B = self.g['brush']; self.dab_d = np.asarray(B['d_over_R'], np.float32); self.dab_cw = np.asarray(B['center_weight'], np.float32); self.dab_p = np.asarray(B['profile'], np.float32)
        Fl = self.g['flow']; self.flow_f, self.flow_a = np.asarray(Fl['flow'], np.float32), np.asarray(Fl['opacity'], np.float32)
        self.toning = sorted(k for k in self.ops if k.startswith('toning:'))

    _cache = {}

    @classmethod
    def find(cls, F):
        """The model of JPATH_LOCAL_DIR or the fast models folder, loaded (and hash-checked) once per process."""
        for d in (os.environ.get(LOCAL_DIR_ENV), getattr(F, 'dir', None)):
            if d and (Path(d) / 'local_manifest.json').exists():
                k = str(Path(d).resolve())
                if k not in cls._cache: cls._cache[k] = cls(d)
                return cls._cache[k]
        return None

    def ladder(self, slider):
        """Sorted (levels, deltas) of a pixelwise local operator, 0 included (zero delta)."""
        lv = sorted(set(self.levels[slider]) | {0.0}); z = np.zeros_like(self.ops['noop'])
        return lv, [z if v == 0 else self.ops[f'{slider}:{v:+g}'] for v in lv]


# ---------------------------------------------------------------- mask input
class MaskInput:
    """Where AI masks come from. rasters: {MaskDigest: array (H, W) in the before frame, uint8 or float}; ai: a
    callable ai(component, H, W) -> float32 (H, W) in [0, 1] or None (a segmenter for deployment: the component dict
    carries MaskSubType, MaskSubCategoryID, ReferencePoint and any gesture). Otherwise the recipe's own table is decoded
    and stretched over the frame. image: the before image (float sRGB) range masks are evaluated on."""
    def __init__(self, rasters=None, ai=None, image=None):
        self.rasters, self.ai_fn, self.image = rasters or {}, ai, image

    def ai(self, comp, tables, H, W):
        import cv2
        if self.ai_fn is not None:
            m = self.ai_fn(comp, H, W)
            if m is not None: return np.clip(np.asarray(m, np.float32), 0, 1)
        d = comp['attrs'].get('MaskDigest')
        if d in self.rasters: m = self.rasters[d]
        else:
            if d not in tables: return None
            from ai_mask_tables import mask_raster, frame_size
            a, _ = mask_raster(tables[d]); node = {k: comp['attrs'].get(k) for k in ('FullMaskSize', 'WholeImageArea', 'Origin')}
            node = {k: (v if not isinstance(v, float) else str(v)) for k, v in node.items()}
            FW, FH = frame_size(node); ox, oy = (int(float(v)) for v in (node.get('Origin') or '0,0').split(','))
            m = np.zeros((FH, FW), np.uint8); h, w = min(a.shape[0], FH - oy), min(a.shape[1], FW - ox); m[oy:oy + h, ox:ox + w] = a[:h, :w]
            self.rasters[d] = m
        m = np.asarray(m, np.float32); m = m / 255.0 if m.max() > 1.0 + 1e-6 else m
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR if m.shape[0] * 2 > H else cv2.INTER_AREA)


# ---------------------------------------------------------------- recipe
def attach(recipe, xmp):
    """The recipe with its live local corrections parsed (recipe['local']); tables kept by MaskDigest."""
    from ai_mask_tables import tables
    raw = xmp if isinstance(xmp, bytes) else xmp.encode('utf-8')
    en = lx.enabled_groups(raw); corrs = [c for c in lx.parse(raw) if en.get(c['group'], True)]
    digests = {m['attrs'].get('MaskDigest') for c in corrs for _, m in lx.leaves(c) if m['what'] == 'Mask/Image'}
    T = {d: v for d, v in tables(raw).items() if d in digests}
    return {**recipe, 'local': {'corrections': corrs, 'tables': T}}


def live(c):
    return c['active'] and bool(c['sliders'] or c['curves'])


def check(corrs):
    """Reasons the model cannot render these corrections (empty: renderable)."""
    out = []
    for c in corrs:
        if not live(c): continue
        for k, v in c['sliders'].items():
            if k in REFUSED_SLIDERS: out.append(f'{k}={v:g}: {REFUSED_SLIDERS[k]}')
            elif not (k in PARAM_TOOLS or k in PIX_ORDER or k in IDENTITY_AT_WORK or k in IGNORED or k in TONING): out.append(f'{k}: no local operator')
        for k in c['curves']:
            if k not in CURVE_MAP: out.append(f'local curve {k}: no operator')
        if c.get('point_colors'): out.append('LocalPointColors: no operator')
        if c['range'] and int(c['range'].get('Type', 0) or 0): out.append('legacy CorrectionRangeMask: no operator')
        for _, m in lx.leaves(c):
            w = m['what']
            if w not in ('Mask/Gradient', 'Mask/CircularGradient', 'Mask/Paint', 'Mask/Image', 'Mask/RangeMask', 'Mask/Aggregate'): out.append(f'mask {w}: no rasterizer')
            if w == 'Mask/RangeMask':
                t = int((m['range'] or {}).get('Type', 0) or 0)
                if t not in (1, 2): out.append(f'range mask Type {t}: no rasterizer')
                if t == 1 and len(((m['range'] or {}).get('PointModels') or [])) > 1: out.append('colour range with several points: unqualified (range_masks_v4)')
    return out


# ---------------------------------------------------------------- rasterizers
def _grid(H, W):
    return np.mgrid[0:H, 0:W].astype(np.float32)[::-1] + 0.5          # (x, y) pixel centres


def r_linear(a, H, W, M):
    x, y = _grid(H, W); zx, zy, fx, fy = (float(a[k]) for k in ('ZeroX', 'ZeroY', 'FullX', 'FullY'))
    dx, dy = (fx - zx) * W, (fy - zy) * H; n = dx * dx + dy * dy
    if n <= 1e-9: return np.zeros((H, W), np.float32)
    t = ((x - zx * W) * dx + (y - zy * H) * dy) / n
    return np.interp(t, M.lin_t, M.lin_w, left=0.0, right=1.0).astype(np.float32)


def r_radial(a, H, W, M):
    from radial_model import ellipse_px
    x, y = _grid(H, W); g = {k: float(a.get(k, 0.0)) for k in ('Left', 'Top', 'Right', 'Bottom', 'Angle')}
    (cx, cy), (ax, by), th = ellipse_px(g, W, H); c, s = math.cos(th), math.sin(th)
    u = (x - cx) * c + (y - cy) * s; v = -(x - cx) * s + (y - cy) * c
    rho = np.sqrt((u / max(ax, 1e-6)) ** 2 + (v / max(by, 1e-6)) ** 2)
    f = float(np.clip(float(a.get('Feather', 50.0)), 0, 100)); k = min(int(np.searchsorted(M.rad_f, f, 'right') - 1), len(M.rad_f) - 2); t = (f - M.rad_f[k]) / (M.rad_f[k + 1] - M.rad_f[k])
    prof = (1 - t) * M.rad_w[k] + t * M.rad_w[k + 1]
    return np.interp(rho, M.rad_rho, prof, left=1.0, right=0.0).astype(np.float32)


def _dab_profile(M, cw):
    cw = float(np.clip(cw, 0, 1)); k = min(int(np.searchsorted(M.dab_cw, cw, 'right') - 1), len(M.dab_cw) - 2); t = (cw - M.dab_cw[k]) / (M.dab_cw[k + 1] - M.dab_cw[k])
    return (1 - t) * M.dab_p[k] + t * M.dab_p[k + 1]


_KERN = {}


def _log_kernel(R, cw, op, M):
    """log(1 - op x dab_profile(d / R, cw)) on the dab's pixel footprint: the profile cached per rounded radius and
    hardness, the log per rounded opacity (flow tokens vary dab by dab)."""
    kp = (round(R * 4) / 4, round(cw, 2))
    if kp not in _KERN:
        prof = _dab_profile(M, cw); e = int(math.ceil(kp[0] * float(M.dab_d[-1]))); yy, xx = np.mgrid[-e:e + 1, -e:e + 1].astype(np.float32)
        if len(_KERN) > 4096: _KERN.clear()
        _KERN[kp] = (e, np.interp(np.hypot(xx, yy) / max(kp[0], 1e-3), M.dab_d, prof, right=0.0).astype(np.float32), {})
    e, P, logs = _KERN[kp]; ko = round(op * 512)
    if ko not in logs:
        if len(logs) > 600: logs.clear()
        logs[ko] = np.log1p(-np.clip(np.float32(ko / 512) * P, 0, 0.999999)).astype(np.float32)
    return e, logs[ko]


def paint_strokes(strokes, H, W, M):
    """A run of Mask/Paint strokes on one canvas from 0. Each dab moves w toward the stroke's MaskValue v by its opacity
    a: w <- w + a (v - w). Within a stroke v is fixed, so the dabs compose to w <- v + (w - v) prod(1 - a_k), which is
    order-free: the log(1 - a) kernels are splatted (dab centres at the nearest pixel) and exponentiated once."""
    canvas = np.zeros((H, W), np.float32); L = float(max(H, W))
    for st in strokes:
        a = st['attrs']; r = float(a.get('Radius', 0.0) or 0.0); fl = float(a.get('Flow', 1.0)); val = float(st['value']); cw = float(a.get('CenterWeight', 0.0) or 0.0)
        S = np.zeros((H, W), np.float32); any_ = False; last_m = None
        def dab(px, py):
            nonlocal any_
            R = r * L; e, K = _log_kernel(R, cw, float(np.interp(fl, M.flow_f, M.flow_a)), M)
            cx, cy = int(round(px - 0.5)), int(round(py - 0.5)); x0, y0, x1, y1 = cx - e, cy - e, cx + e + 1, cy + e + 1
            X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if X0 >= X1 or Y0 >= Y1: return
            S[Y0:Y1, X0:X1] += K[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; any_ = True
        for d in st['dabs']:
            if d[0] == 'r': r = float(d[1]); continue
            if d[0] == 'f': fl = float(d[1]); continue
            if d[0] == 'h': cw = float(d[1]); continue          # hardness token, read as CenterWeight (not measured)
            if r <= 0: continue
            if d[0] == 'd': dab(float(d[1]) * W, float(d[2]) * H); last_m = None
            elif d[0] == 'M':                                     # path point: dabs every quarter radius along the path,
                px, py = float(d[1]) * W, float(d[2]) * H        # the spacing of the recorded 'd' strokes (not measured)
                if last_m is None: dab(px, py)
                else:
                    seg = math.hypot(px - last_m[0], py - last_m[1]); n = max(1, int(math.ceil(seg / max(0.25 * r * L, 0.5))))
                    for k in range(1, n + 1): dab(last_m[0] + (px - last_m[0]) * k / n, last_m[1] + (py - last_m[1]) * k / n)
                last_m = (px, py)
        if any_: canvas = val + (canvas - val) * np.exp(S)
    return canvas.astype(np.float32)


def r_lumrange(rng, image):
    """Luminance range: trapezoid of LumRange (a b c d) over the before image's L*/100 (MKL4: the coordinate is L*/100
    within 0.011 MAD)."""
    import recipe_renderer as rr
    a, b, c, d = (float(v) for v in str(rng.get('LumRange', '0 0 1 1')).split())
    x = (rr.rgb_to_lab(np.clip(image, 0, 1))[..., 0] / 100).astype(np.float32)
    lo = np.ones_like(x) if b <= a else np.clip((x - a) / (b - a), 0, 1)
    hi = np.ones_like(x) if d <= c else np.clip((d - x) / (d - c), 0, 1)
    return np.minimum(lo, hi)


def r_colourrange(comp, image):
    import range_masks_v4 as rv
    u8 = np.clip(np.round(np.clip(image, 0, 1) * 255), 0, 255).astype(np.uint8)
    import cv2
    H, W = u8.shape[:2]; k = 192 / max(H, W); stats = cv2.resize(u8, (max(1, round(W * k)), max(1, round(H * k))), interpolation=cv2.INTER_LINEAR) if k < 1 else u8
    return rv.weight_map(comp['range_xml'], u8, colour_space='srgb', statistics_rgb=stats)


def component(m, H, W, M, masks, tables, image):
    w = m['what']
    if w == 'Mask/Gradient': return r_linear(m['attrs'], H, W, M)
    if w == 'Mask/CircularGradient': return r_radial(m['attrs'], H, W, M)
    if w == 'Mask/Image':
        if not m['attrs'].get('MaskDigest') and m['attrs'].get('ErrorReason') is not None and masks.ai_fn is None:
            return np.zeros((H, W), np.float32)          # Lightroom found nothing to select (ErrorReason, no raster): the mask is empty
        r = masks.ai(m, tables, H, W)
        if r is None: raise ValueError(f"AI mask {m['attrs'].get('MaskDigest')}: no raster and no segmenter")
        return r
    if w == 'Mask/RangeMask':
        t = int((m['range'] or {}).get('Type', 0) or 0)
        if image is None: raise ValueError('range mask without the before image')
        img = image if image.shape[:2] == (H, W) else __import__('cv2').resize(image, (W, H), interpolation=__import__('cv2').INTER_AREA)
        return r_lumrange(m['range'], img) if t == 2 else r_colourrange(m, img)
    if w == 'Mask/Aggregate': return combine(m['children'], H, W, M, masks, tables, image)
    raise ValueError(f'mask {w}: no rasterizer')


def combine(comps, H, W, M, masks, tables, image):
    """Components in order: add = screen, subtract = w (1 - c); MaskInverted = 1 - c; runs of consecutive brush strokes
    paint one canvas (the run's first stroke sets its blend mode)."""
    w = None; i = 0; comps = [c for c in comps if c['active']]
    while i < len(comps):
        m = comps[i]
        if m['what'] == 'Mask/Paint':
            j = i
            while j < len(comps) and comps[j]['what'] == 'Mask/Paint': j += 1
            c = paint_strokes(comps[i:j], H, W, M); blend, inv = m['blend'], False; i = j
        elif m['what'] == 'Mask/Gradient' and m['inverted']:          # an inverted linear gradient runs Full -> Zero (MKL1: MAE 0.003; 1 - w: 0.055)
            a = m['attrs']; c = r_linear({**a, 'ZeroX': a['FullX'], 'ZeroY': a['FullY'], 'FullX': a['ZeroX'], 'FullY': a['ZeroY']}, H, W, M); blend, inv = m['blend'], False; i += 1
        else:
            c = component(m, H, W, M, masks, tables, image); blend, inv = m['blend'], m['inverted']; i += 1
        if inv: c = 1 - c
        if w is None: w = c if blend != 1 else np.zeros((H, W), np.float32)
        elif blend == 1: w = w * (1 - c)
        else: w = 1 - (1 - w) * (1 - c)
    return np.zeros((H, W), np.float32) if w is None else np.clip(w, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- the plan
class LocalPlan:
    def __init__(self, corrs, tables, M, masks):
        self.corrs = [c for c in corrs if live(c)]; self.tables, self.M, self.masks = tables, M, masks
        self._w = {}; self.receipt = {'corrections': len(self.corrs), 'identity_at_work': sorted({k for c in self.corrs for k in c['sliders'] if k in IDENTITY_AT_WORK}),
                                      'ignored': sorted({k for c in self.corrs for k in c['sliders'] if k in IGNORED}), 'stages': {}, 'seconds': {}}
        self.param = {PARAM_TOOLS[k][0]: k for c in self.corrs for k in c['sliders'] if k in PARAM_TOOLS}
        self.pix = [k for k in PIX_ORDER if any(k in c['sliders'] for c in self.corrs)]
        self.late = any(c['curves'] or any(k in TONING for k in c['sliders']) for c in self.corrs)

    def weights(self, H, W):
        """Per correction weight maps at (H, W) (rasterized at <= MASK_SIDE and upsampled)."""
        if (H, W) in self._w: return self._w[(H, W)]
        import cv2
        t0 = time.perf_counter(); k = min(1.0, MASK_SIDE / max(H, W)); h, w = max(1, round(H * k)), max(1, round(W * k))
        img = self.masks.image
        if img is not None and img.shape[:2] != (h, w): img = cv2.resize(np.asarray(img, np.float32), (w, h), interpolation=cv2.INTER_AREA)
        out = []
        for c in self.corrs:
            m = combine(c['masks'], h, w, self.M, self.masks, self.tables, img)
            out.append(m if (h, w) == (H, W) else cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR))
        self._w[(H, W)] = out; self.receipt['seconds'][f'masks_{W}x{H}'] = round(time.perf_counter() - t0, 4)
        return out

    def pmap(self, slider, H, W):
        """P_s = sum_c CorrectionAmount x w_c x value (zero map when unused)."""
        P = np.zeros((H, W), np.float32)
        for c, w in zip(self.corrs, self.weights(H, W)):
            v = c['sliders'].get(slider)
            if v: P += np.float32(float(c['amount']) * float(v)) * w
        return P

    def extend_run(self, run, s):
        """Insert the stages the local corrections need: a per-pixel pass for each param tool the recipe lacks globally
        (at its recipe_renderer.STAGES place), 'local_pix' after the last global wb/profile/calibration/Exposure/
        Highlights/Shadows stage, 'local_late' after the global curves (or before the first later colour/detail stage)."""
        import recipe_renderer as rr
        order = [st.name for st in rr.STAGES]; pos = lambda n: order.index(n) if n in order else len(order)
        for name in self.param:
            if any(st.name == name for st in run): continue
            i = next((k for k, st in enumerate(run) if st.name != 'contrast' and pos(st.name) > pos(name)), len(run)); run.insert(i, rr.STAGE[name])
        def after(names, fallback):
            idx = [k for k, st in enumerate(run) if st.name in names]
            if idx: return idx[-1] + 1
            return next((k for k, st in enumerate(run) if st.name in fallback), len(run))
        if self.pix:
            run.insert(after(PIX_STAGE_AFTER, [st.name for st in run]), rr.Stage('local_pix', (), lambda s: True, None, lambda m: None, basis='jpath_masks: pixelwise local operators'))
        if self.late:
            run.insert(after(LATE_STAGE_AFTER, ('hsl', 'bw', 'grade', 'nr_luminance', 'nr_colour', 'sharpen', 'vignette', 'grain')),
                       rr.Stage('local_late', (), lambda s: True, None, lambda m: None, basis='jpath_masks: local curves and toning'))
        return run

    # ---- per-pixel slider passes (Highlights, Shadows, Clarity, Texture, Dehaze)
    def param_effect(self, st, inp, s, F, stage_effect):
        """The stage's Lab effect with the per-pixel slider g + 100 P(x): stage_effect at a few slider levels,
        piecewise linear in the slider per pixel (exact for the linear and kernel members, whose curves are slider
        tents)."""
        import recipe_renderer as rr
        t0 = time.perf_counter(); slider = self.param[st.name]; key = PARAM_TOOLS[slider][1]; g = rr.num(s.get(key))
        H, W = inp.L.shape; V = np.clip(g + 100.0 * self.pmap(slider, H, W), -100, 100)
        lo, hi = float(V.min()), float(V.max()); n = int(min(PARAM_MAX_LEVELS, max(2, math.ceil((hi - lo) / PARAM_STEP) + 1)))
        lv = sorted({round(v, 4) for v in np.linspace(lo, hi, n)} | {round(g, 4)})
        E = []
        for u in lv:
            if abs(u) < 1e-9: E.append(None); continue
            E.append(stage_effect(st, inp, {**s, key: u, '_local': None}, F))
        zero = [np.zeros_like(inp.L) for _ in range(3)]; E = [e if e is not None else zero for e in E]
        if len(lv) == 1: out = [np.asarray(e) for e in E[0]]
        else:
            L_ = np.asarray(lv, np.float32); out = [np.zeros_like(inp.L) for _ in range(3)]
            for q, e in enumerate(E):                         # piecewise linear in the slider: hat weights per level
                if e is zero: continue
                h = hat(V, L_, q)
                for ch in range(3): out[ch] += h * e[ch]
        self.receipt['stages'][st.name] = {'levels': lv}; self.receipt['seconds'][st.name] = round(time.perf_counter() - t0, 4)
        return out

    # ---- the tone-stack map with local corrections inside the stack
    TS_MIN_UNMASKED = 0.2

    def tone_stack_pass(self, pre, out, s, F, step=4):
        """jpath_tone_stack.tone_joint_image with its statistics and chain curve read only from probe pixels outside
        every local mask: the map corrects the global tone stack, and local tone changes inside the stack would
        otherwise bend the photo's chain curve (MDEV1 22cc5ad9: 5.80 -> 8.11 to the final with the map at weight 0.78,
        5.80 without it). With fewer than TS_MIN_UNMASKED of the probe outside the masks the map is skipped (recorded).
        The table is applied to every pixel, as without local corrections."""
        import cv2
        import recipe_renderer as rr
        import jpath_tone_stack as ts
        m = F.tone_stack
        if not m.active(s): return out
        H, W = out.shape[:2]; k = max(1, round(step * max(H, W) / 512))
        free = np.ones((H, W), bool)
        for w in self.weights(H, W): free &= w <= 0.01
        f = free[::k, ::k]; share = float(f.mean()); self.receipt['stages']['tone_stack'] = {'unmasked_probe_share': round(share, 3)}
        if share < self.TS_MIN_UNMASKED:
            self.receipt['stages']['tone_stack']['skipped'] = True; return out
        rl = lambda x: rr.rgb_to_lab(x.astype(np.float64))
        th = m.table(s, rl(ts.probe(out, k)[f]), rl(ts.probe(pre, k)[f]))
        if not th.any(): return out
        c = np.clip(out, 0, 1).astype(np.float32); lab = cv2.cvtColor(c, cv2.COLOR_RGB2Lab)
        I = (cv2.cvtColor(np.clip(pre, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab) if m.index == 'pre' else lab)[..., 0]
        tk = lambda T: np.interp(I, ts.XK, T).astype(np.float32); g = tk(th[ts.K:])
        E = np.stack([tk(th[:ts.K]), lab[..., 1] * g, lab[..., 2] * g], -1); back = lambda L: cv2.cvtColor(L, cv2.COLOR_Lab2RGB)
        return (out + (back(lab + E) - back(lab))).astype(np.float32)

    # ---- pixelwise local operators and late blends
    def apply(self, name, x, s, ctx, F):
        import recipe_renderer as rr
        import jpath_fast as jf
        t0 = time.perf_counter(); c = np.clip(x, 0, 1).astype(np.float32); H, W = c.shape[:2]
        if name == 'local_pix':
            info = {}; I = jf._jo().identity().astype(np.float32); Ps = {sl: self.pmap(sl, H, W) for sl in self.pix}
            sel = np.zeros((H, W), bool)
            for P in Ps.values(): sel |= P != 0
            y = c.copy(); yi = c[sel]                                   # only masked pixels: (N, 3)
            if not sel.any(): self.receipt['stages']['local_pix'] = {'pixels': 0}; return x
            for sl in self.pix:
                P = Ps[sl][sel]; lv, D = self.M.ladder(sl); L_ = np.asarray(lv, np.float32); lim = float(min(-L_[0], L_[-1]))
                # beyond the measured ladder (stacked corrections, |P| > lim): ceil(|P| / lim) equal steps, composed
                # (E(a + b) ~ E(b) o E(a) on the colour cube: ~1 dE00 against effects of 25-34)
                k = np.maximum(1, np.ceil(np.abs(P) / lim - 1e-6)).astype(np.int32)
                info[sl] = {'range': [round(float(P.min()), 4), round(float(P.max()), 4)], 'steps': int(k.max())}
                for j in range(int(k.max())):
                    act = None if j == 0 and k.max() == 1 else k > j
                    Pj = P if act is None else (P / k)[act]; yj = yi if act is None else yi[act]
                    idx = np.clip(np.searchsorted(L_, Pj, 'right') - 1, 0, len(lv) - 2); tt = ((Pj - L_[idx]) / (L_[idx + 1] - L_[idx])).astype(np.float32)[:, None]
                    q0, q1 = int(idx.min()), int(idx.max()) + 1; out = np.zeros_like(yj)
                    for q in range(q0, q1 + 1):
                        h = hat(Pj, L_, q)[:, None]; out += h * (yj if lv[q] == 0 else jf.lut_points(yj, (I + D[q]).astype(np.float32)))
                    out = np.clip(out, 0, 1).astype(np.float32)
                    if act is None: yi = out
                    else: yi[act] = out
            y[sel] = yi; info['pixels'] = int(sel.sum())
            self.receipt['stages']['local_pix'] = info
        else:
            y = c.copy(); info = []
            for corr, w in zip(self.corrs, self.weights(H, W)):
                amt = float(corr['amount']); ww = np.clip(w * amt, 0, None)[..., None]
                if corr['curves']:
                    cur = {CURVE_MAP[k]: [tuple(int(round(v)) for v in p) for p in pts] for k, pts in corr['curves'].items()}
                    y2 = curve_op(y, cur, ctx); info.append('curve')
                    y = blend_linear(y, y2, ww)
                th, ts = corr['sliders'].get('LocalToningHue'), corr['sliders'].get('LocalToningSaturation')
                if ts:
                    y2 = np.clip(y + toning_delta(y, float(th or 0.0), float(ts), self.M), 0, 1); info.append('toning')
                    y = blend_linear(y, y2, ww)
            self.receipt['stages']['local_late'] = info
        self.receipt['seconds'][name] = round(time.perf_counter() - t0, 4)
        return x + (y - c)


def hat(v, levels, q):
    """The linear-interpolation weight of level q at values v (levels sorted; flat beyond the ends)."""
    e = np.zeros(len(levels), np.float32); e[q] = 1.0
    return np.interp(v, levels, e).astype(np.float32)


def blend_linear(a, b, w):
    import recipe_renderer as rr
    la, lb = rr.srgb_dec(a), rr.srgb_dec(b); return rr.srgb_enc(la + w * (lb - la)).astype(np.float32)


def curve_op(img, curves, ctx):
    """The global curve stage (recipe_renderer 'curves', = Lightroom's local curve at full mask: MKL4 0.00 dE00) on a
    33^3 grid, applied as a LUT."""
    import recipe_renderer as rr
    import jpath_fast as jf
    G = jf.grid(33); y = np.asarray(rr.STAGE['curves'].run(G[:, None, :].astype(np.float32), {'curves': curves}, ctx), np.float32)[:, 0, :]
    return jf.lut_image(np.clip(img, 0, 1).astype(np.float32), np.clip(y, 0, 1).reshape(33, 33, 33, 3).astype(np.float32))


def toning_delta(img, hue, sat, M):
    """The measured toning family (MKL4: 6 hues x saturation 0.5, 1 on the colour cube): circular in hue between 60-degree
    neighbours, linear in saturation from 0."""
    import jpath_fast as jf
    h = hue % 360; k0 = int(h // 60) * 60; k1 = (k0 + 60) % 360; th = (h - k0) / 60.0
    def at(hk):
        s = min(max(sat, 0.0), 1.0)
        if s <= 0.5: return (s / 0.5) * M.ops[f'toning:toning_h{hk}_s0.5']
        return M.ops[f'toning:toning_h{hk}_s0.5'] + (s - 0.5) / 0.5 * (M.ops[f'toning:toning_h{hk}_s1.0'] - M.ops[f'toning:toning_h{hk}_s0.5'])
    D = (1 - th) * at(k0) + th * at(k1)
    c = np.clip(img, 0, 1).astype(np.float32); return jf.lut_image(c, (jf._jo().identity() + D).astype(np.float32)) - c


def prepare(recipe, F, masks=None, before=None):
    """(recipe without the supported local elements, LocalPlan) when the recipe carries live local corrections the model
    renders; (recipe, None) when it carries none. Raises RenderError listing what cannot be rendered."""
    import recipe_renderer as rr
    loc = recipe.get('local') or {}; corrs = [c for c in loc.get('corrections', []) if live(c)]
    if not corrs: return recipe, None
    bad = check(corrs)
    M = LocalModel.find(F)
    if M is None: bad.append(f'no local model (local_manifest.json) in {getattr(F, "dir", None)} or ${LOCAL_DIR_ENV}')
    if bad: raise rr.RenderError('cannot render local adjustments:\n  ' + '\n  '.join(bad))
    masks = masks or MaskInput()
    if masks.image is None and before is not None: masks.image = np.asarray(before, np.float32)
    el = {k: v for k, v in (recipe.get('elements') or {}).items() if k not in GROUP_ELEMENT}
    return {**recipe, 'elements': el}, LocalPlan(corrs, loc.get('tables', {}), M, masks)
