"""Probe charts for identifying Lightroom's JPEG-path tools from controlled renders (system identification).

Extends lightcraft_repair_20261015/operator_identification_plan.txt (15 Oct, proposed, not executed) to JPEG input
(the RL domain) and to every global tool. Each chart is an exactly defined 8-bit sRGB image saved as a JPEG at
quality 100 with no chroma subsampling and an sRGB ICC profile; its intended pixels and layout are saved beside it.

  A  tone atlas: 8x8 tiles; 48 neutral tiles at linear (i/47)^2, 16 HSV colour tiles (plan section 2)
  B  A's tiles permuted (k <- (17k+23) mod 64): same histogram, new surroundings -> context dependence, halos
  C  haze: B in linear light mixed with airlight (.90,.95,1.00) by a vertical transmission ramp (plan section 2)
  D  held-out layout: ramp, coloured sinusoids, checker bands, a second haze (plan section 2, scaled)
  E  frequency: horizontal sine gratings of 13 periods (2-128 px) on mid grey -> Texture/Clarity/sharpening gain
  F  noise: flat patches at 4 grey levels x luminance/chroma noise of known sigma -> noise reduction
  G  colour: 24 hues x 4 saturations x 3 values + 12 neutrals -> WB (incremental), Vibrance/Saturation
  Half-size twins of A, B and E (A_h, B_h, E_h) test whether local radii scale with the image size.

Jobs (one no-op per chart, then single-tool ladders, held-out D levels, compositions) are Lightroom JPEG-path jobs
like jpath_batch's: the chart JPEG with the settings embedded (common.jpeg_packet), rendered by run_jobs.py.

Usage (Lightroom Mac, from open_items/):
  jpath_probes.py charts        -> WORK/charts/<id>.jpg, .npy, layout.json
  jpath_probes.py jobs [2]      -> JOBS/<id>_*.jpg, SSD/jobs/JPPROBE[2]_manifest.json  (2: the supplement, plan2)
  RENDER_TIMEOUT=600 python3 ../run_jobs.py JPPROBE_manifest.json
"""
import json, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

WORK = Path(os.environ.get('JPATH_PROBES_WORK', '/path/to/jpath_20261019/probes')).expanduser()   # the burner sets its own
TAG = 'JPPROBE'
S = 1536                                   # chart edge: the order of a corpus preview's long edge


def srgb_enc(v):
    v = np.clip(v, 0, 1); return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def srgb_dec(u):
    u = np.asarray(u, np.float64); return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)


def u8(enc):
    return np.clip(np.round(np.asarray(enc) * 255), 0, 255).astype(np.uint8)


def hsv(h, s, v):
    import colorsys
    return np.array(colorsys.hsv_to_rgb(h, s, v))


# ---------------------------------------------------------------- charts
def atlas_tiles():
    """64 tile colours in encoded sRGB (plan section 2: neutral linear (i/47)^2; HSV hue j/8, s .75, v .25/.75)."""
    t = [np.repeat(srgb_enc((i / 47) ** 2), 3) for i in range(48)]
    t += [hsv((j % 8) / 8, 0.75, 0.25 if j < 8 else 0.75) for j in range(16)]
    return np.array(t)


def atlas(size, perm=False):
    tiles = atlas_tiles(); n = size // 8; im = np.zeros((size, size, 3)); lay = []
    for k in range(64):
        src = (17 * k + 23) % 64 if perm else k
        r, c = divmod(k, 8); im[r * n:(r + 1) * n, c * n:(c + 1) * n] = tiles[src]
        lay.append({'tile': src, 'bbox': [c * n, r * n, (c + 1) * n, (r + 1) * n]})
    return u8(im), {'tiles': lay, 'tile_rgb': u8(tiles).tolist()}


def haze_of(im_u8, t, air):
    """I = t*J + (1-t)*A in linear light, J = the chart's linear pixels (plan chart C)."""
    J = srgb_dec(im_u8 / 255.0); return u8(srgb_enc(t[..., None] * J + (1 - t[..., None]) * np.asarray(air)))


def chart_c(size):
    b, lay = atlas(size, perm=True); y = np.arange(size)[:, None] * np.ones((1, size))
    return haze_of(b, 0.15 + 0.8 * y / (size - 1), (0.90, 0.95, 1.00)), {**lay, 'transmission': '0.15 + 0.8 * y / (size - 1)', 'air_linear': [0.90, 0.95, 1.00]}


def chart_d(size):
    q = size // 2; k = size / 256; x = np.arange(q)[None, :] * np.ones((q, 1)); yq = np.arange(q)[:, None] * np.ones((1, q))
    a = np.repeat(srgb_enc(((x + 0.5) / q) ** 2)[..., None], 3, -1)
    b = srgb_enc(np.stack([0.03 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * x / (31 * k))),
                           0.03 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * yq / (17 * k))),
                           0.03 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * (x + yq) / (47 * k)))], -1))
    band = np.minimum(yq // (q / 3), 2).astype(int); cells = np.array([2, 8, 32]) * k
    chk = ((x // cells[band]).astype(int) + (yq // cells[band]).astype(int)) % 2
    lv = np.array([0.02, 0.18, 0.70]); c = np.repeat(srgb_enc(np.where(chk, lv[2], np.where(band == 1, lv[1], lv[0])))[..., None], 3, -1)
    J = np.stack([x / (q - 1), np.where(((x // (8 * k)).astype(int) + (yq // (8 * k)).astype(int)) % 2, 0.60, 0.05), np.full_like(x, 0.18)], -1)
    t = 0.20 + 0.60 * x / (q - 1); d = srgb_enc(t[..., None] * J + (1 - t[..., None]) * np.array([0.80, 0.85, 0.90]))
    im = np.zeros((size, size, 3)); im[:q, :q], im[:q, q:], im[q:, :q], im[q:, q:] = a, b, c, d
    return u8(im), {'quadrants': {'ramp': [0, 0, q, q], 'sinusoids': [q, 0, size, q], 'checkers': [0, q, q, size], 'haze': [q, q, size, size]}}


PERIODS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def chart_e(size):
    """Horizontal sine gratings (vertical stripes) on linear-.18 grey, +/-24 code values, one band per period."""
    h = size // len(PERIODS); im = np.zeros((size, size)); x = np.arange(size); grey = srgb_enc(0.18) * 255; bands = []
    for i, p in enumerate(PERIODS):
        im[i * h:(i + 1) * h] = grey + 24 * np.sin(2 * np.pi * (x + 0.5) / p)
        bands.append({'period_px': p, 'rows': [i * h, (i + 1) * h]})
    im[len(PERIODS) * h:] = grey
    return np.repeat(np.clip(np.round(im), 0, 255).astype(np.uint8)[..., None], 3, -1), {'bands': bands, 'grey_code': float(grey), 'amplitude_code': 24}


def chart_f(size, seed=20261020):
    """4 grey levels (columns) x 4 noise kinds (rows): luminance sigma 3 and 8; chroma sigma 6; both."""
    rng = np.random.default_rng(seed); n = size // 4; im = np.zeros((size, size, 3)); cells = []
    levels = [0.02, 0.08, 0.18, 0.45]; kinds = [('lum', 3, 0), ('lum', 8, 0), ('chroma', 0, 6), ('both', 5, 5)]
    for r, (kind, sl, sc) in enumerate(kinds):
        for c, lv in enumerate(levels):
            base = srgb_enc(lv) * 255; L = rng.normal(0, 1, (n, n)) * sl
            ch = rng.normal(0, 1, (n, n, 3)) * sc; ch -= ch.mean(-1, keepdims=True)          # zero-mean across channels
            im[r * n:(r + 1) * n, c * n:(c + 1) * n] = base + L[..., None] + ch
            cells.append({'level_linear': lv, 'kind': kind, 'sigma_lum': sl, 'sigma_chroma': sc, 'bbox': [c * n, r * n, (c + 1) * n, (r + 1) * n]})
    return np.clip(np.round(im), 0, 255).astype(np.uint8), {'cells': cells, 'seed': seed}


def chart_g(size):
    """24 hues x 4 saturations x 3 values (288) + 12 neutrals, 20 x 15 tiles."""
    cols, rows = 20, 15; n = size // cols; im = np.full((rows * n, size, 3), 0.5); tiles = []
    specs = [(h / 24, s, v) for v in (0.35, 0.6, 0.85) for s in (0.25, 0.5, 0.75, 1.0) for h in range(24)]
    specs += [(0, 0, float(srgb_enc((i / 11) ** 2))) for i in range(12)]
    for k, (h, s, v) in enumerate(specs):
        r, c = divmod(k, cols); rgb = hsv(h, s, v); im[r * n:(r + 1) * n, c * n:(c + 1) * n] = rgb
        tiles.append({'hsv': [h, s, v], 'rgb': u8(rgb).tolist(), 'bbox': [c * n, r * n, (c + 1) * n, (r + 1) * n]})
    return u8(im), {'tiles': tiles}


CONTEXTS = {   # probe set 3: field (top 1408 px) in linear light; strip_max caps the strip (K7: no bright pixel at all)
    'K1': {'field': 'uniform', 'level': 0.05}, 'K2': {'field': 'uniform', 'level': 0.18}, 'K3': {'field': 'uniform', 'level': 0.5},
    'K4': {'field': 'uniform', 'level': 0.9}, 'K5': {'field': 'split', 'level': (0.05, 0.9)}, 'K6': {'field': 'ramp'},
    'K7': {'field': 'uniform', 'level': 0.18, 'strip_max': 0.5}, 'K8': {'field': 'uniform', 'level': 0.18, 'white_patch': 0.05}}


def context_chart(spec, size=S, strip_h=128):
    """A measurement strip (A's 64 tile colours, 24 px each, bottom strip_h rows) under a field with a controlled
    histogram. Global tools act pixelwise, so the strip reads each tool's curve given that image's statistics."""
    tiles = atlas_tiles(); h = size - strip_h; im = np.zeros((size, size, 3)); w = size // 64
    if spec['field'] == 'uniform': im[:h] = srgb_enc(spec['level'])
    elif spec['field'] == 'split': im[:h, :size // 2] = srgb_enc(spec['level'][0]); im[:h, size // 2:] = srgb_enc(spec['level'][1])
    elif spec['field'] == 'ramp': im[:h] = srgb_enc(np.linspace(0, 1, h))[:, None, None]
    if spec.get('white_patch'):
        a = int(round((spec['white_patch'] * h * size) ** 0.5)); im[:a, :a] = 1.0
    cap = spec.get('strip_max'); lay = []
    for k in range(64):
        c = tiles[k] if cap is None else srgb_enc(srgb_dec(tiles[k]) * cap)
        im[h:, k * w:(k + 1) * w] = c; lay.append({'tile': k, 'bbox': [k * w, h, (k + 1) * w, size]})
    return u8(im), {'tiles': lay, 'tile_rgb': u8([tiles[k] if cap is None else srgb_enc(srgb_dec(tiles[k]) * cap) for k in range(64)]).tolist(), 'context': spec}


def step_chart(size, lo, hi):
    """Probe set 4: one vertical step edge, left lo / right hi (linear light) -> a local tool's full kernel profile."""
    im = np.zeros((size, size, 3)); im[:, :size // 2] = srgb_enc(lo); im[:, size // 2:] = srgb_enc(hi)
    return u8(im), {'step': {'x': size // 2, 'lo_linear': lo, 'hi_linear': hi}}


DISC_R = (8, 16, 32, 64, 128, 256)


def disc_chart(size, bg, fg):
    """Probe set 4: discs of radius DISC_R (px at 1536) on a flat background -> dependence on region size."""
    im = np.full((size, size, 3), srgb_enc(bg)); yy, xx = np.mgrid[0:size, 0:size]; discs = []
    centres = [(256, 256), (768, 256), (1280, 256), (256, 900), (768, 900), (1250, 1180)]
    for r, (cx, cy) in zip(DISC_R, centres):
        im[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = srgb_enc(fg); discs.append({'r': r, 'centre': [cx, cy]})
    return u8(im), {'discs': discs, 'bg_linear': bg, 'fg_linear': fg}


AMPS, APERIODS = (6, 12, 24, 48, 96), (8, 32, 128)


def amp_chart(size):
    """Probe set 4: gratings at 3 periods x 5 amplitudes (codes) on linear-.18 grey -> contrast-dependent detail gain."""
    im = np.full((size, size), srgb_enc(0.18) * 255); h = size // (len(AMPS) * len(APERIODS)); x = np.arange(size); bands = []
    for i, (p, a) in enumerate((p, a) for p in APERIODS for a in AMPS):
        im[i * h:(i + 1) * h] = srgb_enc(0.18) * 255 + a * np.sin(2 * np.pi * (x + 0.5) / p); bands.append({'period_px': p, 'amplitude_code': a, 'rows': [i * h, (i + 1) * h]})
    return np.repeat(np.clip(np.round(im), 0, 255).astype(np.uint8)[..., None], 3, -1), {'bands': bands}


def charts():
    out = {k: context_chart(v) for k, v in CONTEXTS.items()}
    out.update({'S1': step_chart(S, 0.05, 0.6), 'S1_h': step_chart(S // 2, 0.05, 0.6), 'S2': step_chart(S, 0.18, 0.9),
                'Q1': disc_chart(S, 0.18, 0.7), 'Q2': disc_chart(S, 0.6, 0.02), 'E2': amp_chart(S)})
    a, la = atlas(S); b, lb = atlas(S, True); ah, lah = atlas(S // 2); bh, lbh = atlas(S // 2, True); e, le = chart_e(S)
    out.update({'A': (a, la), 'B': (b, lb), 'C': chart_c(S), 'D': chart_d(S), 'E': (e, le), 'F': chart_f(S), 'G': chart_g(S),
                'A_h': (ah, lah), 'B_h': (bh, lbh), 'E_h': chart_e(S // 2)})
    return out


def save_charts():
    from PIL import Image, ImageCms
    d = WORK / 'charts'; d.mkdir(parents=True, exist_ok=True); icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes(); lay = {}
    for cid, (im, meta) in charts().items():
        Image.fromarray(im).save(d / f'{cid}.jpg', 'JPEG', quality=100, subsampling=0, icc_profile=icc)
        np.save(d / f'{cid}.npy', im); lay[cid] = {**meta, 'size': [im.shape[1], im.shape[0]]}
        back = np.asarray(Image.open(d / f'{cid}.jpg').convert('RGB'), np.int16)
        lay[cid]['jpeg_max_code_error'] = int(np.abs(back - im).max()); lay[cid]['jpeg_mean_code_error'] = round(float(np.abs(back - im).mean()), 3)
    (d / 'layout.json').write_text(json.dumps(lay, indent=1))
    for cid, m in lay.items(): print(cid, m['size'], 'JPEG q100 error mean/max', m['jpeg_mean_code_error'], m['jpeg_max_code_error'])


# ---------------------------------------------------------------- jobs
TONE = ('Exposure2012', 'Contrast2012', 'Highlights2012', 'Shadows2012', 'Whites2012', 'Blacks2012')
L100 = (-100, -50, -25, 25, 50, 100)
EXPO = (-3, -2, -1, -0.5, 0.5, 1, 2, 3)


def plan():
    """[(chart, label, attrs)]: no-ops, ladders, scale twins, held-out D levels, compositions, two repeats."""
    J = [(c, 'noop', {}) for c in ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'A_h', 'B_h', 'E_h')]
    for c in ('A', 'B'):
        J += [(c, 'Exposure2012', {'Exposure2012': v}) for v in EXPO]
        J += [(c, k, {k: v}) for k in TONE[1:] for v in L100]
        J += [(c, k, {k: v}) for k in ('Texture', 'Clarity2012') for v in (-100, -50, 50, 100)]
    J += [(c, k, {k: v}) for c in ('A_h', 'B_h') for k in TONE[1:] for v in (-100, 100)]
    J += [(c, 'Dehaze', {'Dehaze': v}) for c in ('A', 'B', 'C') for v in (-100, -50, -25, 25, 50, 100)]
    J += [('E', k, {k: v}) for k in ('Texture', 'Clarity2012') for v in (-100, -50, 50, 100)]
    J += [('E_h', k, {k: v}) for k in ('Texture', 'Clarity2012') for v in (-100, 100)]
    sh = lambda s, r=1.0, d=25, m=0: {'Sharpness': s, 'SharpenRadius': r, 'SharpenDetail': d, 'SharpenEdgeMasking': m}
    J += [('E', 'sharpen', sh(s)) for s in (25, 50, 100, 150)] + [('E', 'sharpen', sh(100, r)) for r in (0.5, 2.0, 3.0)]
    J += [('E', 'sharpen', sh(100, 1.0, d)) for d in (0, 50, 100)] + [('E', 'sharpen', sh(100, 1.0, 25, m)) for m in (50, 100)]
    J += [('F', 'LuminanceSmoothing', {'LuminanceSmoothing': v}) for v in (10, 25, 50, 75, 100)]
    J += [('F', 'ColorNoiseReduction', {'ColorNoiseReduction': v}) for v in (10, 25, 50, 100)]
    J += [('G', 'wb', {'WhiteBalance': 'Custom', 'IncrementalTemperature': t, 'IncrementalTint': 0}) for t in (-60, -40, -20, -10, 10, 20, 40, 60)]
    J += [('G', 'wb', {'WhiteBalance': 'Custom', 'IncrementalTemperature': 0, 'IncrementalTint': t}) for t in (-60, -40, -20, -10, 10, 20, 40, 60)]
    J += [('G', 'wb', {'WhiteBalance': 'Custom', 'IncrementalTemperature': t, 'IncrementalTint': n}) for t, n in ((30, 30), (30, -30), (-30, 30), (-30, -30))]
    J += [('G', k, {k: v}) for k in ('Vibrance', 'Saturation') for v in (-100, -50, 50, 100)]
    J += [('D', k, {k: v}) for k in TONE[1:] + ('Dehaze', 'Texture', 'Clarity2012') for v in (-25, 25)] + [('D', 'Exposure2012', {'Exposure2012': v}) for v in (-0.5, 0.5)]
    J += [('D', 'combo', s) for s in ({'Exposure2012': 0.5, 'Contrast2012': 30}, {'Exposure2012': -0.7, 'Shadows2012': 60},
                                      {'Highlights2012': -60, 'Whites2012': 30}, {'Shadows2012': 50, 'Blacks2012': -30},
                                      {'Contrast2012': 40, 'Dehaze': 30},
                                      {'Exposure2012': 0.3, 'Contrast2012': 20, 'Highlights2012': -50, 'Shadows2012': 40, 'Whites2012': 20, 'Blacks2012': -20})]
    J += [('A', 'repeat_noop', {}), ('A', 'repeat_Exposure2012', {'Exposure2012': 1})]       # determinism (plan section 3)
    return J


def plan2():
    """Supplement after the first analysis (20 Oct): the 300-colour chart G under every tone tool (Whites -/Blacks +
    follow no simple colour rule on A's 16 colour tiles), and off-grid levels on A to test interpolation in the slider."""
    J = [('G', 'Exposure2012', {'Exposure2012': v}) for v in (-3, -1, 1, 3)]
    J += [('G', k, {k: v}) for k in TONE[1:] for v in (-100, -50, 50, 100)]
    J += [('A', 'Exposure2012', {'Exposure2012': v}) for v in (-2.5, -1.5, 1.5, 2.5)]
    J += [('A', k, {k: v}) for k in TONE[1:] for v in (-75, 75)]
    return J


def plan3():
    """Probe set 3 (20 Oct): which image statistics do the adaptive tools read? The same strip under eight fields."""
    J = []
    for c in CONTEXTS:
        J += [(c, 'noop', {}), (c, 'Exposure2012', {'Exposure2012': 1})]
        J += [(c, 'Whites2012', {'Whites2012': v}) for v in (-100, -50, 50, 100)]
        J += [(c, k, {k: v}) for k in ('Contrast2012', 'Blacks2012', 'Highlights2012', 'Shadows2012') for v in (-100, 100)]
    return J


def plan4():
    """Probe set 4 (20 Oct): kernel profiles and region-size dependence of the local tools; contrast dependence of detail."""
    J = []
    for c in ('S1', 'S1_h', 'S2', 'Q1', 'Q2'):
        J += [(c, 'noop', {})] + [(c, k, {k: v}) for k in ('Highlights2012', 'Shadows2012', 'Clarity2012', 'Dehaze') for v in (-100, 100)]
    J += [('E2', 'noop', {})] + [('E2', k, {k: v}) for k in ('Texture', 'Clarity2012') for v in (-100, 100)]
    J += [('E2', 'sharpen', {'Sharpness': 100, 'SharpenRadius': 1.0, 'SharpenDetail': 25, 'SharpenEdgeMasking': m}) for m in (0, 50)]
    return J


def plan5():
    """Probe set 5 (20 Oct): the XC 25^3 colour chart (charts.py, unchanged) under the global tone tools -> one measured
    JPEG-path colour LUT per level. Exact for global, non-adaptive tools (Exposure, Whites -, Blacks, WB); Contrast and
    Whites + are image-adaptive, so their LUTs hold for this chart's histogram only (reference)."""
    J = [('XC25', 'noop', {})]
    J += [('XC25', 'Exposure2012', {'Exposure2012': v}) for v in (-3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3)]
    J += [('XC25', 'Whites2012', {'Whites2012': v}) for v in (-100, -75, -50, -25, 25, 50, 75, 100)]
    J += [('XC25', 'Blacks2012', {'Blacks2012': v}) for v in (-100, -75, -50, -25, 25, 50, 75, 100)]
    J += [('XC25', 'Contrast2012', {'Contrast2012': v}) for v in (-100, -50, -25, 25, 50, 100)]
    J += [('XC25', 'wb', {'WhiteBalance': 'Custom', 'IncrementalTemperature': t, 'IncrementalTint': n})
          for t in (-60, -40, -20, -10, 0, 10, 20, 40, 60) for n in (-60, -30, 0, 30, 60) if (t, n) != (0, 0)]
    return J


WB_T = (-100, -80, -60, -40, -20, -10, 0, 10, 20, 40, 60, 80, 100)
WB_N = (-100, -80, -60, -30, 0, 30, 60, 80, 100)


def plan6():
    """Probe set 6 (20 Oct): the XC chart under incremental WB filling the full 13 x 9 temperature x tint rectangle to
    +-100 (set 5 measured the +-60 core); recipes reach ~+-100 and DEV refused tint 61."""
    done = {(t, n) for t in (-60, -40, -20, -10, 0, 10, 20, 40, 60) for n in (-60, -30, 0, 30, 60)}
    return [('XC25', 'wb', {'WhiteBalance': 'Custom', 'IncrementalTemperature': t, 'IncrementalTint': n}) for t in WB_T for n in WB_N if (t, n) not in done]


WB_REMEASURE = ((-100, 30), (-100, 60), (-100, 80), (-100, 100), (-80, 60), (-80, 80), (-80, 100), (-60, 60), (-60, 80), (-60, 100),
                (-40, 80), (-40, 100))          # = jpath_ops.WB_BAD
WB_CONTROLS = ((-100, 0), (-80, 30), (-60, 30), (-40, 60), (-20, 100))   # each row's last good point, and a good corner point


def plan7():
    """Probe set 7 (rendered 22 Oct on the burner; it reproduced set 6 exactly, so the corner is Lightroom's own behaviour and
    jpath_ops.WB_REPAIR stays on, see wb_set7.py): re-measure the 12 set-6 WB points that render neutrals yellow-green where
    their neighbours are blue-magenta (jpath_ops.WB_BAD), with a no-op and five good set-6 points as controls (they must
    reproduce set 6). jpath_ops.build reads set 7 after set 6; its keys equal set 6's, so the build is unchanged
    (JPATH_PROBE_FINDINGS_20261019.md, "RL-safety fixes")."""
    return [('XC25', 'noop', {})] + [('XC25', 'wb', {'WhiteBalance': 'Custom', 'IncrementalTemperature': t, 'IncrementalTint': n})
                                     for t, n in WB_REMEASURE + WB_CONTROLS]


def fmt_attrs(attrs):
    import jpath_batch as jb
    return {k: jb.fmt(k, float(v)) if not isinstance(v, str) else v for k, v in attrs.items()}


def jobs(which=''):
    from common import SSD, jpeg_packet
    import jpath_batch as jb
    import whole_recipe_check as wr
    tag = TAG + which; mp = SSD / 'jobs' / f'{tag}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists')
    jd = WORK / 'jobs'; jd.mkdir(parents=True, exist_ok=True); man = []
    src = {} if which in ('5', '6', '7') else {c: (WORK / 'charts' / f'{c}.jpg').read_bytes() for c in charts()}   # sets 5-7 use XC25 only
    if which in ('5', '6', '7'):
        (WORK / 'charts').mkdir(parents=True, exist_ok=True)
        import charts as xc
        cp = WORK / 'charts' / 'XC25.jpg'          # an existing chart file wins: set 7 must reuse set 6's exact bytes (sha 9e5f5831...)
        if cp.exists(): data = cp.read_bytes()
        else: data, side = xc.chart(); cp.write_bytes(data)
        src['XC25'] = data
    for i, (c, label, attrs) in enumerate({'2': plan2, '3': plan3, '4': plan4, '5': plan5, '6': plan6, '7': plan7}.get(which, plan)()):
        a = fmt_attrs(attrs); data, _, mode = jpeg_packet(src[c], jb.packet(a, ''))
        p = jd / f'{tag}_{i:03d}_{c}_{label}.jpg'; p.write_bytes(data)
        man.append({'job': p.name, 'path': str(p), 'chart': c, 'tool': label, 'setting': a, 'xmp_storage': mode, 'input_sha256': wr.sha(data),
                    'chart_sha256': wr.sha(src[c])})
    mp.write_text(json.dumps({'tag': tag, 'jobs': man}, indent=1))
    from collections import Counter
    print(len(man), 'probe jobs;', dict(Counter(j['chart'] for j in man)), f'{sum(Path(j["path"]).stat().st_size for j in man) / 2**20:.0f} MiB')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'jobs': jobs(sys.argv[2] if len(sys.argv) > 2 else '')
    else: {'charts': save_charts}.get(cmd, lambda: sys.exit(__doc__))()
