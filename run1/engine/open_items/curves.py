"""Tone curves on a JPEG without Lightroom (point curve: analytic; parametric curve: tables fitted to Lightroom renders).

Point curve (crs:ToneCurvePV2012 + Red/Green/Blue): a cubic spline through the 0-255 points, applied per channel in
ProPhoto primaries with the sRGB transfer curve ("Melissa RGB"), master first, then the channel curves. On the
pilot photo this reproduces Lightroom's raw render to 0.4-1/255 per channel, against 3.7-15/255 in display sRGB
(curve_probe in the X-batch notes). Spline choice (natural cubic vs Hermite with averaged slopes) is checked on
the training renders by `curves.py check`.
Parametric curve (crs:Parametric*): dy(x~) = sum_r a_r(x~) v_r + b_r(x~) v_r|v_r| in the same space, x~ = x with
the three split points warped piecewise-linearly onto 25/50/75; tables a_r, b_r (64 bins) are fitted by
least squares to binned Lightroom raw-render curves of the X-batch training photos (`curves.py fit`).
"""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0, str(Path(__file__).resolve().parent))
from looks import TO_PP, srgb_dec, srgb_enc

PARAM = ['ParametricShadows', 'ParametricDarks', 'ParametricLights', 'ParametricHighlights']
SPLITS = ['ParametricShadowSplit', 'ParametricMidtoneSplit', 'ParametricHighlightSplit']
CURVES = ['ToneCurvePV2012', 'ToneCurvePV2012Red', 'ToneCurvePV2012Green', 'ToneCurvePV2012Blue']
NB = 64
FIT = Path(__file__).with_name('param_curve_fit.json')
SPLINE = os.environ.get('CURVE_SPLINE') or (json.loads(FIT.read_text()).get('spline', 'natural') if FIT.exists() else 'natural')


def to_melissa(u8): return srgb_enc(np.clip((srgb_dec(u8.astype(np.float64) / 255)) @ TO_PP[0].T, 0, None))
def from_melissa(m): return np.clip(np.round(srgb_enc(srgb_dec(np.clip(m, 0, 1)) @ np.linalg.inv(TO_PP[0]).T) * 255), 0, 255).astype(np.uint8)


def spline(points, kind=None):
    kind = kind or SPLINE
    pts = sorted({int(p[0]): int(p[1]) for p in points}.items())
    x = np.array([p[0] for p in pts], float) / 255; y = np.array([p[1] for p in pts], float) / 255
    if len(x) < 2: return lambda t: t
    if len(x) == 2: return lambda t: np.interp(t, x, y)
    if kind == 'pchip':
        from scipy.interpolate import PchipInterpolator
        f = PchipInterpolator(x, y)
    elif kind == 'clamped':
        f = CubicSpline(x, y, bc_type='not-a-knot')
    else:
        f = CubicSpline(x, y, bc_type='natural')
    return lambda t: np.where(t < x[0], y[0], np.where(t > x[-1], y[-1], f(np.clip(t, x[0], x[-1]))))


MASTER = json.loads(FIT.read_text()).get('master_mode', 'per_channel') if FIT.exists() else 'per_channel'
PP_Y = np.array([0.2880402, 0.7118741, 0.0000857])        # ProPhoto luminance weights


def rgbtone(m, f):
    """Hue-preserving curve (as the DNG reference applies a profile tone curve): the curve maps the largest and smallest
    channel, the middle one keeps its relative position between them."""
    mx = m.max(-1, keepdims=True); mn = m.min(-1, keepdims=True); fmx, fmn = f(mx), f(mn)
    with np.errstate(invalid='ignore', divide='ignore'): t = np.where(mx > mn, (m - mn) / (mx - mn), 0)
    return fmn + t * (fmx - fmn)


def apply_point(m, curves, master=None):
    """m: Melissa RGB in [0,1]; curves: name -> list of (x, y) in 0-255. Master curve first (per channel or
    hue-preserving, chosen on the training renders), then the R/G/B curves per channel."""
    master = master or MASTER
    if 'ToneCurvePV2012' in curves:
        f = spline(curves['ToneCurvePV2012'])
        if master == 'per_channel': out = f(m)
        elif master == 'rgbtone': out = rgbtone(m, f)
        elif master == 'lum':       # curve on the Melissa luminance, RGB scaled by the luminance ratio
            Y = np.clip(m @ PP_Y, 1e-6, None)[..., None]; out = m * (f(Y) / Y)
        else:                       # 'mix<k>': k * per-channel + (1 - k) * hue-preserving
            k = float(master[3:]); out = k * f(m) + (1 - k) * rgbtone(m, f)
        out = np.clip(out, 0, 1)
    else:
        out = m.copy()
    for c, name in enumerate(CURVES[1:]):
        if name in curves: out[..., c] = np.clip(spline(curves[name])(out[..., c]), 0, 1)
    return out


def warp(x, s):
    s1, s2, s3 = [v / 100 for v in s]
    return np.interp(x, [0, s1, s2, s3, 1], [0, 0.25, 0.5, 0.75, 1])


def basis(x, setting):
    """Design rows for the parametric model at Melissa values x: [a_r(bin) * v_r, b_r(bin) * v_r|v_r|] with linear
    interpolation between the NB bin centres."""
    v = np.array([float(setting.get(k) or 0) / 100 for k in PARAM])
    s = [float(setting.get(k) if setting.get(k) is not None else d) for k, d in zip(SPLITS, (25, 50, 75))]
    xt = warp(np.clip(x, 0, 1), s) * (NB - 1); i0 = np.clip(np.floor(xt).astype(int), 0, NB - 2); t = xt - i0
    W = np.zeros(x.shape + (NB,)); np.put_along_axis(W, i0[..., None], (1 - t)[..., None], -1)
    W1 = np.zeros_like(W); np.put_along_axis(W1, (i0 + 1)[..., None], t[..., None], -1); W += W1
    return np.concatenate([W[..., None, :] * v[:, None], W[..., None, :] * (v * np.abs(v))[:, None]], -2).reshape(x.shape + (8 * NB,))


def ramp_curve(setting, ramps):
    """Parametric curve from Lightroom grey-ramp measurements (XPR batch, default splits 25/50/75): per region the
    measured change at -100/-50/+50/+100, linear between levels and 0, summed over regions; non-default split points
    warp the input so the measured region boundaries land on them."""
    x = np.arange(256) / 255; y0 = np.array(ramps['noop']); dy = np.zeros(256)
    s = [float(setting.get(k) if setting.get(k) is not None else d) for k, d in zip(SPLITS, (25, 50, 75))]
    xw = warp(x, s)
    for r in PARAM:
        v = float(setting.get(r) or 0)
        if not v: continue
        lv = [-100, -50, 0, 50, 100]; v = float(np.clip(v, -100, 100)); i = max(j for j in range(4) if lv[j] <= v); t = (v - lv[i]) / 50
        D = lambda L: np.zeros(256) if L == 0 else np.array(ramps[f'{r}={L}']) - y0
        dy += np.interp(xw, x, (1 - t) * D(lv[i]) + t * D(lv[i + 1]))
    return x, np.clip(x + dy, 0, 1)


def apply_param(m, setting, coef=None):
    """The parametric curve is one 1D curve (same for R, G, B) applied in Melissa RGB: measured from grey ramps when
    available (param_curve_fit.json 'ramp'), else the fitted tables, tabulated and interpolated."""
    fit = json.loads(FIT.read_text())
    if 'ramp' in fit and coef is None:
        xs, ys = ramp_curve(setting, fit['ramp'])
    else:
        coef = coef if coef is not None else np.array(fit['coef'])
        xs = np.linspace(0, 1, 4096); ys = np.clip(xs + basis(xs, setting) @ coef, 0, 1)
    f = lambda v: np.interp(np.clip(v, 0, 1), xs, ys)
    return np.clip(apply_master(m, f), 0, 1)


def apply_master(m, f, master=None):
    """A master-type 1D curve f on Melissa RGB in the mode chosen on the training renders (per channel, hue-preserving
    or a mix)."""
    master = master or MASTER
    if master == 'per_channel': return f(m)
    if master == 'rgbtone': return rgbtone(m, f)
    if master == 'lum':
        Y = np.clip(m @ PP_Y, 1e-6, None)[..., None]; return m * (f(Y) / Y)
    k = float(master[3:]); return k * f(m) + (1 - k) * rgbtone(m, f)


def render(u8, setting, pp_lin=None):
    """uint8 sRGB in (or float linear ProPhoto via pp_lin, unclipped), uint8 sRGB out."""
    m = to_melissa(u8) if pp_lin is None else srgb_enc(np.clip(pp_lin, 0, None))
    if any(float(setting.get(k) or 0) for k in PARAM): m = apply_param(m, setting)
    if setting.get('curves'): m = apply_point(m, {k: v for k, v in setting['curves'].items()} if isinstance(setting['curves'], dict) else dict(setting['curves']))
    return from_melissa(m)


def parse_curves(curves):
    """Training settings store curves as [(name, '<rdf:li>x, y</rdf:li>...')] pairs; test settings as name -> points."""
    import re
    if isinstance(curves, dict): return curves
    return {name: [tuple(int(float(t)) for t in li.split(',')) for li in re.findall(r'<rdf:li>([^<]*)</rdf:li>', body)] for name, body in curves}


# ---------------- fitting / checking on the X batch ----------------
def _pairs(kinds, split='R'):
    from xtools_data import XBatch, open_rgb
    X = XBatch(os.environ.get('XTOOLS_MIRROR'))
    for b, a in (X.train if split == 'R' else X.test):
        rs = [j for j in X.renders(a, split) if j['tool'] in kinds and j['domain'] == 'raw']
        if not rs: continue
        n0 = to_melissa(np.asarray(open_rgb(X.noop(b, a, 'raw')).reduce(4)))
        for j in rs:
            o = np.asarray(open_rgb(X.out(j)).reduce(4))
            if o.shape != n0.shape: continue
            yield j, n0, to_melissa(o)


def fit():
    rows, ys, ws = [], [], []
    rng = np.random.default_rng(0)
    for j, n0, o in _pairs({'param'}):
        x, y = n0.reshape(-1), o.reshape(-1)
        sel = rng.choice(len(x), min(len(x), 60000), replace=False); x, y = x[sel], y[sel]
        # binned medians keep JPEG noise and clipped pixels from dominating
        bins = np.clip((x * 128).astype(int), 0, 127)
        for i in np.unique(bins):
            k = bins == i
            if k.sum() < 20: continue
            xm = float(np.median(x[k])); rows.append(basis(np.array([xm]), j['setting'])[0]); ys.append(float(np.median(y[k])) - xm); ws.append(np.sqrt(k.sum()))
    A, Y, Wt = np.array(rows), np.array(ys), np.array(ws)
    D = np.zeros((8 * (NB - 2), 8 * NB))     # second-difference smoothness per table
    for r in range(8):
        for i in range(NB - 2): D[r * (NB - 2) + i, r * NB + i: r * NB + i + 3] = [1, -2, 1]
    lam = 0.02 * Wt.mean()
    coef = np.linalg.lstsq(np.vstack([A * Wt[:, None], lam * D]), np.concatenate([Y * Wt, np.zeros(len(D))]), rcond=None)[0]
    resid = np.abs(A @ coef - Y).mean()
    fitd = json.loads(FIT.read_text()) if FIT.exists() else {}
    fitd.update({'nb': NB, 'n_points': len(Y), 'mean_abs_resid': round(float(resid), 5), 'coef': coef.round(6).tolist()})
    FIT.write_text(json.dumps(fitd))
    print('param curve fit', len(Y), 'points, resid', round(float(resid), 5))


def check():
    """Point-curve spline and master-curve mode chosen on the training renders (median |pred - Lightroom|, Melissa
    units); the choice is stored in param_curve_fit.json and used by apply_point."""
    global SPLINE
    res = {}
    for j, n0, o in _pairs({'curve_master', 'curve_rgb'}):
        cv = parse_curves(j['setting']['curves'])
        for kind in ('natural', 'pchip', 'clamped'):
            for master in ('per_channel', 'rgbtone', 'lum', 'mix0.25', 'mix0.5', 'mix0.75'):
                SPLINE = kind; res.setdefault((kind, master), []).append(float(np.abs(apply_point(n0, cv, master) - o).mean()))
        res.setdefault(('identity', ''), []).append(float(np.abs(n0 - o).mean()))
    summary = {f'{k[0]} {k[1]}'.strip(): round(float(np.median(v)), 6) for k, v in res.items()}
    best = min((k for k in res if k[0] != 'identity'), key=lambda k: np.median(res[k]))
    fit = json.loads(FIT.read_text()) if FIT.exists() else {}
    fit.update({'spline': best[0], 'master_mode': best[1], 'point_curve_check': summary, 'point_curve_renders': len(res[('identity', '')])})
    FIT.write_text(json.dumps(fit)); print(summary, '-> best', best)


if __name__ == '__main__':
    {'fit': fit, 'check': check}[sys.argv[1]]()
