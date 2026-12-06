"""One program that applies a whole translated recipe to a before JPEG with the existing JPEG-path operators.

Every operator in open_items/ was fitted and scored alone, on an unedited before JPEG. This module chains them:

  carrier      float32 extended-range sRGB (values may leave [0, 1] between stages). In float this holds the same
               information as Lightroom's linear ProPhoto working space; stages that need linear light or ProPhoto
               convert locally. The before JPEG is read exactly as the operators were fitted (read_before: clipped to
               sRGB, 8 bits); after that nothing is rounded to 8 bits until the end.
  learned ops  were trained on in-range 8-bit inputs, so each one sees the clipped image and its change is added back
               onto the unclipped carrier: out = x + (op(clip(x)) - clip(x)). Above white they act as if the pixel
               were exactly white.
  order        STAGES below: Lightroom's internal order is not public; this is an assumption to revisit after the
               whole-recipe check.
  fail closed  a recipe that needs anything without a working operator (local masks, heal, lens blur, Point Color,
               noise reduction, profile swaps, a missing model, a slider outside the fitted levels) raises
               RenderError listing every problem, unless the caller opts into skipping or clamping, which the receipt
               then records.

Recipe format (recipe.json): {"settings": {crs field: value, "curves": {name: [[x, y], ...]}},
  "wb": {"delta_mired": .., "delta_tint": ..}, "look": null | {"name": .., "apply": ..}, "look_xml": null | "<crs:Look>..",
  "elements": {element: count}, "notes": [...]}. `recipe_from_translation` builds it from translate.translate()'s
output (settings = its lr_jpeg XMP, so Sharpness / ColorNoiseReduction are increases over the before state).

Usage:
  recipe_renderer.py doctor [--models cfg.json]            which stages can run on this machine, and why not
  recipe_renderer.py render BEFORE.jpg RECIPE.json OUT.png [--clamp] [--skip-unsupported] [--max-side N]
  recipe_renderer.py coverage [XMP_GLOB] [--out cov.json]   tool usage and renderability over raw recipe XMPs
  recipe_renderer.py replicate [--out rep.json] [--stages a,b] [--clip-before]   each stage alone on the X test photos vs published rows
  recipe_renderer.py check-exposure [--out exp.json]        analytic Exposure on the O batch (8 photos, +/-1 EV)
"""
import glob, hashlib, io, json, math, os, re, sys, time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

# ---------------------------------------------------------------- colour
M_SRGB = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])   # skimage
WHITE = np.array([0.95047, 1.0, 1.08883])
M_SRGB_INV = np.linalg.inv(M_SRGB)
P3_TO_SRGB = np.array([[1.2249401, -0.2249404, 0.0], [-0.0420569, 1.0420571, 0.0], [-0.0196376, -0.0786361, 1.0982735]])   # xtools_data


def srgb_dec(v):
    a = np.abs(v); return np.sign(v) * np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)


def srgb_enc(v):
    a = np.abs(v); return np.sign(v) * np.where(a > 0.0031308, 1.055 * a ** (1 / 2.4) - 0.055, 12.92 * a)


def rgb_to_lab(rgb):
    """sRGB (any range) -> CIELAB D65, the constants of skimage.color.rgb2lab (exact for in-range input)."""
    xyz = srgb_dec(np.asarray(rgb, np.float64)) @ M_SRGB.T / WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab):
    """Inverse of rgb_to_lab, without clipping."""
    fy = (lab[..., 0] + 16) / 116; f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 0.2068966, f ** 3, (f - 16 / 116) / 7.787) * WHITE
    return srgb_enc(xyz @ M_SRGB_INV.T)


def to_u8(x):
    return np.clip(np.round(np.clip(x, 0, 1) * 255), 0, 255).astype(np.uint8)


def read_before(src, gamut='clip'):
    """A before JPEG as float sRGB.
    gamut='clip' (default): exactly xtools_data.open_rgb, the input every operator was fitted and scored on (Display P3
      converted to sRGB, clipped to its gamut, 8 bits). With it the colour tools reproduce their published X-batch
      rows to 0.0000 (replicate --clip-before, 19 Oct).
    gamut='extended': P3 converted by matrix without clipping, full precision. Kept for experiments only: it scored
      worse against Lightroom's raw path on the colour tools (calibration 0.490 -> 0.521 median)."""
    if gamut == 'clip':
        from xtools_data import open_rgb
        return (np.asarray(open_rgb(src), np.float32) / 255)
    from PIL import Image, ImageCms
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    icc = im.info.get('icc_profile'); im = im.convert('RGB'); u = np.asarray(im, np.float64) / 255
    if not icc: return u.astype(np.float32)
    desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    if 'sRGB' in desc: return u.astype(np.float32)
    if 'Display P3' in desc: return srgb_enc(srgb_dec(u) @ P3_TO_SRGB.T).astype(np.float32)
    im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile('sRGB'), outputMode='RGB')
    return (np.asarray(im, np.float64) / 255).astype(np.float32)


def resize_float(x, size):
    """Lanczos resize of a float image (W, H) per channel, keeping out-of-range values."""
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(x[..., c], np.float32), 'F').resize(size, Image.LANCZOS)) for c in range(3)], -1)


def tone_u8(c, w=384):
    """xtools_data.prep_u8(.., 'tone') on an in-range float image: 8 bits, then Lanczos to w px wide."""
    from PIL import Image
    H, W = c.shape[:2]; return np.asarray(Image.fromarray(to_u8(c)).resize((w, round(w * H / W)), Image.LANCZOS))


def upsample(E, H, W):
    """(h, w, 3) effect -> (H, W, 3), bilinear with half-pixel centres (torch align_corners=False)."""
    import cv2
    return cv2.resize(np.ascontiguousarray(E, np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def apply_lab_effect(c, E):
    """In-range image c plus a Lab effect E at c's size -> extended sRGB."""
    return lab_to_rgb(rgb_to_lab(c) + E)


def lut_apply(x, lut):
    """Trilinear lookup of float sRGB x in an n^3 LUT indexed [r, g, b] (fit_point_ops.apply_lut without rounding)."""
    from scipy.ndimage import map_coordinates
    n = lut.shape[0]; f = np.clip(x.reshape(-1, 3), 0, 1).T.astype(np.float32) * (n - 1)
    return np.stack([map_coordinates(lut[..., k], f, order=1, mode='nearest') for k in range(3)], -1).reshape(x.shape).astype(np.float32)


def to_prophoto_lin(x):
    from looks import TO_PP
    return srgb_dec(x) @ TO_PP[0].T


def from_prophoto_lin(pp):
    from looks import TO_PP
    return srgb_enc(pp @ np.linalg.inv(TO_PP[0]).T)


# ---------------------------------------------------------------- recipe
HSL_KEYS = [f'{p}Adjustment{c}' for p in ('Hue', 'Saturation', 'Luminance') for c in ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')]
GRADE_KEYS = ['SplitToningShadowHue', 'SplitToningShadowSaturation', 'ColorGradeMidtoneHue', 'ColorGradeMidtoneSat',
              'SplitToningHighlightHue', 'SplitToningHighlightSaturation', 'ColorGradeGlobalHue', 'ColorGradeGlobalSat',
              'ColorGradeShadowLum', 'ColorGradeMidtoneLum', 'ColorGradeHighlightLum', 'ColorGradeGlobalLum', 'SplitToningBalance', 'ColorGradeBlending']
GRADE_ACTIVE = ['SplitToningShadowSaturation', 'SplitToningHighlightSaturation', 'ColorGradeMidtoneSat', 'ColorGradeGlobalSat',
                'ColorGradeShadowLum', 'ColorGradeMidtoneLum', 'ColorGradeHighlightLum', 'ColorGradeGlobalLum']
CALIB_KEYS = ['ShadowTint', 'RedHue', 'RedSaturation', 'GreenHue', 'GreenSaturation', 'BlueHue', 'BlueSaturation']
MIXER_KEYS = [f'GrayMixer{c}' for c in ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')]
VIGN_KEYS = ['PostCropVignetteAmount', 'PostCropVignetteMidpoint', 'PostCropVignetteFeather', 'PostCropVignetteRoundness', 'PostCropVignetteHighlightContrast']
CURVE_KEYS = ['ToneCurvePV2012', 'ToneCurvePV2012Red', 'ToneCurvePV2012Green', 'ToneCurvePV2012Blue']
PARAM_KEYS = ['ParametricShadows', 'ParametricDarks', 'ParametricLights', 'ParametricHighlights',
              'ParametricShadowSplit', 'ParametricMidtoneSplit', 'ParametricHighlightSplit']
LOCAL_ELEMENTS = {'MaskGroupBasedCorrections': 'EnableMaskGroupBasedCorrections', 'GradientBasedCorrections': 'EnableGradientBasedCorrections',
                  'CircularGradientBasedCorrections': 'EnableCircularGradientBasedCorrections', 'PaintBasedCorrections': 'EnablePaintBasedCorrections',
                  'RetouchAreas': 'EnableRetouch', 'RemoveAreas': 'EnableRetouch', 'PointColors': 'EnableColorAdjustments'}
# Non-default values of these have no operator (fail closed). Value = default.
NO_OPERATOR = {'LuminanceSmoothing': 0, 'ColorNoiseReduction': 0, 'DefringePurpleAmount': 0, 'DefringeGreenAmount': 0}
# Defaults from tools_check.py's recipe pools / Lightroom.
DEFAULTS = {'ColorGradeBlending': 50, 'ParametricShadowSplit': 25, 'ParametricMidtoneSplit': 50, 'ParametricHighlightSplit': 75,
            'PostCropVignetteMidpoint': 50, 'PostCropVignetteFeather': 50, 'PostCropVignetteRoundness': 0,
            'PostCropVignetteHighlightContrast': 0, 'PostCropVignetteStyle': 1, 'GrainSize': 25, 'GrainFrequency': 50,
            'SharpenRadius': 1.0, 'SharpenDetail': 25, 'SharpenEdgeMasking': 0}


def num(v, default=0.0):
    if v is None: return default
    if isinstance(v, (int, float)): return float(v)
    try: return float(str(v).replace('+', ''))
    except ValueError: return default


def xmp_curves(text):
    out = {}
    for c in CURVE_KEYS:
        m = re.search(r'<crs:%s>\s*<rdf:Seq>(.*?)</rdf:Seq>' % c, text, re.S)
        if m:
            pts = [tuple(int(float(t)) for t in li.split(',')) for li in re.findall(r'<rdf:li>([^<]*)</rdf:li>', m.group(1))]
            if pts and pts != [(0, 0), (255, 255)]: out[c] = pts
    return out


def xmp_elements(text):
    """Local/heal/Point Color elements with their entry counts, and an active LensBlur. Lightroom fills unused Point
    Color slots with -1 placeholders; as corpus_pass/pass_core.py, an entry counts only if some value is not -1."""
    out = {}
    for e in LOCAL_ELEMENTS:
        m = re.search(r'<crs:%s>(.*?)</crs:%s>' % (e, e), text, re.S)
        if not m: continue
        if e == 'PointColors':
            n = sum(any(abs(float(x) + 1) > 1e-6 for x in li.split(',') if x.strip()) for li in re.findall(r'<rdf:li>([^<]*)</rdf:li>', m.group(1)))
        else:
            n = len(re.findall(r'<rdf:li\b', m.group(1)))
        if n: out[e] = n
    if re.search(r'<crs:LensBlur\b[^>]*crs:Active="true"', text, re.S | re.I): out['LensBlur'] = 1
    return out


def recipe_from_xmp_text(text, wb=None, look=None, notes=()):
    """Recipe from an XMP whose sliders are already in the before JPEG's terms (translate()'s lr_jpeg XMP)."""
    from xmp_fields import top_level, look_name
    from xmp_edit import remove_element
    raw = text.encode('utf-8') if isinstance(text, str) else text
    look_xml = re.search(rb'<crs:Look>.*?</crs:Look>', raw, re.S)
    A = top_level(remove_element(raw, 'Look')); s = dict(A); s['curves'] = xmp_curves(raw.decode('utf-8', 'replace'))
    r = {'settings': s, 'wb': wb or {'delta_mired': 0.0, 'delta_tint': 0.0}, 'look': look,
         'look_xml': look_xml.group(0).decode() if look_xml and look and look.get('apply') == 'creative look carried over' else None,
         'elements': xmp_elements(raw.decode('utf-8', 'replace')), 'notes': list(notes), 'look_name_in_xmp': look_name(raw)}
    # A <crs:Look> still in the XMP with no canonical look: a JPEG-origin recipe (translate() sets canonical['look']
    # only for raw-origin ones). Lightroom applies it, so plan() must see it (jpath_looks.py). Only look recipes
    # get the key; every other recipe is unchanged.
    if look_xml and not look: r['jpeg_look'] = look_xml.group(0).decode('utf-8', 'replace')
    return r


def recipe_from_translation(result):
    """translate.translate(after_xmp, before_xmp, profile) -> recipe."""
    c = result['canonical']
    return recipe_from_xmp_text(result['lr_jpeg_xmp'], wb=c.get('wb'), look=c.get('look'), notes=result.get('notes', ()))


def recipe_from_settings(settings, wb=None, look=None):
    """For tests and single-tool runs: settings already in renderer terms."""
    s = dict(settings); s.setdefault('curves', {})
    return {'settings': s, 'wb': wb or {'delta_mired': 0.0, 'delta_tint': 0.0}, 'look': look, 'look_xml': None, 'elements': {}, 'notes': []}


def flat(recipe):
    """Settings as floats where numeric, plus canonical WB as dmired/dtint (fit_point_ops 'wb' keys)."""
    s = {}
    for k, v in recipe['settings'].items():
        if isinstance(v, str) and re.fullmatch(r'\s*[+-]?(\d+\.?\d*|\.\d+)\s*', v): v = float(v.replace('+', ''))
        s[k] = v
    s['dmired'] = num(recipe['wb'].get('delta_mired')); s['dtint'] = num(recipe['wb'].get('delta_tint'))
    return s


def enabled(s, flag):
    return str(s.get(flag, 'True')) != 'False'


# ---------------------------------------------------------------- models
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


class Models:
    """Where every fitted artefact lives. Defaults are the Lightroom Mac's paths; override with a JSON file
    ({key: path}) or the XTOOLS_ROOT / XTOOLS_POINT2 environment variables."""
    KEYS = ('xtools_root', 'point2', 'final_tone', 'shadows', 'clarity_coarse', 'clarity_fine', 'luts', 'choice', 'jpath', 'jpath_ops', 'looks')

    def __init__(self, cfg=None):
        user = {k: Path(v).expanduser() for k, v in json.loads(Path(cfg).read_text()).items() if k in self.KEYS} if cfg else {}
        root = user.get('xtools_root') or Path(os.environ.get('XTOOLS_ROOT', os.path.join(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'xtools')))
        if 'xtools_root' in user: os.environ.pop('XTOOLS_POINT2', None)
        d = {'xtools_root': root, 'point2': Path(os.environ.get('XTOOLS_POINT2', root / 'point2_final_20261018')), 'final_tone': root / 'final_tone',
             'shadows': Path(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'tone_nets', 'shadows.pt'),
             'clarity_coarse': Path(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'tone_nets', 'clarity_coarse.pt'),
             'clarity_fine': Path(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'tone_nets', 'clarity_fine.pt'),
             'luts': HERE / 'luts', 'choice': HERE / 'xm_results_20261018' / 'choice.json'}
        d.update(user); self.p = d; self._cache = {}
        os.environ['XTOOLS_ROOT'] = str(d['xtools_root']); os.environ['XTOOLS_POINT2'] = str(d['point2'])

    def mod(self, name):
        """Import an operator module and point its data folders at this configuration."""
        import importlib
        m = importlib.import_module(name); r = self.p['xtools_root']
        if hasattr(m, 'ROOT'): m.ROOT = r
        if name == 'fit_point_ops': m.OUT = r / 'point'; m.OUT2 = self.p['point2']
        if name in ('sharpen', 'grain', 'fit_dehaze'): m.OUT = r / {'sharpen': 'sharpen', 'grain': 'grain', 'fit_dehaze': 'dehaze'}[name]
        if name == 'fit_point_ops': self.mod('xtools_data')
        return m

    def cached(self, key, fn):
        if key not in self._cache: self._cache[key] = fn()
        return self._cache[key]

    def xm_choice(self):
        return self.cached('choice', lambda: json.loads(self.p['choice'].read_text()))


# ---------------------------------------------------------------- stages
class RenderError(ValueError):
    pass


@dataclass
class Stage:
    name: str
    keys: tuple                      # recipe fields this stage reads
    active: object                   # settings -> bool
    run: object                      # (c or x, settings, ctx) -> image
    ready: object                    # Models -> None if runnable, else the reason
    enable_flag: str = None          # crs:Enable* flag that switches the panel off
    ranges: object = None            # (settings, Models) -> [(field, value, lo, hi)] that must hold
    float_native: bool = False       # receives the unclipped carrier
    basis: str = ''                  # what the operator is and where it was measured


@dataclass
class Ctx:
    models: Models
    clamp: bool = False
    receipt: dict = field(default_factory=dict)


def _exists(*paths):
    miss = [str(p) for p in paths if not Path(p).exists()]
    return None if not miss else 'missing ' + ', '.join(miss)


def _torch():
    try:
        import torch  # noqa: F401
        return None
    except ImportError:
        return 'PyTorch not installed'


# --- profile LUTs and creative looks (first: a profile replaces the before's Adobe Standard rendering)
def _profile_active(s, r=None): return bool(s.get('_look'))
def _profile_ready(m):
    return _exists(m.p['luts'])
def _profile_run(c, s, ctx):
    look = s['_look']; name = look.get('name', '')
    if look.get('apply', '').startswith('renderer LUT'):
        p = ctx.models.p['luts'] / f"lut_{name.replace(' ', '_')}.npy"
        if not p.exists(): raise RenderError(f'no profile LUT for {name!r} ({p})')
        return lut_apply(c, np.load(p).astype(np.float32))
    if look.get('apply') == 'creative look carried over':
        if not s.get('_look_xml'): raise RenderError(f'creative look {name!r} without its <crs:Look> element')
        looks = ctx.models.mod('looks')
        return looks.apply_look(to_u8(c), looks.parse_look(s['_look_xml']), pp_lin=to_prophoto_lin(c)).astype(np.float32) / 255
    raise RenderError(f'profile {name!r}: {look.get("apply")}')


# --- JPEG-origin creative looks (jpath_looks.py, exploratory 21 Oct). translate() leaves a JPEG-origin recipe's
# <crs:Look> in the XMP and Lightroom applies it; it used to reach no stage. plan() now reports it as a 'look:' problem
# unless the config's 'looks' folder (looks.npz + looks_manifest.json, jpath_looks.build) has that look's measured
# chart deltas; then the 'look' stage applies identity + delta(UUID, Amount), linear in Amount between measured levels.
# Raw and camera profiles a JPEG cannot take (LKC1 inert check: their chart renders equal the no-op render) only warn.
JPEG_INERT_LOOKS = {'Adobe Color', 'Apple ProRaw', 'Adobe Vivid'}


def jpeg_look_of(xml):
    """{name, uuid, amount} of a <crs:Look> element (names as written, XML-escaped, e.g. 'B&amp;W 03')."""
    a = lambda k: (re.search(r'crs:%s="([^"]*)"' % k, xml) or [None, None])[1]
    return {'name': a('Name'), 'uuid': a('UUID'), 'amount': num(a('Amount'), 1.0)}


def _looks_table(m):
    """Measured JPEG-path look tables (jpath_looks.Looks) when the config names a 'looks' folder, else None."""
    if not m.p.get('looks'): return None
    def load():
        import jpath_looks as jl
        return jl.Looks(m.p['looks'])
    return m.cached('looks', load)


def look_lut(m, s):
    """The recipe's look as a 25^3 LUT (identity + measured delta at its Amount)."""
    lk = s['_jlook']; g = np.linspace(0, 1, 25, dtype=np.float32)
    return np.stack(np.meshgrid(g, g, g, indexing='ij'), -1) + _looks_table(m).delta(lk['uuid'], lk['amount'])


def look_apply(c, s, m):
    """The recipe's look on in-range sRGB c (any shape (..., 3)): the measured LUT. A grayscale (B&W) look with
    GrayMixer values also gets the mixer's change through the look, Look(x) + Look(Mix(x)) - Look(Gray0(x)), where
    Mix / Gray0 are the JPEG-path B&W chart prior with the recipe's mixer / a zero mixer (LKC1/LKC3 charts, B&W 03 with
    a one-colour mixer: p95 dE00 2.9-3.7, against 13-28 when the mixer is ignored)."""
    lut = look_lut(m, s); y = lut_apply(c, lut)
    if (s.get('_jlook') or {}).get('grayscale') and any(num(s.get(k)) for k in MIXER_KEYS):
        pr = m.mod('fit_point_ops').prior()
        if pr is None: raise RenderError('look: a B&W look with GrayMixer values needs the bw chart prior (charts.npz)')
        g = np.linspace(0, 1, 25, dtype=np.float32); I = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1)
        mix = lut_apply(c, (I + pr.delta('bw', s)).astype(np.float32)); g0 = lut_apply(c, (I + pr.delta('bw', {})).astype(np.float32))
        y = y + lut_apply(np.clip(mix, 0, 1), lut) - lut_apply(np.clip(g0, 0, 1), lut)
    return y


def _jlook_run(c, s, ctx):
    return look_apply(c, s, ctx.models)


def look_is_gray(s):
    return bool((s.get('_jlook') or {}).get('grayscale'))


def _plan_jpeg_look(recipe, s, models, clamp, check_ready, problems, warns):
    jl = recipe.get('jpeg_look')
    if not jl or s.get('_look'): return
    lk = jpeg_look_of(jl); what = f"{lk['name']!r} at Amount {lk['amount']:g}"
    if lk['name'] in JPEG_INERT_LOOKS: warns.append(f'look: {what} is a raw/camera profile; Lightroom applies nothing on a JPEG'); return
    if not check_ready: s['_jlook'] = lk; return
    lt = _looks_table(models)
    if lt is None: problems.append(f"look: {what}: Lightroom applies it on the JPEG path; no measured look tables (models key 'looks')"); return
    if not lt.has(lk['uuid']): problems.append(f"look: {what}: no measured table for UUID {lk['uuid']} in {models.p['looks']}"); return
    want = lt.info(lk['uuid']).get('signature')
    if want:
        from jpath_looks_census import signature
        if signature(jl) != want: problems.append(f"look: {what}: its Parameters differ from the measured variant of this look"); return
    lo, hi = lt.span(lk['uuid'])
    if not lo <= lk['amount'] <= hi:
        if not clamp: problems.append(f'look: {what}: Amount outside the measured [{lo:g}, {hi:g}]'); return
        warns.append(f'look: {what}: Amount outside the measured [{lo:g}, {hi:g}] (clamped)'); lk = {**lk, 'amount': min(max(lk['amount'], lo), hi)}
    s['_jlook'] = {**lk, **{k: lt.info(lk['uuid']).get(k) for k in ('placement', 'grayscale', 'kind')}}


# --- pointwise colour families baked to 33^3 LUTs (fit_point_ops; XM variants from choice.json)
XM_FAMS = ('vibsat', 'hsl', 'grade', 'calib')


def _colour_ready(fam):
    def ready(m):
        if _jp_ops(m) is not None: return _exists(m.p['xtools_root'] / 'charts.npz') or _torch()
        if fam in XM_FAMS:
            v = m.xm_choice()[fam]['variant']
            if v == 'prior': return _exists(m.p['xtools_root'] / 'charts.npz') or _torch()
            miss = _exists(m.p['xtools_root'] / 'charts.npz', m.p['point2'] / f'{fam}_{v}.pt') or _torch()
            if miss: return miss
            if file_sha256(m.p['point2'] / f'{fam}_{v}.pt') != m.xm_choice()[fam]['checkpoints'][v]: return f'{fam}_{v}.pt differs from choice.json'
            return None
        return _exists(m.p['xtools_root'] / 'charts.npz', m.p['xtools_root'] / 'point' / f'{fam}.pt') or _torch()
    return ready


def colour_lut(fam, s, models):
    fp = models.mod('fit_point_ops')
    if _jp_ops(models) is not None: return fp.bake_lut(fam, s, prior_only=True)        # JPEG path: chart prior alone
    if fam in XM_FAMS:
        v = models.xm_choice()[fam]['variant']
        return fp.bake_lut(fam, s, prior_only=True) if v == 'prior' else fp.bake_lut2(fam, v, s)
    return fp.bake_lut(fam, s)


def _colour_run(fam):
    return lambda c, s, ctx: lut_apply(c, colour_lut(fam, s, ctx.models).astype(np.float32))


# --- Exposure: undo the ACR3 base tone in linear ProPhoto, scale, redo (analytic)
_ACR3 = []


def acr3():
    if not _ACR3:
        t = np.array(json.loads((HERE / 'range_v4' / 'vendor' / 'acr3_curve.json').read_text())['values'], np.float64)
        g = np.linspace(0, 1, len(t)); _ACR3.extend([g, t, (t[-1] - t[-2]) / (g[-1] - g[-2])])
    return _ACR3


def _rgbtone(x, f):
    """DNG reference RGB tone: the curve maps the largest and smallest channel; the middle keeps its relative place."""
    lo, hi = x.min(-1), x.max(-1); flo, fhi = f(lo), f(hi)
    scale = np.divide(fhi - flo, hi - lo, out=np.zeros_like(hi), where=(hi - lo) > 1e-12)
    return flo[..., None] + (x - lo[..., None]) * scale[..., None]


def tone_forward(scene):
    g, t, k = acr3(); return _rgbtone(scene, lambda v: np.where(v <= 1, np.interp(v, g, t), 1 + (v - 1) * k))


def tone_inverse(disp):
    g, t, k = acr3(); return _rgbtone(disp, lambda v: np.where(v <= 1, np.interp(v, t, g), 1 + (v - 1) / k))


def exposure(x, ev):
    """Linear-light gain under the base tone; values above white continue on the curve's end slope (no clip)."""
    pp = np.maximum(to_prophoto_lin(x), 0)
    return from_prophoto_lin(tone_forward(tone_inverse(pp) * 2.0 ** ev)).astype(np.float32)


# --- refitted tone operators (tone_final.py)
def _tf_ready(op):
    def ready(m):
        man = m.p['final_tone'] / 'manifest.json'
        if not man.exists(): return f'not fitted yet (run tone_final.py fit): {man}'
        return None if op in json.loads(man.read_text())['ops'] else f'{op} missing from {man}'
    return ready


def _tf_models(op, models):
    import tone_final
    return models.cached(('tf', op), lambda: tone_final.ToneModels(models.p['final_tone'], op))


def _tf_ranges(op):
    def ranges(s, m):
        lo, hi = _tf_models(op, m).span(); return [(op, num(s.get(op)), lo, hi)]
    return ranges


def _tf_run(op):
    def run(c, s, ctx):
        import tone_final
        tm = _tf_models(op, ctx.models); H, W = c.shape[:2]; v = num(s.get(op))
        if tone_final.SPEC[op][1] == 'tone':
            E = upsample(tm.effect(rgb_to_lab(tone_u8(c) / 255.0), v, ctx.clamp), H, W)
        else:
            E = tm.effect(rgb_to_lab(c), v, ctx.clamp)
        return apply_lab_effect(c, E)
    return run


# --- Shadows (s6) and Clarity (c5 coarse + c4 fine) networks (tone_net.py)
def _net(models, key):
    def load():
        tn = models.mod('tone_net'); c, m = tn.load_model(str(models.p[key]), 'cpu'); return c, m
    return models.cached(('net', key), load)


def _shadows_run(c, s, ctx):
    import torch
    from PIL import Image
    tn = ctx.models.mod('tone_net'); ck, m = _net(ctx.models, 'shadows'); H, W = c.shape[:2]; v = num(s.get('Shadows2012'))
    x = tn.u8_to_lab(torch.from_numpy(tone_u8(c).copy()))[None]
    th = tn.u8_to_lab(torch.from_numpy(tn.thumb_u8(Image.fromarray(to_u8(c))).copy()))[None] if ck['args'].get('ctx') else None
    with torch.no_grad(): E = tn.predict(m, x, torch.tensor([v]), th)[0].permute(1, 2, 0).double().numpy()
    return apply_lab_effect(c, upsample(E, H, W))


def _clarity_run(c, s, ctx, core=768, margin=256):
    """As tone_net_eval.score for two-scale Clarity: coarse model on the whole image at LO_W px, upsampled, plus the
    fine model on native-resolution tiles (768-px core with the evaluation's 256-px context margin)."""
    import torch
    from PIL import Image
    tn = ctx.models.mod('tone_net'); H, W = c.shape[:2]; v = torch.tensor([num(s.get('Clarity2012'))])
    u8 = to_u8(c); im = Image.fromarray(u8); E = np.zeros((H, W, 3), np.float64)
    _, cm = _net(ctx.models, 'clarity_coarse'); fck, fm = _net(ctx.models, 'clarity_fine')
    with torch.no_grad():
        E += tn.up_to(tn.predict(cm, tn.u8_to_lab(torch.from_numpy(tn.lo_u8(im).copy()))[None], v)[0], H, W).permute(1, 2, 0).double().numpy()
        th = tn.u8_to_lab(torch.from_numpy(tn.thumb_u8(im).copy()))[None] if fck['args'].get('ctx') else None
        for y0 in range(0, H, core):
            for x0 in range(0, W, core):
                y1, x1 = min(y0 + core, H), min(x0 + core, W)
                Y0, X0, Y1, X1 = max(0, y0 - margin), max(0, x0 - margin), min(H, y1 + margin), min(W, x1 + margin)
                x = tn.u8_to_lab(torch.from_numpy(u8[Y0:Y1, X0:X1].copy()))[None]
                P = tn.predict(fm, x, v, th)[0].permute(1, 2, 0).double().numpy()
                E[y0:y1, x0:x1] += P[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return apply_lab_effect(c, E)


# --- Dehaze: gradient boosting per level (fit_dehaze.py), linear between levels
def _dehaze_levels(models):
    return sorted(int(re.search(r'level_([+-]\d+)\.pkl', p).group(1)) for p in glob.glob(str(models.p['xtools_root'] / 'dehaze' / 'level_*.pkl')))


def _dehaze_ready(m):
    return None if _dehaze_levels(m) else f'no {m.p["xtools_root"] / "dehaze" / "level_*.pkl"}'


def _dehaze_run(c, s, ctx):
    import pickle
    fd = ctx.models.mod('fit_dehaze'); v = num(s.get('Dehaze')); lv = sorted(set(_dehaze_levels(ctx.models)) | {0})
    if not lv[0] <= v <= lv[-1]:
        if not ctx.clamp: raise RenderError(f'Dehaze={v:g} outside fitted levels {lv}')
        v = float(np.clip(v, lv[0], lv[-1]))
    i = max(j for j in range(len(lv) - 1) if lv[j] <= v) if v < lv[-1] else len(lv) - 2; a, b = lv[i], lv[i + 1]; t = (v - a) / (b - a)
    u8 = tone_u8(c); Lab = rgb_to_lab(u8 / 255.0); F = fd.features(Lab, u8); E = np.zeros_like(Lab)
    for lvl, w in ((a, 1 - t), (b, t)):
        if lvl == 0 or w == 0: continue
        ms = ctx.models.cached(('dehaze', lvl), lambda: pickle.load(open(ctx.models.p['xtools_root'] / 'dehaze' / f'level_{lvl:+d}.pkl', 'rb')))
        E += w * np.stack([m.predict(F) for m in ms], 1).reshape(Lab.shape)
    H, W = c.shape[:2]; return apply_lab_effect(c, upsample(E, H, W))


def _dehaze_ranges(s, m):
    lv = _dehaze_levels(m); return [('Dehaze', num(s.get('Dehaze')), min(lv + [0]), max(lv + [0]))]


# --- tone curves (curves.py: analytic point curve, parametric from grey ramps)
def _curves_run(c, s, ctx):
    cv = ctx.models.mod('curves'); m = srgb_enc(np.clip(to_prophoto_lin(c), 0, None))
    if any(num(s.get(k)) for k in PARAM_KEYS[:4]): m = cv.apply_param(m, {k: s.get(k, DEFAULTS.get(k)) for k in PARAM_KEYS})
    if s.get('curves'): m = cv.apply_point(m, dict(s['curves']))
    return from_prophoto_lin(srgb_dec(np.clip(m, 0, 1)))


# --- sharpening increase, grain, vignette (native resolution)
def _sharpen_run(c, s, ctx):
    sh = ctx.models.mod('sharpen'); p = ctx.models.cached('sharpen', lambda: json.loads((ctx.models.p['xtools_root'] / 'sharpen' / 'model.json').read_text())['params'])
    st = {'Sharpness': sh.BASE + num(s.get('Sharpness')), **{k: num(s.get(k), DEFAULTS[k]) for k in ('SharpenRadius', 'SharpenDetail', 'SharpenEdgeMasking')}}
    lab = rgb_to_lab(c); return lab_to_rgb(sh.apply(lab, st, p))


# Grain is zero-mean noise: no render can match Lightroom's grain pixel for pixel, and an uncorrelated realisation adds
# error against Lightroom and the human final. On the JPEG path it therefore renders as its mean (unchanged image)
# unless JPATH_GRAIN_TEXTURE=1 asks for the textured noise (appearance, not pixel fidelity).
JPATH_GRAIN_TEXTURE = os.environ.get('JPATH_GRAIN_TEXTURE') == '1'
JP_DEHAZE_BLEND = 0.75     # positive Dehaze without the raw-path operator: GB weight against the structured model (jpath_dehaze.py)
JP_DEHAZE_POS = (0.25, 0.5, 0.25)   # positive Dehaze: structured, JPEG-path GB, raw-path operator
# JPEG path: weight of the raw-path operator (REPORT §25-31 U-Net) averaged with the JPEG-path GB model. On the batch's
# held-out JPEG-path test ladders (20 photos) the old Shadows U-Net transfers, and the average beats either:
# -100 1.078 (U-Net 1.124, GB 1.206), -50 0.722 (0.797, 0.785), +50 0.850 (0.868, 0.994), +100 1.240 (1.418, 1.545).
# Clarity (c5 + c4 U-Nets, REPORT §22-23) likewise: -50 0.580 (U-Net 0.607, GB 0.712), +50 1.320 (1.422, 1.425).
# Texture (multi-scale guided detail, REPORT §18): -50 0.610 (old 0.615, GB 0.759), +50 0.710 (0.754, 0.849).
# Highlights (raw-path GB, REPORT §21): -100 1.078 (old 1.280, GB 1.167), -50 0.672 (0.775, 0.779), +50 0.729 (0.767,
# 0.882). The old operators exist only on their own fitted levels (Highlights -100..+50, Texture -60..+100); outside
# them the JPEG-path model runs alone (at +100 the clamped old Highlights scored 1.696 against the GB's 1.203).
# Negative Dehaze (GB path): the raw-path operator is far better than the GB at -40 (2.69 vs 3.91); the average 2.64.
JP_OLD_BLEND = {'Shadows2012': 0.5, 'Clarity2012': 0.5, 'Texture': 0.5, 'Highlights2012': 0.5, 'Dehaze': 0.5}


def _old_weight(tool, s):
    w = JP_OLD_BLEND.get(tool, 0.0); return float(w(num(s.get(tool)))) if callable(w) else float(w)


def _grain_run(c, s, ctx, tile=768):
    if _jp_ops(ctx.models) is not None and not JPATH_GRAIN_TEXTURE:
        ctx.receipt['grain'] = 'rendered as its mean (zero-mean noise; JPATH_GRAIN_TEXTURE=1 for texture)'; return c
    """grain.render_lab, with the noise synthesised in square 768-px tiles: grain.synth sizes its frequency bands from
    the first axis, which is exact only for the square crops it was fitted on."""
    gr = ctx.models.mod('grain'); model = ctx.models.cached('grain', gr.load_model)
    st = {'GrainAmount': num(s.get('GrainAmount')), 'GrainSize': num(s.get('GrainSize'), 25), 'GrainFrequency': num(s.get('GrainFrequency'), 50)}
    rng = np.random.default_rng(int(num(s.get('GrainSeed'), 0))); H, W = c.shape[:2]; unit = model['unit']
    P, A = gr.predict(model, st, unit, W); g = np.empty((H, W))
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            h, w = min(tile, H - y0), min(tile, W - x0); g[y0:y0 + h, x0:x0 + w] = gr.synth((tile, tile), P, unit, W, rng)[:h, :w]
    g /= max(g.std(), 1e-9); lab = rgb_to_lab(c)
    b = np.clip(np.digitize(lab[..., 0], gr.LB) - 1, 0, len(gr.LB) - 2); amp = np.nan_to_num(A, nan=np.nanmean(A))[b]
    lab[..., 0] += g * amp
    return lab_to_rgb(lab)


def _vignette_run(c, s, ctx):
    import torch
    fp = ctx.models.mod('fit_point_ops'); m = ctx.models.cached('vignette', lambda: fp.load_model('vignette'))
    H, W = c.shape[:2]; x = c.reshape(-1, 3).astype(np.float32); pos = fp.positions(H, W).reshape(-1, 3)
    p = np.float32(fp.params('vignette', {k: num(s.get(k), DEFAULTS.get(k, 0.0)) for k in VIGN_KEYS})); out = np.empty_like(x)
    with torch.no_grad():
        for i in range(0, len(x), 262144):
            xs = torch.tensor(x[i:i + 262144]); out[i:i + 262144] = m(xs, torch.tensor(np.tile(p, (len(xs), 1))), torch.tensor(pos[i:i + 262144])).numpy()
    return out.reshape(c.shape)


def _vignette_ready(m):
    return _exists(m.p['xtools_root'] / 'point' / 'vignette.pt') or _torch()


# --- JPEG-path models (jpath_fit.py; RENDERER_TARGET_AMENDMENT_20261019). A Models config with a 'jpath' folder
# switches every tool that folder fitted to its JPEG-path model, the remaining colour families to their chart prior
# alone (rendered through the JPEG path), white balance to Lightroom's incremental units, and noise reduction from
# "no operator" to its model. A tool the folder lacks is refused, never served by a superseded raw-path fit. Exposure
# (analytic), profile/looks, curves, vignette and grain are unchanged.
WB_INC = ('IncrementalTemperature', 'IncrementalTint')
JP_NR = ('LuminanceSmoothing', 'ColorNoiseReduction')
JP_RANGE_FIELDS = {'sharpen': 1}        # sharpening: only Sharpness must lie in the fitted span


def _jp_ops(m):
    p = m.p.get('jpath')
    return m.cached('jp_ops', lambda: json.loads((Path(p) / 'manifest.json').read_text())['ops']) if p else None


def _jp_model(m, tool):
    def load():
        import pickle
        import jpath_fit  # noqa: F401  (home of the pickled class)
        p = Path(m.p['jpath']) / f'{tool}.pkl'
        if file_sha256(p) != _jp_ops(m)[tool]['sha256']: raise RenderError(f'{p} differs from its manifest')
        return pickle.loads(p.read_bytes())
    return m.cached(('jp', tool), load)


def _jp_measured(m):
    """jpath_ops (measured chart operators) when the config names a 'jpath_ops' folder, else None."""
    if not m.p.get('jpath_ops'): return None
    def load():
        import jpath_ops as jo
        jo.OPS_DIR = Path(m.p['jpath_ops'])
        if file_sha256(jo.OPS_DIR / 'luts.npz') != json.loads((jo.OPS_DIR / 'manifest.json').read_text())['sha256']: raise RenderError('jpath_ops LUTs differ from their manifest')
        return jo
    return m.cached('jpath_ops', load)


def _jp_effect(tool, c, s, ctx):
    import jpath_fit as jf
    from PIL import Image
    H, W = c.shape[:2]; small = np.asarray(jf.at_width(Image.fromarray(to_u8(c))), np.float64) / 255
    return apply_lab_effect(c, upsample(_jp_model(ctx.models, tool).effect(rgb_to_lab(small), jf.values(tool, s)), H, W))


def _jp(tool, run=None, ready=None, ranges=None):
    """Stage run/ready/ranges: the JPEG-path model of `tool` when the config has a 'jpath' folder, else the raw-path
    operator unchanged (none: no operator off the JPEG path)."""
    def r_run(c, s, ctx):
        if ((_jp_ops(ctx.models) or {}).get(tool) or {}).get('identity'):    # jpath_fit_final: the model lost to no change
            ctx.receipt[tool] = 'identity (the fitted model scored worse than no change on the test photos)'; return c
        jo = _jp_measured(ctx.models)
        if jo is not None and jo.covers(tool, s):
            y = jo.run(tool, np.clip(c, 0, 1), s)
            ops = _jp_ops(ctx.models) or {}
            if tool == 'Dehaze' and tool in ops:
                # Structured (S), JPEG-path GB (G) and the raw-path operator (O, REPORT §24) err differently. On the
                # batch's 20 held-out test photos the blend S/4 + G/2 + O/4 beats each and every pair tried:
                # +40 median 1.46 / mean 1.89 (S+G 0.25/0.75: 1.51 / 1.93, G 1.73 / 2.00); +80 3.43 / 3.96 (G 3.33 / 4.20).
                g = _jp_effect(tool, c, s, ctx)
                try: o = np.asarray(run(c, s, ctx), np.float32) if run is not None else None
                except Exception as e: o = None; ctx.receipt['Dehaze_old_blend'] = f'skipped: {type(e).__name__}: {str(e)[:120]}'
                ws, wg, wo = JP_DEHAZE_POS if o is not None else (1 - JP_DEHAZE_BLEND, JP_DEHAZE_BLEND, 0.0)
                y = ws * y + wg * g + (wo * o if o is not None else 0)
            return y
        if _jp_ops(ctx.models) is not None:
            y = _jp_effect(tool, c, s, ctx); w = _old_weight(tool, s)
            if w and run is not None:                # ensemble with the raw-path operator (it transfers; errors differ)
                try: yo = np.asarray(run(c, s, ctx), np.float32)
                except Exception as e:               # outside the old operator's fitted levels: the JPEG-path model alone
                    ctx.receipt[f'{tool}_old_blend'] = f'skipped: {type(e).__name__}: {str(e)[:120]}'; return y
                y = (1 - w) * y + w * yo; ctx.receipt[f'{tool}_old_blend'] = w
            return y
        if run is None: raise RenderError(f'{tool}: no operator')
        return run(c, s, ctx)
    def r_ready(m):
        ops = _jp_ops(m)
        if ops is None: return ready(m) if ready else 'no operator off the JPEG path'
        if _jp_measured(m) is not None and tool in ('Exposure2012', 'Blacks2012', 'Contrast2012', 'vibsat', 'wb', 'Whites2012'): return None
        if _jp_measured(m) is not None and tool == 'Dehaze' and (Path(m.p['jpath_ops']) / 'dehaze_struct.json').exists() and tool not in ops: return None
        if tool in ops and JP_OLD_BLEND.get(tool) and ready and ready(m): return f'{tool}: raw-path operator for the JP_OLD_BLEND ensemble: {ready(m)}'
        return None if tool in ops else f'no JPEG-path model for {tool} in {m.p["jpath"]}'
    def r_ranges(s, m):
        ops = _jp_ops(m)
        if ops is None: return ranges(s, m) if ranges else []
        jo = _jp_measured(m)
        if jo is not None and jo.covers(tool, s): return jo.ranges(tool, s)
        if tool not in ops and jo is not None:          # the measured operator covers only the other side (Whites +: image-adaptive)
            return [(f'{tool} (no measured operator or JPEG-path model for this side)', num(s.get(tool)), 0.0, 0.0)]
        import jpath_fit as jf
        rows = list(zip(jf.TOOLS[tool], jf.values(tool, s), ops[tool]['span']))[:JP_RANGE_FIELDS.get(tool)]
        return [(k, v, lo, hi) for k, v, (lo, hi) in rows]
    return {'run': r_run, 'ready': r_ready, 'ranges': r_ranges}


_WB = _jp('wb', _colour_run('wb'), _colour_ready('wb'),
          lambda s, m: [('dmired', num(s.get('dmired')), -60, 60), ('dtint', num(s.get('dtint')), -20, 20)])


def _wb_run(c, s, ctx):
    if _jp_ops(ctx.models) is not None and not any(num(s.get(k)) for k in WB_INC):
        raise RenderError('white balance without incremental values (raw-origin) has no JPEG-path operator')
    return _WB['run'](c, s, ctx)


def _wb_active(s):
    return any(num(s.get(k)) for k in ('dmired', 'dtint')) or bool(s.get('_jpath') and any(num(s.get(k)) for k in WB_INC))


def _exposure_ranges(s, m):
    """JPEG path: the measured levels' span (+-3 EV). Beyond it jpath_ops.delta raised ValueError mid-render; now plan()
    refuses (JPATH_PROBE_FINDINGS_20261019.md, "What RL would do to the fast renderer"). The analytic raw path: none."""
    jo = _jp_measured(m)
    if jo is None: return []
    lv = jo.levels('Exposure2012'); return [('Exposure2012', num(s.get('Exposure2012')), min(lv), max(lv))]


def _exposure_run(x, s, ctx):
    """Analytic Exposure, or Lightroom's measured JPEG-path Exposure when the config names 'jpath_ops'."""
    jo = _jp_measured(ctx.models)
    if jo is not None: return jo.run('Exposure2012', np.clip(x, 0, 1), s)
    return exposure(x, num(s.get('Exposure2012')))


TONE6 = ('Exposure2012', 'Contrast2012', 'Highlights2012', 'Shadows2012', 'Whites2012', 'Blacks2012')


def _tone_joint_active(s):
    return bool(s.get('_jpath')) and sum(1 for k in TONE6 if num(s.get(k))) >= 2


def _tone_joint_run(c, s, ctx):
    """jpath_tone_joint.py: the learned remainder of a tone-slider stack over our chained single-tool operators."""
    if 'tone_joint' not in (_jp_ops(ctx.models) or {}): return c          # model sets without it: the chain alone
    import jpath_fit as jf
    from PIL import Image
    H, W = c.shape[:2]; small = np.asarray(jf.at_width(Image.fromarray(to_u8(c))), np.float64) / 255
    return apply_lab_effect(c, upsample(_jp_model(ctx.models, 'tone_joint').effect(rgb_to_lab(small), s), H, W))


def _any(keys): return lambda s: any(num(s.get(k)) for k in keys)
def _on(k): return lambda s: bool(num(s.get(k)))
def _range(k, lo, hi): return lambda s, m: [(k, num(s.get(k)), lo, hi)]


STAGES = [
    Stage('wb', ('dmired', 'dtint') + WB_INC, _wb_active, _wb_run, _WB['ready'], ranges=_WB['ranges'],
          basis='chart prior + learned residual (REPORT §24; prior measured to +/-60 mired, +/-20 tint); jpath: incremental units'),
    Stage('profile', ('_look',), _profile_active, _profile_run, _profile_ready,
          basis='17^3 profile LUTs (luts/, REPORT §9/§15) or looks.py creative look tables (Adobe-installed; licensing)'),
    Stage('calibration', tuple(CALIB_KEYS), _any(CALIB_KEYS), _colour_run('calib'), _colour_ready('calib'), enable_flag='EnableCalibration',
          basis='XM residual (REPORT §24 addendum)'),
    Stage('exposure', ('Exposure2012',), _on('Exposure2012'), _exposure_run,
          lambda m: _exists(HERE / 'range_v4' / 'vendor' / 'acr3_curve.json'), ranges=_exposure_ranges, float_native=True,
          basis='analytic: inverse ACR3 base tone, linear gain, forward tone (range_v4/tone.py); UNVALIDATED until check-exposure'),
    Stage('contrast', ('Contrast2012',), _on('Contrast2012'), **_jp('Contrast2012', _tf_run('Contrast2012'), _tf_ready('Contrast2012'), _tf_ranges('Contrast2012')),
          basis='global L* curve (REPORT §10), tone_final.py; jpath: GB effect model'),
    Stage('highlights', ('Highlights2012',), _on('Highlights2012'), **_jp('Highlights2012', _tf_run('Highlights2012'), _tf_ready('Highlights2012'), _tf_ranges('Highlights2012')),
          basis='gradient boosting (REPORT §21), tone_final.py; jpath: GB effect model'),
    Stage('shadows', ('Shadows2012',), _on('Shadows2012'), **_jp('Shadows2012', _shadows_run, lambda m: _exists(m.p['shadows']) or _torch(), _range('Shadows2012', -100, 100)),
          basis='s6_gain_before_cm U-Net (REPORT §25-31); jpath: GB effect model'),
    Stage('whites', ('Whites2012',), _on('Whites2012'), **_jp('Whites2012', _tf_run('Whites2012'), _tf_ready('Whites2012'), _tf_ranges('Whites2012')),
          basis='gradient boosting (REPORT §21), tone_final.py; jpath: GB effect model'),
    Stage('blacks', ('Blacks2012',), _on('Blacks2012'), **_jp('Blacks2012', _tf_run('Blacks2012'), _tf_ready('Blacks2012'), _tf_ranges('Blacks2012')),
          basis='global L* curve (REPORT §10), tone_final.py; jpath: GB effect model'),
    Stage('tone_joint', TONE6, _tone_joint_active, _tone_joint_run, lambda m: None,
          basis='jpath only: GB remainder of two or more tone sliders over the chained operators (jpath_tone_joint.py); no-op without the model'),
    Stage('texture', ('Texture',), _on('Texture'), **_jp('Texture', _tf_run('Texture'), _tf_ready('Texture'), _tf_ranges('Texture')),
          basis='multi-scale guided detail (REPORT §18), tone_final.py; jpath: GB effect model'),
    Stage('clarity', ('Clarity2012',), _on('Clarity2012'), **_jp('Clarity2012', _clarity_run, lambda m: _exists(m.p['clarity_coarse'], m.p['clarity_fine']) or _torch(), _range('Clarity2012', -100, 100)),
          basis='c5_lo_gain + c4_fine U-Nets (REPORT §22-23); jpath: GB effect model'),
    Stage('dehaze', ('Dehaze',), _on('Dehaze'), **_jp('Dehaze', _dehaze_run, _dehaze_ready, _dehaze_ranges),
          basis='gradient boosting per level (REPORT §24); jpath: GB effect model'),
    Stage('vibsat', ('Vibrance', 'Saturation'), _any(['Vibrance', 'Saturation']), **_jp('vibsat', _colour_run('vibsat'), _colour_ready('vibsat')),
          basis='XM residual (REPORT §24 addendum); jpath: GB effect model'),
    Stage('curves', tuple(PARAM_KEYS) + ('curves',), lambda s: _any(PARAM_KEYS[:4])(s) or bool(s.get('curves')), _curves_run,
          lambda m: _exists(HERE / 'param_curve_fit.json'), enable_flag='EnableToneCurve', basis='analytic point curve + measured parametric ramps (REPORT §24)'),
    Stage('hsl', tuple(HSL_KEYS), _any(HSL_KEYS), _colour_run('hsl'), _colour_ready('hsl'), enable_flag='EnableColorAdjustments',
          basis='chart prior only (XM: the residual did not learn)'),
    Stage('bw', tuple(MIXER_KEYS) + ('ConvertToGrayscale',), lambda s: str(s.get('ConvertToGrayscale')) == 'True', _colour_run('bw'),
          _colour_ready('bw'), enable_flag='EnableColorAdjustments', basis='chart prior + learned residual (REPORT §24)'),
    Stage('look', ('_jlook',), lambda s: bool(s.get('_jlook')), _jlook_run, lambda m: None,
          basis='jpath only: JPEG-origin creative look, Lightroom JPEG-path 25^3 chart deltas per Amount (jpath_looks.py, '
                "models key 'looks'; exploratory); plan() refuses a look without a measured table"),
    Stage('grade', tuple(GRADE_KEYS), _any(GRADE_ACTIVE), _colour_run('grade'), _colour_ready('grade'), enable_flag='EnableSplitToning',
          basis='XM residual (REPORT §24 addendum)'),
    # Core 18.2 / owner recovery 24 October: retain original detail subcontrols.
    # Guarded v8 executes these through policy_detail_v4, whose independent
    # pixel filtering is distinct from the historical fitted JPEG operator.
    Stage('nr_luminance', ('LuminanceSmoothing', 'LuminanceNoiseReductionDetail', 'LuminanceNoiseReductionContrast'), lambda s: bool(s.get('_jpath') and num(s.get('LuminanceSmoothing'))), **_jp('LuminanceSmoothing'),
          enable_flag='EnableDetail', basis='jpath only: GB effect model (no operator off the JPEG path)'),
    Stage('nr_colour', ('ColorNoiseReduction', 'ColorNoiseReductionDetail', 'ColorNoiseReductionSmoothness'), lambda s: bool(s.get('_jpath') and num(s.get('ColorNoiseReduction'))), **_jp('ColorNoiseReduction'),
          enable_flag='EnableDetail', basis='jpath only: GB effect model (no operator off the JPEG path)'),
    Stage('sharpen', ('Sharpness', 'SharpenRadius', 'SharpenDetail', 'SharpenEdgeMasking'), lambda s: num(s.get('Sharpness')) > 0,
          _sharpen_run, lambda m: _exists(m.p['xtools_root'] / 'sharpen' / 'model.json'),
          ranges=lambda s, m: [('Sharpness', num(s.get('Sharpness')), 0, 150 if _jp_ops(m) is not None else 60)], enable_flag='EnableDetail',
          basis='unsharp mask on L* (REPORT §24); Sharpness = increase over the before (translator). jpath: the same operator '
                '(a JPEG carries no default sharpening, so the JPEG Sharpness is the increase); on 7 held-out JPEG-path renders '
                'it beat the GB effect model (native 768-px crop dE00 0.703 vs 0.736, nothing 0.743), and it works at full size'),
    Stage('vignette', tuple(VIGN_KEYS), _on('PostCropVignetteAmount'), _vignette_run, _vignette_ready, enable_flag='EnableEffects',
          basis='positional MLP (REPORT §24)'),
    Stage('grain', ('GrainAmount', 'GrainSize', 'GrainFrequency', 'GrainSeed'), _on('GrainAmount'), _grain_run,
          lambda m: _exists(m.p['xtools_root'] / 'grain' / 'model.json'), enable_flag='EnableEffects', basis='shaped noise (REPORT §24)'),
]
STAGE = {st.name: st for st in STAGES}


# ---------------------------------------------------------------- planning and rendering
def plan(recipe, models, clamp=False, check_ready=True):
    """(stages to run, problems, warnings) for a recipe; problems make render() refuse unless skipped."""
    s = flat(recipe); s['_look'] = recipe.get('look') if recipe.get('look') and recipe['look'].get('name') not in ('Adobe Standard', None) else None
    s['_look_xml'] = recipe.get('look_xml'); s['_jpath'] = _jp_ops(models) is not None; run, problems, warns = [], [], []
    _plan_jpeg_look(recipe, s, models, clamp, check_ready, problems, warns)
    for e, n in (recipe.get('elements') or {}).items():
        flag = LOCAL_ELEMENTS.get(e)
        if flag and not enabled(s, flag): continue
        problems.append(f'{e} ({n} entr{"y" if n == 1 else "ies"}): no operator for local adjustments, heal, Point Color or lens blur')
    for k, d in NO_OPERATOR.items():
        if s['_jpath'] and k in JP_NR: continue                  # the nr_* stages carry these on the JPEG path
        if num(s.get(k), d) != d: problems.append(f'{k}={s.get(k)}: no operator')
    if s.get('ProcessVersion') is not None and num(s.get('ProcessVersion'), 11) < 10:
        problems.append(f"ProcessVersion {s.get('ProcessVersion')}: only PV2012 sliders have operators")
    if s.get('_look') and s['_look'].get('apply') == 'unsupported profile swap': problems.append(f"profile swap {s['_look']['name']!r}: unsupported")
    if num(s.get('PostCropVignetteAmount')) and num(s.get('PostCropVignetteStyle'), 1) != 1:
        problems.append(f"PostCropVignetteStyle={s.get('PostCropVignetteStyle')}: only highlight priority (1) was fitted")
    for n in recipe.get('notes') or []:
        if n in ('detail_reduction_not_representable_on_jpeg', 'lens_profile_enabled_in_final_changed'): warns.append(f'translator note: {n}')
    for st in STAGES:
        if not st.active(s): continue
        if st.name == 'bw' and look_is_gray(s):
            # a B&W look converts to gray itself and applies the recipe's mixer (look_apply); LKC1: adding the top-level
            # ConvertToGrayscale flag to a B&W look changes nothing, so the bw stage would only convert twice
            warns.append('bw: the B&W look converts to gray (its mixer is applied in the look stage)'); continue
        if st.enable_flag and not enabled(s, st.enable_flag): warns.append(f'{st.name}: panel disabled ({st.enable_flag}=False), skipped'); continue
        why = st.ready(models) if check_ready else None
        if why: problems.append(f'{st.name}: {why}'); continue
        for k, v, lo, hi in (st.ranges(s, models) if st.ranges and check_ready else []):
            if not lo <= v <= hi: (warns if clamp else problems).append(f'{st.name}: {k}={v:g} outside fitted range [{lo:g}, {hi:g}]' + (' (clamped)' if clamp else ''))
        if st.name == 'exposure' and abs(num(s.get('Exposure2012'))) > 1: warns.append('exposure: beyond the +/-1 EV check-exposure range')
        run.append(st)
    if s['_jpath'] and any(st.name == 'contrast' for st in run):
        # JPEG path: Contrast after Highlights/Shadows/Whites/Blacks. Order probe O1 (6 held-out photos): H, S and
        # Blacks before Contrast win 6/6, 6/6, 5/6, Exposure before Contrast 6/6; DEV tone-only renders (40):
        # mean 2.086 -> 1.893 (better on 16, worse on 8). The raw path keeps its order.
        c = next(st for st in run if st.name == 'contrast'); run.remove(c)
        last = max((i for i, st in enumerate(run) if st.name in ('exposure', 'highlights', 'shadows', 'whites', 'blacks')), default=-1)
        run.insert(last + 1, c)
    _place_look(s, run)
    return s, run, problems, warns


# Where Lightroom's JPEG path applies a creative look (jpath_looks.py, LKC1/LKC3 chart compositions): a table-only look
# after every tone and colour slider, the point and parametric curves, HSL and calibration, and before colour grading
# (STAGES order: after bw, before grade); a look that carries tone curves or sliders right after Exposure and before
# Contrast, Highlights, Shadows, Whites, Blacks and the curves ('early').
LOOK_EARLY_AFTER = ('wb', 'profile', 'calibration', 'exposure')


def _place_look(s, run):
    lk = next((st for st in run if st.name == 'look'), None)
    if lk is None or (s.get('_jlook') or {}).get('placement') != 'early': return
    run.remove(lk); run.insert(max((i + 1 for i, st in enumerate(run) if st.name in LOOK_EARLY_AFTER), default=0), lk)


def render(before, recipe, models, clamp=False, skip_unsupported=False, only=None):
    """before: float sRGB (H, W, 3) from read_before. Returns (float sRGB result, receipt)."""
    s, run, problems, warns = plan(recipe, models, clamp)
    if only is not None: run = [st for st in run if st.name in only]
    if problems and not skip_unsupported: raise RenderError('cannot render:\n  ' + '\n  '.join(problems))
    ctx = Ctx(models, clamp); x = np.asarray(before, np.float32); log = []
    for st in run:
        t0 = time.time()
        if st.float_native: x = np.asarray(st.run(x, s, ctx), np.float32)
        else:
            c = np.clip(x, 0, 1); x = (x + (np.asarray(st.run(c, s, ctx), np.float32) - c)).astype(np.float32)
        log.append({'stage': st.name, 'seconds': round(time.time() - t0, 2), 'settings': {k: s.get(k) for k in st.keys if k != '_look' and s.get(k) not in (None, '')}})
    names = {st.name for st in run}
    if s.get('_jpath') and ('bw' in names or ('look' in names and look_is_gray(s))) and 'grade' not in names:
        # Lightroom's B&W output is exactly neutral unless colour grading tints it; the learned stages after bw
        # (noise reduction, sharpening, vignette) leave a little chroma (DEV: C* 0.4-1.4 against 0.0)
        lab = rgb_to_lab(np.clip(x, 0, 1)); lab[..., 1:] = 0; x = lab_to_rgb(lab).astype(np.float32)
    return x, {'stages': log, 'skipped': problems if skip_unsupported else [], 'warnings': warns, 'size': list(x.shape[:2]),
               'jpath': str(models.p['jpath']) if models.p.get('jpath') else None}


def save(x, path):
    from PIL import Image, ImageCms
    Image.fromarray(to_u8(x)).save(path, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())


# ---------------------------------------------------------------- CLI: doctor, coverage
def doctor(models):
    print('models config:'); [print(f'  {k:15s} {v}') for k, v in models.p.items()]
    ok = 0
    for st in STAGES:
        why = st.ready(models); ok += why is None
        print(f"  {'OK  ' if why is None else 'MISS'} {st.name:12s} {why or ''}{'' if why else st.basis}")
    print(f'{ok}/{len(STAGES)} stages runnable')
    return ok == len(STAGES)


# Fitted / measured slider ranges for coverage when the models are not on this machine (sources: tone_check*.py,
# fit_dehaze.py, chart_prior.py, tools_check.py X batch, operator_check.py O batch).
MEASURED = {'Contrast2012': (-100, 100), 'Highlights2012': (-100, 50), 'Whites2012': (-50, 50), 'Blacks2012': (-50, 50),
            'Texture': (-60, 100), 'Shadows2012': (-100, 100), 'Clarity2012': (-100, 100), 'Dehaze': (-40, 70), 'Exposure2012': (-1, 1)}
SOFT_RANGE = {'Exposure2012'}   # analytic operator: outside the checked range is a warning, not a blocker


def coverage(paths, out=None):
    """Raw (untranslated) recipe XMPs: per stage, how many use it and how many stay inside the measured range; which
    recipes the renderer could take whole. WB/sharpening need the translator for their units, so they count usage only.
    Exposure outside its checked +/-1 EV is a warning (analytic operator), every other range miss a blocker."""
    from collections import Counter
    import translate as tr
    rows, use, inr, block = [], Counter(), Counter(), Counter()
    for p in paths:
        text = Path(p).read_text(errors='replace'); r = recipe_from_xmp_text(text)
        cam = r['settings'].get('CameraProfile') or ''; name = r['look_name_in_xmp'] or cam
        name = 'Adobe Standard' if name in ('Adobe Standard', 'Adobe Standard v2') else name
        s = flat(r); s['_look'] = None if not name or name in tr.BEFORE_PROFILES else {'name': name}
        s['dmired'] = 0.0 if s.get('WhiteBalance', 'As Shot') == 'As Shot' else 1.0
        s['Sharpness'] = max(0.0, num(s.get('Sharpness'), 40.0) - 40.0); used, bad, warn = [], [], []
        if s['_look'] and name.startswith(tr.SWAP_UNSUPPORTED): bad.append('profile swap')
        local = [e for e in r['elements'] if e == 'LensBlur' or enabled(s, LOCAL_ELEMENTS.get(e, '_'))]
        bad += local
        for k, d in NO_OPERATOR.items():
            if num(s.get(k), d) != d and k != 'ColorNoiseReduction': bad.append(k)
        if s.get('ProcessVersion') is not None and num(s.get('ProcessVersion'), 11) < 10: bad.append('legacy ProcessVersion')
        for st in STAGES:
            if not st.active(s) or (st.enable_flag and not enabled(s, st.enable_flag)): continue
            used.append(st.name); use[st.name] += 1; ok = True
            for k in st.keys:
                if k in MEASURED and not MEASURED[k][0] <= num(s.get(k)) <= MEASURED[k][1]:
                    ok = False
                    if k in SOFT_RANGE: warn.append(f'{k} beyond checked range (warning)')
                    else: bad.append(f'{k} range')
            inr[st.name] += ok
        for x in set(bad) | set(warn): block[x] += 1
        rows.append({'path': str(p), 'stages': used, 'blockers': sorted(set(bad)), 'warnings': sorted(set(warn)), 'local_edits': bool(local)})
    n = max(len(rows), 1); whole = sum(not r['blockers'] for r in rows)
    g = [r for r in rows if not r['local_edits']]; gw = sum(not r['blockers'] for r in g)
    print(f'{len(rows)} recipes; renderable whole (no local edits, sliders inside measured ranges): {whole} ({100 * whole / n:.1f}%), '
          f"of which {sum(bool(r['warnings']) for r in rows if not r['blockers'])} with Exposure beyond +/-1 EV")
    print(f'global-only recipes (no masks, heal, Point Color or lens blur): {len(g)} ({100 * len(g) / n:.1f}%); renderable: {gw} ({100 * gw / max(len(g), 1):.1f}% of them)')
    print(f"{'stage':12s} {'used':>6s} {'%':>6s} {'in range':>9s}")
    for st in STAGES:
        if use[st.name]: print(f'{st.name:12s} {use[st.name]:6d} {100 * use[st.name] / n:5.1f}% {100 * inr[st.name] / use[st.name]:8.1f}%')
    print('blockers and warnings (recipes affected):'); [print(f'  {k:45s} {v:6d} {100 * v / n:5.1f}%') for k, v in block.most_common(25)]
    res = {'n': len(rows), 'renderable_whole': whole, 'global_only': len(g), 'global_only_renderable': gw, 'usage': dict(use),
           'in_range': dict(inr), 'blockers': dict(block), 'rows': rows}
    if out: Path(out).write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- CLI: replicate (Mac, X batch)
REPLICATE = {   # stage -> (published eval file relative to xtools_root or this folder, tool names, scoring scale)
    'vibsat': ('git:xm_results_20261018/eval_vibsat.json', ('vibrance', 'saturation', 'vibsat'), 'tone'),
    'hsl': ('git:xm_results_20261018/eval_hsl.json', ('hsl', 'hsl_hue', 'hsl_saturation', 'hsl_luminance'), 'tone'),
    'grade': ('git:xm_results_20261018/eval_grade.json', ('grade',), 'tone'),
    'calibration': ('git:xm_results_20261018/eval_calib.json', ('calib',), 'tone'),
    'wb': ('point/eval_wb.json', ('wb',), 'tone'),
    'bw': ('point/eval_bw.json', ('bw',), 'tone'),
    'vignette': ('point/eval_vignette.json', ('vignette',), 'tone'),
    'dehaze': ('dehaze/eval.json', ('dehaze',), 'tone'),
    'curves': ('analytic/eval.json', ('curve_master', 'curve_rgb', 'param'), 'tone'),
    'sharpen': ('sharpen/eval.json', ('sharpen',), 'detail'),
}


def _settings_for(stage, tool, setting):
    """X-batch render settings -> renderer settings (bw needs the grayscale switch; sharpening is absolute there)."""
    s = {k: v for k, v in setting.items()}
    if stage == 'bw': s['ConvertToGrayscale'] = 'True'
    if stage == 'sharpen': s['Sharpness'] = num(setting.get('Sharpness')) - 40.0
    if stage == 'curves' and setting.get('curves'):
        import curves as cv
        s['curves'] = cv.parse_curves(setting['curves'])
    wb = {'delta_mired': num(setting.get('dmired')), 'delta_tint': num(setting.get('dtint'))} if stage == 'wb' else None
    return recipe_from_settings(s, wb=wb)


BASE_TOOL = {'wb': 'wb_base', 'sharpen': 'sharpen_base'}   # scored against these raw renders, not the no-op


def _key(tool, setting):
    return tool, json.dumps({k: v for k, v in setting.items() if k != 'curves'}, sort_keys=True)


def replicate(models, out=None, stages=None, clip_before=False):
    """Each stage alone on the X test photos, scored exactly as its published evaluation. Rows are matched by tool and
    settings; draws with identical non-curve settings (curves) are matched in the evaluation's sorted job order.
    clip_before: feed the published input exactly (8-bit, Display P3 clipped to sRGB, Lanczos in 8 bits) instead of the
    renderer's own extended-range read, to separate adapter errors from the out-of-gamut handling."""
    from PIL import Image
    xd = models.mod('xtools_data'); X = xd.XBatch(os.environ.get('XTOOLS_MIRROR')); res = {}
    for name, (src, tools, scale) in REPLICATE.items():
        if stages and name not in stages: continue
        why = STAGE[name].ready(models)
        if why: print(f'{name}: skipped ({why})'); continue
        path = HERE / src[4:] if src.startswith('git:') else models.p['xtools_root'] / src
        if not path.exists(): print(f'{name}: no published rows at {path}'); continue
        pub = {}
        for r in json.loads(path.read_text()):
            if r['tool'] in tools: pub.setdefault((r['asset'],) + _key(r['tool'], r['setting']), []).append(r)
        diffs, rows = [], []
        for b, a in X.test:
            pairs = {}
            for j in X.renders(a, 'T'): pairs.setdefault(j['job'].rsplit('_', 1)[0], {})[j['domain']] = j
            sel = [d for k, d in sorted(pairs.items()) if 'raw' in d and 'jpg' in d and d['raw']['tool'] in tools]
            sel = [d for d in sel if pub.get((a[:8],) + _key(d['raw']['tool'], d['raw']['setting']))]
            if not sel: continue
            rn = X.noop(b, a, 'raw'); size = Image.open(rn).size
            bt = BASE_TOOL.get(name); basej = next((j for j in X.renders(a, 'T') if bt and j['tool'] == bt and j['domain'] == 'raw'), None)
            if bt and basej is None: continue
            RN = xd.to_lab(xd.prep_u8(xd.open_rgb(X.out(basej) if basej else rn), size, scale))
            if clip_before:
                bim = xd.open_rgb(X.before(b, a)); bim = bim.resize(size, Image.LANCZOS) if bim.size != size else bim
                bfull = np.asarray(bim, np.float32) / 255
                inp = np.asarray(bim.resize((768, round(768 * size[1] / size[0])), Image.LANCZOS), np.float32) / 255 if name == 'vignette' else bfull
            else:
                before = read_before(X.before(b, a)); bfull = resize_float(before, size) if before.shape[1::-1] != size else before
                inp = resize_float(bfull, (768, round(768 * size[1] / size[0]))) if name == 'vignette' else bfull
            BF = xd.to_lab(xd.prep_u8(Image.fromarray(to_u8(bfull)), size, scale))
            for d in sel:
                j = d['raw']; r = pub[(a[:8],) + _key(j['tool'], j['setting'])].pop(0)
                Er = xd.to_lab(xd.prep_u8(xd.open_rgb(X.out(j)), size, scale)) - RN
                y, _ = render(inp, _settings_for(name, j['tool'], j['setting']), models, only={name}, skip_unsupported=True)
                Eo = xd.to_lab(xd.prep_u8(Image.fromarray(to_u8(y)), size, scale)) - BF
                ours = xd.rel(Eo, Er); diffs.append(ours - r['ours'])
                rows.append({'asset': a[:8], 'tool': j['tool'], 'effect_dE': round(float(np.linalg.norm(Er, axis=-1).mean()), 3),
                             'published': r['ours'], 'renderer': round(ours, 4)})
        if rows:
            keep = [r for r in rows if r['effect_dE'] >= 0.5 or name == 'sharpen']   # the published eligibility rule
            d = np.abs([r['renderer'] - r['published'] for r in keep]) if keep else np.zeros(1)
            res[name] = {'rows': len(rows), 'eligible': len(keep), 'eligible_median_abs_diff': float(np.median(d)), 'eligible_max_abs_diff': float(d.max()),
                         'median_published': float(np.median([r['published'] for r in keep])) if keep else None,
                         'median_renderer': float(np.median([r['renderer'] for r in keep])) if keep else None, 'all_rows': rows}
            q = res[name]
            print(f"{name:12s} eligible {q['eligible']:3d}/{len(rows):3d}  |renderer - published| median {q['eligible_median_abs_diff']:.4f} "
                  f"max {q['eligible_max_abs_diff']:.4f}   median published {q['median_published']:.3f} renderer {q['median_renderer']:.3f}", flush=True)
    if out: Path(out).write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- CLI: check-exposure (Mac, O batch)
def check_exposure(out=None):
    """Exposure +/-1 on the O batch (8 photos): analytic ACR3 operator and a plain display-space gain vs Lightroom's
    raw effect, next to Lightroom's own JPEG path, scored as §10 (384 px, relative effect error, median)."""
    from PIL import Image
    from common import SSD, case_files
    from xtools_data import open_rgb, prep_u8, rel, to_lab
    O = json.loads((SSD / 'jobs' / 'O_manifest.json').read_text()); rO = json.loads((SSD / 'out' / 'O_manifest_receipts.json').read_text())
    by = {}
    for j in O['jobs']:
        if j['job'] in rO and (j['op'] == 'noop' or j['op'].startswith('Exposure2012')): by.setdefault(j['asset'], {})[(j['op'], j['domain'])] = rO[j['job']]['output']
    res = {}
    for a, d in sorted(by.items()):
        if ('noop', 'raw') not in d: continue
        size = Image.open(d[('noop', 'raw')]).size
        RN = to_lab(prep_u8(open_rgb(d[('noop', 'raw')]), size, 'tone')); JN = to_lab(prep_u8(open_rgb(d[('noop', 'jpg')]), size, 'tone')) if ('noop', 'jpg') in d else None
        bf = read_before(case_files(a)['before_jpg']); bf = resize_float(bf, size) if bf.shape[1::-1] != size else bf
        BF = to_lab(prep_u8(Image.fromarray(to_u8(bf)), size, 'tone'))
        for (op, dom), p in d.items():
            if op == 'noop' or dom != 'raw': continue
            ev = num(op.split()[1]); Er = to_lab(prep_u8(open_rgb(p), size, 'tone')) - RN
            row = res.setdefault(op, {'acr3': [], 'display_gain': [], 'lightroom_jpeg_path': [], 'effect_dE': []})
            row['acr3'].append(rel(to_lab(prep_u8(Image.fromarray(to_u8(exposure(bf, ev))), size, 'tone')) - BF, Er))
            row['display_gain'].append(rel(to_lab(prep_u8(Image.fromarray(to_u8(srgb_enc(srgb_dec(bf) * 2.0 ** ev))), size, 'tone')) - BF, Er))
            if (op, 'jpg') in d and JN is not None: row['lightroom_jpeg_path'].append(rel(to_lab(prep_u8(open_rgb(d[(op, 'jpg')]), size, 'tone')) - JN, Er))
            row['effect_dE'].append(float(np.linalg.norm(Er, axis=-1).mean()))
    summary = {op: {k: (round(float(np.median(v)), 3) if v else None) for k, v in r.items()} | {'n': len(r['acr3'])} for op, r in res.items()}
    for op, r in summary.items(): print(op, r)
    if out: Path(out).write_text(json.dumps({'summary': summary, 'rows': res}, indent=1))
    return summary


def main(argv):
    if len(argv) < 2: sys.exit(__doc__)
    cmd, args = argv[1], argv[2:]
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    models = Models(opt('--models'))
    if cmd == 'doctor': sys.exit(0 if doctor(models) else 1)
    if cmd == 'render':
        before = read_before(args[0]); recipe = json.loads(Path(args[1]).read_text())
        if opt('--max-side'):
            n = int(opt('--max-side')); H, W = before.shape[:2]; k = n / max(H, W)
            if k < 1: before = resize_float(before, (round(W * k), round(H * k)))
        y, rec = render(before, recipe, models, clamp='--clamp' in args, skip_unsupported='--skip-unsupported' in args)
        save(y, args[2]); Path(args[2] + '.receipt.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1)); return
    if cmd == 'coverage':
        pat = args[0] if args and not args[0].startswith('--') else str(HERE.parent.parent / 'lightroom_extraction_pilot_20261011' / 'data' / 'assets' / '*' / 'edit_settings.xmp')
        paths = sorted(glob.glob(pat))
        if not paths: sys.exit(f'no recipe XMPs match {pat}')
        coverage(paths, opt('--out')); return
    if cmd == 'replicate': replicate(models, opt('--out'), opt('--stages').split(',') if opt('--stages') else None, '--clip-before' in args); return
    if cmd == 'check-exposure': check_exposure(opt('--out')); return
    sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv)
