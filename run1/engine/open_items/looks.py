"""Creative looks (crs:Look) on a JPEG without Lightroom: decode the look's tables and apply them.

A recipe's Look names a profile by UUID and lists its tables by digest (LookTable, RGBTable); the table data lives
in the installed profile XMP (Adobe's creative profiles under /Library/Application Support/Adobe/CameraRaw/Settings),
or, for third-party looks, in the recipe itself (crs:Table_<digest>). Encoding (observed): Adobe base-85
(ai_mask_tables.decode_table) -> uint32 LE uncompressed length + zlib stream.
  LookTable: 5 x uint32 header (0, 1, hue, sat, val divisions) then hue*sat*val x (hue shift deg, sat scale,
             val scale) float32, value index slowest, saturation fastest (DNG HueSatMap layout), then 1 x uint32.
  RGBTable:  4 x uint32 (1, 1, dims=3, divisions) then div^3 x 3 uint16 = output - identity (mod 2^16, /65535),
             blue index fastest; trailer uint32 primaries, gamma, gamut + float64 min/max amount.
             Enums as the DNG SDK's dng_rgb_table: primaries 0 sRGB, 1 Adobe RGB, 2 ProPhoto, 3 P3, 4 Rec.2020;
             gamma 0 linear, 1 sRGB, 2 1.8, 3 2.2, 4 Rec.2020; gamut 0 clip, 1 extend.
Application on a JPEG (Lightroom's rendered-file path): sRGB -> linear ProPhoto (D50) -> LookTable in HSV ->
RGBTable in its own primaries/gamma, blended by RGBTableAmount x look Amount -> sRGB.
"""
import functools, os, re, struct, zlib
from pathlib import Path

import numpy as np
from ai_mask_tables import decode_table

PROFILE_DIRS = [Path('/Library/Application Support/Adobe/CameraRaw/Settings'),
                Path('/Applications/Adobe Lightroom Classic/Adobe Lightroom Classic.app/Contents/Resources/Settings')]
# A machine without Lightroom (the burner) points LOOKS_PROFILE_DIRS (':'-separated) at a copy of those folders.
PROFILE_DIRS = [Path(d).expanduser() for d in os.environ.get('LOOKS_PROFILE_DIRS', '').split(':') if d] + PROFILE_DIRS
SRGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
PP2XYZ = np.array([[0.7976749, 0.1351917, 0.0313534], [0.2880402, 0.7118741, 0.0000857], [0.0, 0.0, 0.8252100]])
ADOBE2XYZ = np.array([[0.5767309, 0.1855540, 0.1881852], [0.2973769, 0.6273491, 0.0752741], [0.0270343, 0.0706872, 0.9911085]])
P3_2XYZ = np.array([[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869], [0.0, 0.0451134, 1.0439444]])
REC2020_2XYZ = np.array([[0.6369580, 0.1446169, 0.1688810], [0.2627002, 0.6779981, 0.0593017], [0.0, 0.0280727, 1.0609851]])
D65_TO_D50 = np.array([[1.0478112, 0.0228866, -0.0501270], [0.0295424, 0.9904844, -0.0170491], [-0.0092345, 0.0150436, 0.7521316]])
# all matrices to/from ProPhoto linear (D50); D65-referred spaces adapted with Bradford
TO_PP = {0: np.linalg.inv(PP2XYZ) @ D65_TO_D50 @ SRGB2XYZ, 1: np.linalg.inv(PP2XYZ) @ D65_TO_D50 @ ADOBE2XYZ, 2: np.eye(3),
         3: np.linalg.inv(PP2XYZ) @ D65_TO_D50 @ P3_2XYZ, 4: np.linalg.inv(PP2XYZ) @ D65_TO_D50 @ REC2020_2XYZ}


def srgb_dec(v): return np.where(v > 0.04045, ((np.clip(v, 0, None) + 0.055) / 1.055) ** 2.4, v / 12.92)
def srgb_enc(v): return np.where(v > 0.0031308, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - 0.055, 12.92 * v)


def gamma_enc(v, g):
    v = np.clip(v, 0, None)
    return {0: lambda: v, 1: lambda: srgb_enc(v), 2: lambda: v ** (1 / 1.8), 3: lambda: v ** (1 / 2.2),
            4: lambda: np.where(v < 0.018053968510807, 4.5 * v, 1.09929682680944 * v ** 0.45 - 0.09929682680944)}[g]()


def gamma_dec(v, g):
    v = np.clip(v, 0, None)
    return {0: lambda: v, 1: lambda: srgb_dec(v), 2: lambda: v ** 1.8, 3: lambda: v ** 2.2,
            4: lambda: np.where(v < 0.081242858298635, v / 4.5, ((v + 0.09929682680944) / 1.09929682680944) ** (1 / 0.45))}[g]()


@functools.lru_cache(None)
def _all_tables():
    """digest -> encoded table string, and look UUID/name -> profile parameters, from the installed profiles."""
    tables, profiles = {}, {}
    for root in PROFILE_DIRS:
        if not root.exists(): continue
        for p in root.rglob('*.xmp'):
            t = p.read_text('utf-8', 'replace')
            for d, s in re.findall(r'crs:Table_([0-9A-F]{32})="([^"]*)"', t): tables.setdefault(d, s)
            u = re.search(r'crs:UUID="([0-9A-F]+)"', t)
            if u and 'PresetType="Look"' in t: profiles.setdefault(u.group(1), t)
    return tables, profiles


def _payload(s):
    raw = decode_table(s); n = struct.unpack('<I', raw[:4])[0]; d = zlib.decompress(raw[4:]); assert len(d) == n
    return d


@functools.lru_cache(None)
def look_table(digest, extra=None):
    d = _payload(_lookup(digest, extra)); hdr = struct.unpack('<5I', d[:20]); nh, ns, nv = hdr[2:5]
    m = np.frombuffer(d[20:20 + nh * ns * nv * 12], '<f4').reshape(nv, nh, ns, 3).astype(np.float64)
    tail = struct.unpack('<I', d[20 + nh * ns * nv * 12:24 + nh * ns * nv * 12])[0] if len(d) >= 24 + nh * ns * nv * 12 else None
    return {'header': hdr, 'trailer': tail, 'map': m}


@functools.lru_cache(None)
def rgb_table(digest, extra=None):
    d = _payload(_lookup(digest, extra)); _, _, dims, n = struct.unpack('<4I', d[:16]); assert dims == 3
    s = np.frombuffer(d[16:16 + n ** 3 * 6], '<u2').reshape(n, n, n, 3).astype(np.int64)
    idx = np.round(np.arange(n) * 65535 / (n - 1)).astype(np.int64)
    ident = np.stack(np.meshgrid(idx, idx, idx, indexing='ij'), -1)
    out = ((s + ident) % 65536) / 65535.0
    tail = d[16 + n ** 3 * 6:]
    prim, gam, gamut = struct.unpack('<3I', tail[:12]); mn, mx = struct.unpack('<2d', tail[12:28]) if len(tail) >= 28 else (0.0, 1.0)
    return {'table': out, 'primaries': prim, 'gamma': gam, 'gamut': gamut, 'min': mn, 'max': mx}


_EXTRA = {}
def _lookup(digest, extra):
    if extra and digest in _EXTRA.get(extra, {}): return _EXTRA[extra][digest]
    return _all_tables()[0][digest]


def register_recipe_tables(key, xmp_text):
    """Third-party looks embed their tables in the recipe XMP."""
    _EXTRA[key] = dict(re.findall(r'crs:Table_([0-9A-F]{32})="([^"]*)"', xmp_text))


# ---------------- application ----------------
def rgb_to_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(-1); gap = v - rgb.min(-1); s = np.where(v > 0, gap / np.maximum(v, 1e-12), 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        h = np.where(r == v, (g - b) / gap, np.where(g == v, 2 + (b - r) / gap, 4 + (r - g) / gap))
    h = np.where(gap > 0, h % 6, 0)
    return h, s, v


def hsv_to_rgb(h, s, v):
    h = h % 6; i = np.floor(h).astype(int) % 6; f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v]); g = np.choose(i, [t, v, v, q, p, p]); b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def apply_hue_sat_map(pp_lin, lt, amount=1.0, v_encoding='srgb'):
    if v_encoding == 'srgb_rgb':     # DNG table encoding sRGB: the whole HSV lookup runs on sRGB-encoded channels
        return srgb_dec(apply_hue_sat_map(srgb_enc(np.clip(pp_lin, 0, None)), lt, amount, 'linear'))
    m = lt['map']; nv, nh, ns, _ = m.shape
    h, s, v = rgb_to_hsv(pp_lin)
    ve = srgb_enc(v) if v_encoding == 'srgb' else v
    hf = h * nh / 6; sf = s * (ns - 1); vf = np.clip(ve, 0, 1) * (nv - 1) if nv > 1 else np.zeros_like(ve)
    h0 = np.floor(hf).astype(int); th = hf - h0; h0 %= nh; h1 = (h0 + 1) % nh
    s0 = np.clip(np.floor(sf).astype(int), 0, max(ns - 2, 0)); ts = np.clip(sf - s0, 0, 1); s1 = np.minimum(s0 + 1, ns - 1)
    v0 = np.clip(np.floor(vf).astype(int), 0, max(nv - 2, 0)); tv = np.clip(vf - v0, 0, 1); v1 = np.minimum(v0 + 1, nv - 1)
    out = 0
    for vi, wv in ((v0, 1 - tv), (v1, tv)):
        for hi, wh in ((h0, 1 - th), (h1, th)):
            for si, ws in ((s0, 1 - ts), (s1, ts)):
                out = out + (wv * wh * ws)[..., None] * m[vi, hi, si]
    dh, ss, vs = out[..., 0], out[..., 1], out[..., 2]
    dh, ss, vs = dh * amount, 1 + (ss - 1) * amount, 1 + (vs - 1) * amount
    h2 = h + dh * 6 / 360; s2 = np.clip(s * ss, 0, 1)
    if v_encoding == 'srgb': v2 = srgb_dec(np.clip(ve * vs, 0, None))
    else: v2 = v * vs
    return hsv_to_rgb(h2, s2, v2)


def lut3(x, table):
    n = table.shape[0]; f = np.clip(x, 0, 1) * (n - 1); i0 = np.clip(np.floor(f).astype(int), 0, n - 2); t = f - i0
    out = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (t[..., 0] if dr else 1 - t[..., 0]) * (t[..., 1] if dg else 1 - t[..., 1]) * (t[..., 2] if db else 1 - t[..., 2])
                out = out + w[..., None] * table[i0[..., 0] + dr, i0[..., 1] + dg, i0[..., 2] + db]
    return out


def lut3_tetra(x, table):
    n = table.shape[0]; f = np.clip(x, 0, 1) * (n - 1); i = np.clip(np.floor(f).astype(int), 0, n - 2); t = f - i
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    def T(dr, dg, db): return table[i[..., 0] + dr, i[..., 1] + dg, i[..., 2] + db]
    c000, c111 = T(0, 0, 0), T(1, 1, 1)
    out = np.zeros(x.shape)
    cases = [(r >= g) & (g >= b), (r >= b) & (b > g), (b > r) & (r >= g), (g > r) & (r >= b), (g >= b) & (b > r), (b > g) & (g > r)]
    verts = [((1, 0, 0), (1, 1, 0), r, g, b), ((1, 0, 0), (1, 0, 1), r, b, g), ((0, 0, 1), (1, 0, 1), b, r, g),
             ((0, 1, 0), (1, 1, 0), g, r, b), ((0, 1, 0), (0, 1, 1), g, b, r), ((0, 0, 1), (0, 1, 1), b, g, r)]
    for m, (v1, v2, t1, t2, t3) in zip(cases, verts):
        c1, c2 = T(*v1), T(*v2)
        val = (1 - t1)[..., None] * c000 + (t1 - t2)[..., None] * c1 + (t2 - t3)[..., None] * c2 + t3[..., None] * c111
        out = np.where(m[..., None], val, out)
    return out


TETRA = True


def apply_rgb_table(pp_lin, rt, amount):
    M = TO_PP[rt['primaries']]; x = pp_lin @ np.linalg.inv(M).T
    e = gamma_enc(np.clip(x, 0, 1) if rt['gamut'] == 0 else x, rt['gamma'])
    y = e + amount * ((lut3_tetra if TETRA else lut3)(e, rt['table']) - e)
    return gamma_dec(y, rt['gamma']) @ M.T


def parse_look(look_xml):
    def a(k):
        m = re.search(r'crs:%s="([^"]*)"' % k, look_xml); return m.group(1) if m else None
    return {'name': a('Name'), 'uuid': a('UUID'), 'amount': float(a('Amount') or 1), 'look_table': a('LookTable'),
            'rgb_table': a('RGBTable'), 'rgb_amount': float(a('RGBTableAmount') or 1)}


def apply_look(u8, look, v_encoding='linear', amount_mode='rgb_only', extra=None, pp_lin=None):
    """uint8 sRGB (or float linear ProPhoto via pp_lin) -> uint8 sRGB with the look applied the way Lightroom
    applies it to a rendered file. Defaults = the variant closest to Lightroom on the pilot photo: value axis linear,
    the look table at full strength and the RGB table at RGBTableAmount x look Amount."""
    pp = srgb_dec(u8.astype(np.float64) / 255) @ TO_PP[0].T if pp_lin is None else pp_lin
    amt = look['amount']
    if look['look_table']:
        pp = apply_hue_sat_map(pp, look_table(look['look_table'], extra), amount=amt if amount_mode != 'rgb_only' else 1.0, v_encoding=v_encoding)
    if look['rgb_table']:
        rt = rgb_table(look['rgb_table'], extra)
        pp = apply_rgb_table(pp, rt, np.clip(look['rgb_amount'] * amt, rt['min'], rt['max']))
    out = srgb_enc(pp @ np.linalg.inv(TO_PP[0]).T)
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8)
