"""Translate a recipe authored on a Lightroom DNG proxy into the before-JPEG's domain.

The before JPEG is (to ~1/255) the proxy rendered with the BEFORE settings, so everything the before state
already baked in -- as-shot white balance, the no-look Adobe Standard rendering, default capture sharpening and noise
reduction, orientation, crop and straighten -- must not be applied a second time. What remains is the
human's change from the before state, expressed in the JPEG's coordinates.

Two outputs:
  canonical  -- renderer-neutral relative actions (white balance as a mired/tint shift from the start state)
  lr_jpeg    -- a Lightroom XMP for the before JPEG, used only to check the translation in Lightroom

Every rule here is a declared assumption; `notes` lists each one applied so rows can be filtered later.
"""
import re

from dng_wb import CameraProfile, xy_to_temp_tint, D50
from xmp_edit import set_attrs, remove_element
from xmp_fields import top_level, look_name, num

K_D50, TINT_D50 = xy_to_temp_tint(*D50)   # Lightroom's reference for absolute WB on rendered files
# The BEFORE view is the proxy's own no-look rendering: Lightroom's Adobe Standard for 13/16 cameras and 26/26
# phone photos checked; three Canon proxies embed an 'Adobe Standard'/'v2' profile 0.9-3.0 dE00 away from the
# installed one and the before view follows the embedded profile (open_items/profile_std_check.py,
# profile_phone_check.py, 17 Oct). Adobe Color is therefore a real look change (~1.4 dE00), not a default
# already in the pixels; the 16 Oct rule that dropped it is retired.
BEFORE_PROFILES = {'Adobe Standard'}
# Adobe Raw profile/look swaps a developed JPEG cannot take from Lightroom; the renderer applies fitted 3D LUT
# deltas from the before render (open_items/fit_profile_luts.py; LUTs on /path/to/.../out/lut_*.npy).
LUT_PROFILES = {'Adobe Color', 'Adobe Landscape', 'Adobe Vivid', 'Adobe Portrait', 'Adobe Neutral', 'Adaptive Color'}
# Camera-matching and phone profiles: real swaps with no deployable equivalent. Phone looks tone-map per photo, so
# a pooled LUT does not transfer (Apple ProRaw 7.24 -> 6.37 dE00, Samsung/Google worse); a LUT fitted on the photo's
# own Lightroom renders does (2.0/1.7/1.5 dE00) but needs Lightroom per pair (open_items/profile_phone_luts.json).
SWAP_UNSUPPORTED = ('Camera ', 'Samsung Expert RAW', 'Apple ProRaw', 'Google Pixel')
# Lightroom rendered-file incremental WB -> canonical [delta_mired, delta_tint] (incremental_wb_scale.json;
# one Lab-matched scene, approximate): [dm, dt] = INC_TO_CANONICAL @ [IncrementalTemperature, IncrementalTint]
INC_TO_CANONICAL = [[-1.98, -0.4778], [-0.0253, 0.6413]]        # assumed baked into a raw proxy's BEFORE render
RAW_DEFAULT_SHARPNESS = 40.0
RAW_DEFAULT_COLOR_NR = 25.0
GEOMETRY_RESET = {'CropTop': '0', 'CropLeft': '0', 'CropBottom': '1', 'CropRight': '1', 'CropAngle': '0',
                  'CropConstrainToWarp': '0', 'HasCrop': 'False', 'PerspectiveVertical': '0',
                  'PerspectiveHorizontal': '0', 'PerspectiveRotate': '0', 'PerspectiveScale': '100',
                  'PerspectiveAspect': '0', 'PerspectiveX': '0', 'PerspectiveY': '0', 'PerspectiveUpright': '0',
                  'UprightVersion': None, 'UprightCenterMode': None, 'UprightCenterNormX': None,
                  'UprightCenterNormY': None, 'UprightFocalMode': None, 'UprightFocalLength35mm': None,
                  'UprightPreview': None, 'UprightTransformCount': None, 'UprightDependentDigest': None,
                  'UprightGuidedDependentDigest': None, 'UprightFourSegmentsCount': None,
                  'LensProfileEnable': '0', 'LensManualDistortionAmount': '0'}


def orient(o, a, b):
    """Unrotated-frame normalized (a, b) -> upright normalized, for EXIF orientation o."""
    return {1: (a, b), 3: (1 - a, 1 - b), 6: (1 - b, a), 8: (b, 1 - a)}[o]






def manual_perspective(A):
    return any(abs(num(A.get(k), 0) or 0) > 1e-6 for k in ('PerspectiveVertical', 'PerspectiveHorizontal', 'PerspectiveRotate', 'PerspectiveAspect')) \
        or (num(A.get('PerspectiveScale'), 100) or 100) != 100


def remap_masks(xmp: bytes, A: dict, notes: list, src_size=None, homography=None) -> bytes:
    """Move analytic and brush mask coordinates from the proxy's unrotated frame into the before JPEG's frame.

    homography: optional {'H', 'src_size', 'dst_size'} from geometry_upright/estimate_homography.py, used when
    the recipe's geometry has no usable Adobe matrix (manual perspective, Guided Upright without a matrix)."""
    import math, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'open_items'))
    from geometry import Frame, HomographyFrame
    text = xmp.decode('utf-8')
    if not re.search(r'crs:What="Mask/(Gradient|CircularGradient|Paint)"', text):
        return xmp
    mode = int(num(A.get('PerspectiveUpright'), 0) or 0)
    unmodelled = ('upright_matrix_missing' if mode and A.get(f'UprightTransform_{mode}') is None
                  else 'manual_perspective' if manual_perspective(A) else None)
    if unmodelled and homography is None:
        notes.append(f'analytic_masks_not_remapped:{unmodelled}'); return xmp
    if unmodelled:
        fr = HomographyFrame(xmp, homography['H'], homography['src_size'], homography['dst_size'])
        notes.append(f'analytic_masks_estimated_homography:{unmodelled}')
    else:
        W, H = src_size if src_size and all(src_size) else (3, 2)
        fr = Frame(xmp, W, H)
    jw, jh = fr.jpeg_dims()                                          # JPEG-frame size for pixel-space angles
    put = lambda t, k, v: re.sub(r'crs:%s="[^"]*"' % k, f'crs:{k}="{v:.6f}"', t)
    count = {'Gradient': 0, 'CircularGradient': 0, 'Paint': 0}

    def fix_attr_tag(m):
        tag = m.group(0); kind = re.search(r'crs:What="Mask/(\w+)"', tag).group(1)
        g = lambda k: num(re.search(r'crs:%s="([^"]*)"' % k, tag).group(1))
        if kind == 'Gradient':
            for px, py in (('ZeroX', 'ZeroY'), ('FullX', 'FullY')):
                x, y = fr.map(g(px), g(py)); tag = put(put(tag, px, x), py, y)
        elif kind == 'CircularGradient':
            # (Left, Top) and (Right, Bottom) are opposite corners of the ellipse's bounding rectangle, which is
            # rotated by Angle in pixel space (open_items/radial_model.py: 48/48 synthetic Lightroom renders at
            # IoU >= 0.998). So both corners map as points and the angle gains the frame's local rotation
            # (straighten, Upright, EXIF quarter turns), measured at the ellipse centre. Angles are written in
            # (-180, 180]: Lightroom mishandles 0-360 values near 360 (mask check, 16 Oct).
            # Lightroom only reads Angle in [-45, 45] (all 445 pilot radials; |Angle| > 45 draws nothing,
            # radial_convention.py round 4), so the result is re-expressed with the angle folded into that range
            # by quarter turns (semi-axes swap on odd turns) and corners rebuilt with a positive half-diagonal.
            # The ellipse boundary (360 points) is carried through the frame map and replaced by the ellipse with the
            # same area centroid and second moments: exact for crop, straighten, resize and EXIF turns; the
            # moment-optimal ellipse under Upright perspective, where an ellipse does not stay an ellipse.
            import numpy as _np
            L, T, R, B = g('Left'), g('Top'), g('Right'), g('Bottom')
            W0, H0 = fr.src_dims()
            th0 = math.radians(g('Angle') or 0.0); c0, s0 = math.cos(th0), math.sin(th0)
            dx, dy = (R - L) * W0, (B - T) * H0                                 # corner diagonal, source pixels
            a0, b0 = abs(dx * c0 + dy * s0) / 2, abs(-dx * s0 + dy * c0) / 2
            cx, cy = (L + R) / 2 * W0, (T + B) / 2 * H0
            t = _np.linspace(0, 2 * math.pi, 360, endpoint=False)
            px = cx + a0 * _np.cos(t) * c0 - b0 * _np.sin(t) * s0; py = cy + a0 * _np.cos(t) * s0 + b0 * _np.sin(t) * c0
            Q = _np.array([fr.map(x / W0, y / H0) for x, y in zip(px, py)]) * [jw, jh]
            x, y = Q[:, 0], Q[:, 1]; xn, yn = _np.roll(x, -1), _np.roll(y, -1); cr = x * yn - xn * y
            A2 = cr.sum()                                                          # twice the signed area
            Cx, Cy = ((x + xn) * cr).sum() / (3 * A2), ((y + yn) * cr).sum() / (3 * A2)
            sxx = ((x * x + x * xn + xn * xn) * cr).sum() / (6 * A2) - Cx * Cx
            syy = ((y * y + y * yn + yn * yn) * cr).sum() / (6 * A2) - Cy * Cy
            sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cr).sum() / (12 * A2) - Cx * Cy
            ev, V = _np.linalg.eigh(_np.array([[sxx, sxy], [sxy, syy]]))
            sa, sb = 2 * math.sqrt(max(ev[1], 0)), 2 * math.sqrt(max(ev[0], 0)); th = math.atan2(V[1, 1], V[0, 1])
            Cx, Cy = Cx / jw, Cy / jh
            k = round(math.degrees(th) / 90.0); th -= math.radians(90.0 * k)
            if k % 2: sa, sb = sb, sa
            hx, hy = sa * math.cos(th) - sb * math.sin(th), sa * math.sin(th) + sb * math.cos(th)
            for key, v in (('Left', Cx - hx / jw), ('Top', Cy - hy / jh), ('Right', Cx + hx / jw), ('Bottom', Cy + hy / jh)):
                tag = put(tag, key, v)
            tag = put(tag, 'Angle', math.degrees(th))
        count[kind] += 1
        return tag

    text = re.sub(r'<rdf:li\b[^>]*crs:What="Mask/(?:Gradient|CircularGradient)"[^>]*>', fix_attr_tag, text)

    def fix_paint(m):  # <rdf:Description crs:What="Mask/Paint" ... crs:Radius=..> ... <crs:Dabs>...</crs:Dabs>
        block = m.group(0)
        block = re.sub(r'crs:Radius="([^"]*)"', lambda r: f'crs:Radius="{float(r.group(1)) * fr.scale():.6f}"', block, count=1)
        block = re.sub(r'd ([0-9.eE+-]+) ([0-9.eE+-]+)', lambda d: 'd %.6f %.6f' % fr.map(float(d.group(1)), float(d.group(2))), block)
        count['Paint'] += 1
        return block
    text = re.sub(r'crs:What="Mask/Paint".*?</crs:Dabs>', fix_paint, text, flags=re.S)
    notes.append('analytic_masks_remapped:%d' % sum(count.values()))
    return text.encode('utf-8')


def translate(after_xmp: bytes, before_xmp: bytes, profile: CameraProfile, homography=None):
    A, B = top_level(after_xmp), top_level(before_xmp)
    tiff_o = re.search(rb'tiff:Orientation="(\d)"', after_xmp)
    A['tiff:Orientation'] = tiff_o.group(1).decode() if tiff_o else '1'
    notes, canonical, edits = [], {}, {}
    raw_origin = profile.model != 'JPEG'
    canonical['source_domain'] = 'raw_proxy' if raw_origin else 'rendered_proxy'

    # 1. White balance: a shift from the start state, never an absolute Kelvin.
    wb = A.get('WhiteBalance', 'As Shot')
    if raw_origin and wb != 'As Shot' and A.get('Temperature') is not None:
        _, (k0, t0) = profile.as_shot()
        k1, t1 = num(A['Temperature']), num(A.get('Tint'), 0)
        dm, dt = 1e6 / k1 - 1e6 / k0, t1 - t0
        canonical['wb'] = {'delta_mired': round(dm, 2), 'delta_tint': round(dt, 2), 'from': f'{wb} vs as-shot {k0:.0f}K/{t0:+.1f}'}
        edits.update({'WhiteBalance': 'Custom', 'Temperature': f'{1e6 / (1e6 / K_D50 + dm):.0f}',
                      'Tint': f'{TINT_D50 + dt:+.0f}', 'IncrementalTemperature': None, 'IncrementalTint': None})
        notes.append('wb_absolute_to_relative')
    elif raw_origin:
        canonical['wb'] = {'delta_mired': 0.0, 'delta_tint': 0.0, 'from': 'As Shot'}
        edits.update({'WhiteBalance': 'As Shot', 'Temperature': None, 'Tint': None})
    else:
        it, itn = num(A.get('IncrementalTemperature'), 0) or 0, num(A.get('IncrementalTint'), 0) or 0
        dm = INC_TO_CANONICAL[0][0] * it + INC_TO_CANONICAL[0][1] * itn
        dt = INC_TO_CANONICAL[1][0] * it + INC_TO_CANONICAL[1][1] * itn
        canonical['wb'] = {'delta_mired': round(dm, 2), 'delta_tint': round(dt, 2), 'approximate': 'from Lightroom incremental scale',
                           'lr_incremental_temperature': it, 'lr_incremental_tint': itn}
        notes.append('wb_already_relative')

    # 2. Profile/look: the before pixels carry the no-look Adobe Standard rendering.
    out = after_xmp
    look = look_name(after_xmp)
    if raw_origin:
        edits.update({'CameraProfile': None, 'CameraProfileDigest': None})
        cam = A.get('CameraProfile') or ''
        name = look if look is not None else (cam if cam.startswith(('Adobe Standard', 'Camera ')) else None)
        name = 'Adobe Standard' if name in ('Adobe Standard', 'Adobe Standard v2') else name
        if name is None or name in BEFORE_PROFILES:
            out = remove_element(out, 'Look')
            notes.append('profile_matches_before')
            canonical['look'] = None
        elif name in LUT_PROFILES:
            out = remove_element(out, 'Look')
            canonical['look'] = {'name': name, 'apply': 'renderer LUT delta from the before (Adobe Standard) render'}
            notes.append('profile_lut')
        elif name.startswith(SWAP_UNSUPPORTED):
            canonical['look'] = {'name': name, 'apply': 'unsupported profile swap'}
            notes.append('profile_swap_approx')
        else:   # creative looks transfer to rendered files (mismatch 0.07-0.18 over 8 photos)
            canonical['look'] = {'name': name, 'apply': 'creative look carried over'}
            notes.append('creative_look_transfers')

    # 3. Capture sharpening / colour NR defaults already baked into the before render.
    if raw_origin:
        s0 = num(B.get('Sharpness'), RAW_DEFAULT_SHARPNESS)
        c0 = num(B.get('ColorNoiseReduction'), RAW_DEFAULT_COLOR_NR)
        s1, c1 = num(A.get('Sharpness'), s0), num(A.get('ColorNoiseReduction'), c0)
        edits.update({'Sharpness': f'{max(0.0, s1 - s0):.0f}', 'ColorNoiseReduction': f'{max(0.0, c1 - c0):.0f}'})
        canonical['detail_delta'] = {'sharpness': s1 - s0, 'color_nr': c1 - c0}
        if s1 < s0 or c1 < c0:
            notes.append('detail_reduction_not_representable_on_jpeg')

    # 4. Geometry is baked into the before JPEG: masks move into its frame, then geometry resets.
    lens_changed = A.get('LensProfileEnable', '0') != B.get('LensProfileEnable', A.get('LensProfileEnable', '0'))
    if A.get('LensProfileEnable') == '1':
        notes.append('lens_profile_enabled_in_final' + ('_changed' if lens_changed else ''))
    out = remap_masks(out, A, notes, getattr(profile, 'size', None), homography)
    if re.search(rb'crs:What="Mask/Image"', out):
        notes.append('ai_masks_need_redetection')
    edits.update(GEOMETRY_RESET)
    out = set_attrs(out, edits)
    out = re.sub(rb'tiff:Orientation="\d"', b'tiff:Orientation="1"', out)
    canonical['geometry'] = 'identity (baked into before)'
    return {'canonical': canonical, 'lr_jpeg_xmp': out, 'notes': notes}
