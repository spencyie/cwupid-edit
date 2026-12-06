"""Per-pair translation flags: the corpus-wide version of translate.py, shared by the local and R2 runs."""
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dng_wb import CameraProfile, xy_to_temp_tint, D50  # noqa: E402
from translate import translate  # noqa: E402
from xmp_fields import top_level, look_name, num  # noqa: E402

K_D50, T_D50 = xy_to_temp_tint(*D50)
# Notes that mean the translated recipe is not yet a faithful JPEG-domain label.
BLOCKING = ('profile_swap_approx', 'ai_mask_raster_missing', 'analytic_masks_not_remapped', 'brush_mask_not_remapped',
            'radial_with_angle_not_remapped', 'lens_profile_enabled_in_final_changed', 'upright_mode_unsupported',
            'heal_area_large', 'translate_error')
# v2 (open-items pass): AI masks use the embedded Adobe raster moved into the JPEG frame; sharpening/NR
# reductions below the raw default are minor; heal/remove under HEAL_LIMIT of the frame is masked out
# of the fidelity metric; Auto Upright (mode 1) geometry is supported. v4: see `unmodelled` below.
HEAL_LIMIT = 0.02
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'open_items'))
from heal_coverage import coverage as heal_coverage  # noqa: E402
PRESENCE_RISK = 50   # |Clarity|, |Texture| or |Dehaze| at or above this behaved differently on JPEGs (Negroni remix)

_TAGS = {50708: 'UniqueCameraModel', 50721: 'ColorMatrix1', 50722: 'ColorMatrix2', 50723: 'CameraCalibration1',
         50724: 'CameraCalibration2', 50727: 'AnalogBalance', 50728: 'AsShotNeutral', 50729: 'AsShotWhiteXY',
         50778: 'CalibrationIlluminant1', 50779: 'CalibrationIlluminant2', 50964: 'ForwardMatrix1', 50965: 'ForwardMatrix2', 256: 'ImageWidth', 257: 'ImageLength'}
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}


def dng_tags_from_bytes(buf, fetch):
    """IFD0 colour tags from a DNG prefix; `fetch(offset, size)` returns bytes beyond the prefix when needed."""
    bo = '<' if buf[:2] == b'II' else '>'
    def get(off, size):
        return buf[off:off + size] if off + size <= len(buf) else fetch(off, size)
    ifd = struct.unpack(bo + 'I', buf[4:8])[0]
    n = struct.unpack(bo + 'H', get(ifd, 2))[0]
    ents = get(ifd + 2, 12 * n)
    out = {}
    for k in range(n):
        tag, typ, cnt, val = struct.unpack(bo + 'HHI4s', ents[12 * k:12 * k + 12])
        if tag not in _TAGS:
            continue
        size = _SIZE.get(typ, 1) * cnt
        raw = val[:size] if size <= 4 else get(struct.unpack(bo + 'I', val)[0], size)
        if typ == 2:
            v = raw.split(b'\0')[0].decode(errors='replace')
        elif typ in (5, 10):
            vals = struct.unpack(bo + '%d%s' % (2 * cnt, 'I' if typ == 5 else 'i'), raw)
            v = [vals[i] / vals[i + 1] for i in range(0, len(vals), 2)]
        elif typ == 3:
            v = list(struct.unpack(bo + '%dH' % cnt, raw))
        elif typ == 4:
            v = list(struct.unpack(bo + '%dI' % cnt, raw))
        else:
            continue
        if tag in (50778, 50779, 256, 257) and isinstance(v, list):
            v = v[0]
        out[_TAGS[tag]] = v
    return out


def analyze_pair(before_xmp: bytes, after_xmp: bytes, profile: CameraProfile) -> dict:
    A = top_level(after_xmp)
    raw_origin = profile.model != 'JPEG'
    row = {'source_domain': 'raw_proxy' if raw_origin else 'rendered_proxy', 'camera': profile.model}
    wb = A.get('WhiteBalance', 'As Shot')
    row['wb_mode'] = wb
    if raw_origin and wb != 'As Shot' and A.get('Temperature') is not None:
        _, (k0, t0) = profile.as_shot()
        k1, t1 = num(A['Temperature']), num(A.get('Tint'), 0)
        k0, t0 = float(k0), float(t0)
        intended = 1e6 / k1 - 1e6 / k0
        copied = float(1e6 / k1 - 1e6 / K_D50)
        row.update(wb_kind='raw_absolute', as_shot_K=round(k0), delta_mired=round(intended, 2), delta_tint=round(t1 - t0, 2),
                   copy_error_mired=round(copied - intended, 2), copy_error_tint=round(t0 - T_D50, 2),
                   wrong_direction=bool(abs(intended) > 10 and abs(copied) > 10 and intended * copied < 0))
    elif raw_origin:
        row.update(wb_kind='raw_as_shot', delta_mired=0.0, delta_tint=0.0, copy_error_mired=0.0)
    else:
        row.update(wb_kind='rendered_relative', lr_incremental_temperature=num(A.get('IncrementalTemperature'), 0),
                   lr_incremental_tint=num(A.get('IncrementalTint'), 0), copy_error_mired=0.0)
    try:
        notes = translate(after_xmp, before_xmp, profile)['notes']
    except Exception as e:  # malformed or unexpected structures are flagged, never silently dropped
        notes = [f'translate_error:{type(e).__name__}']
    text = after_xmp.decode('utf-8', 'replace')
    up_mode = int(num(A.get('PerspectiveUpright'), 0) or 0)
    from translate import manual_perspective
    # v4: geometry with no usable Adobe matrix (Guided Upright without UprightTransform, manual perspective
    # sliders) is recovered per pair as one source_render -> before homography (geometry_upright/
    # estimate_homography.py: 40/40 Upright cases, 38 within 5/255). The pass has no images, so such pairs
    # are flagged for that per-pair estimate at dataset build instead of being blocked.
    unmodelled = bool((up_mode and A.get(f'UprightTransform_{up_mode}') is None) or manual_perspective(A))
    if unmodelled:
        notes = [n.replace('analytic_masks_not_remapped:', 'masks_need_estimated_homography:') for n in notes]
        notes.append('geometry_estimated_homography_required')
    digests = set(re.findall(r'crs:What="Mask/Image"[^>]*?crs:MaskDigest="([0-9A-F]{32})"', text)) | \
              set(re.findall(r'crs:MaskDigest="([0-9A-F]{32})"[^>]*?crs:What="Mask/Image"', text))
    if 'ai_masks_need_redetection' in notes:
        notes.remove('ai_masks_need_redetection')
        missing = [d for d in digests if f'crs:Table_{d}=' not in text]
        notes.append('ai_mask_raster_missing' if (missing or not digests) else 'ai_masks_from_embedded_raster')
    cov, nspots = heal_coverage(after_xmp)
    if nspots:
        notes.append('heal_area_large' if cov > HEAL_LIMIT else 'heal_masked_in_metric')
    has_crop = A.get('HasCrop') == 'True' and any(num(A.get(k), d) != d for k, d in (('CropLeft', 0), ('CropTop', 0), ('CropRight', 1), ('CropBottom', 1)))
    presence = {k: num(A.get(k), 0) or 0 for k in ('Clarity2012', 'Texture', 'Dehaze')}
    lb = re.search(r'<crs:LensBlur\b([^>]*)', text)
    pc = re.search(r'<crs:PointColors>(.*?)</crs:PointColors>', text, re.S)
    row.update(
        look=look_name(after_xmp), notes=notes,
        ai_masks=len(re.findall(r'crs:What="Mask/Image"', text)),
        analytic_masks=len(re.findall(r'crs:What="Mask/(?:Gradient|CircularGradient)"', text)),
        brush_masks=len(re.findall(r'crs:What="Mask/Paint"', text)),
        range_masks=len(re.findall(r'crs:What="Mask/RangeMask"', text)),
        lens_blur=bool(lb and 'crs:Active="true"' in lb.group(1)),
        point_color=bool(pc and any(abs(float(x) + 1) > 1e-6 for li in re.findall(r'<rdf:li>([^<]*)</rdf:li>', pc.group(1))
                                     for x in li.split(',') if x.strip())),
        heal_remove=bool(nspots), heal_coverage=round(cov, 4),
        crop_label=bool(has_crop and not unmodelled), needs_homography=unmodelled, crop_angle=num(A.get('CropAngle'), 0) if has_crop else 0.0,
        presence_max=max(abs(v) for v in presence.values()),
    )
    row['operator_domain_risk'] = row['presence_max'] >= PRESENCE_RISK
    row['hard_family'] = row['lens_blur'] or row['point_color']
    row['clean'] = not any(n.startswith(BLOCKING) for n in notes) and not row['hard_family']
    row['clean_low_risk'] = row['clean'] and not row['operator_domain_risk']
    return row
