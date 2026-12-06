"""Lightroom check of mask geometry: do remapped local masks hit the same pixels on the before JPEG as the
original masks do on the raw proxy? Each kept correction is replaced by a +1 EV marker (LocalExposure2012
0.25) so only placement is compared, not operator response. Effect map = L* change vs that path's no-op render.
"""
import io, json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PILOT, SSD, case_files, jpeg_packet, dng_packet, write_job
from dng_wb import CameraProfile, read_dng_tags
import translate as T
from xmp_edit import minimal_packet
from xmp_fields import top_level

ANALYTIC = ('Mask/Gradient', 'Mask/CircularGradient', 'Mask/Paint', 'Mask/Aggregate')


def top_level_items(seq_xml: str):
    """Top-level <rdf:li>...</rdf:li> items of an rdf:Seq, respecting nesting."""
    items, depth, start = [], 0, None
    for m in re.finditer(r'<rdf:li\b[^>]*?(/?)>|</rdf:li>', seq_xml):
        tok = m.group(0)
        if tok.startswith('</'):
            depth -= 1
            if depth == 0:
                items.append(seq_xml[start:m.end()])
        elif m.group(1) == '/':
            if depth == 0:
                items.append(tok)
        else:
            if depth == 0:
                start = m.start()
            depth += 1
    return items


def marker_block(xmp: bytes):
    """MaskGroupBasedCorrections reduced to corrections whose masks are all analytic/brush, as +1 EV markers."""
    t = xmp.decode('utf-8')
    m = re.search(r'<crs:MaskGroupBasedCorrections>.*?</crs:MaskGroupBasedCorrections>', t, re.S)
    if not m:
        return None, 0
    blk = m.group(0)
    inner = re.search(r'<crs:MaskGroupBasedCorrections>\s*<rdf:Seq>(.*)</rdf:Seq>\s*</crs:MaskGroupBasedCorrections>', blk, re.S).group(1)
    items = [it for it in top_level_items(inner) if 'crs:What="Correction"' in it]
    kept = []
    for it in items:
        whats = re.findall(r'crs:What="(Mask/[A-Za-z]+)"', it)
        if whats and all(w in ANALYTIC for w in whats) and any(w != 'Mask/Aggregate' for w in whats) and 'CorrectionActive="true"' in it:
            it = re.sub(r'crs:(Local[A-Za-z0-9]+)="[^"]*"', lambda a: f'crs:{a.group(1)}="0"', it)
            it = re.sub(r'crs:LocalExposure2012="0"', 'crs:LocalExposure2012="0.25"', it, count=1)
            it = re.sub(r'crs:CorrectionAmount="[^"]*"', 'crs:CorrectionAmount="1"', it)
            kept.append(it)
    if not kept:
        return None, 0
    return '<crs:MaskGroupBasedCorrections><rdf:Seq>' + ''.join(kept) + '</rdf:Seq></crs:MaskGroupBasedCorrections>', len(kept)


def with_children(xmp: bytes, children: str) -> bytes:
    t = xmp.decode('utf-8')
    t = re.sub(r'\s*<crs:MaskGroupBasedCorrections>.*?</crs:MaskGroupBasedCorrections>', '', t, flags=re.S)
    m = next(mm for mm in re.finditer(r'<rdf:Description\b[^>]*>', t, re.S) if 'crs:' in mm.group(0))
    tag = m.group(0)
    if tag.endswith('/>'):
        new = tag[:-2] + '>' + children + '</rdf:Description>'
    else:
        new = tag + children
    return (t[:m.start()] + new + t[m.end():]).encode('utf-8')


def cases(limit=22):
    out, seen = [], set()
    for rp in sorted((PILOT / 'data/records').glob('*.json')):
        f = case_files(rp.stem)
        A = top_level(f['after_xmp'])
        blk, n = marker_block(f['after_xmp'])
        if not n:
            continue
        up = int(float(A.get('PerspectiveUpright', 0) or 0))
        ang = float(A.get('CropAngle', 0) or 0) if A.get('HasCrop') == 'True' else 0.0
        has_paint = 'Mask/Paint' in blk
        kind = 'paint' if has_paint and up <= 1 else ('upright' if up == 1 else ('angle' if abs(ang) > 0.01 else 'axis'))
        if up > 1 or (kind, f['proxy_path']) in seen:
            continue
        if sum(c['kind'] == kind for c in out) >= (6 if kind != 'axis' else 3):
            continue
        seen.add((kind, f['proxy_path'])); out.append({'asset': rp.stem, 'kind': kind, 'angle': ang, 'corrections': n})
        if len(out) >= limit:
            break
    return out


def build():
    jobs = []
    for c in cases():
        f = case_files(c['asset']); prof = CameraProfile(read_dng_tags(f['proxy_path']))
        blk, _ = marker_block(f['after_xmp'])
        marked_after = with_children(f['after_xmp'], blk)
        tag = c['asset'][:8]
        def add(name, data, **kw):
            p = write_job(f'M_{tag}_{name}', data); jobs.append({'job': p.name, 'path': str(p), 'asset': c['asset'], 'kind': c['kind'], 'variant': name, **kw})
        add('raw_noop.dng', dng_packet(f['proxy'], f['before_xmp']))
        add('raw_marker.dng', dng_packet(f['proxy'], with_children(f['before_xmp'], blk)))
        add('jpg_noop.jpg', jpeg_packet(f['before_jpg'], minimal_packet({'WhiteBalance': 'As Shot'}))[0])
        add('jpg_unremapped.jpg', jpeg_packet(f['before_jpg'], with_children(minimal_packet({'WhiteBalance': 'As Shot'}), blk))[0])
        for sign in (3,):
            notes = []
            remapped = T.remap_masks(marked_after, top_level(marked_after) | {'tiff:Orientation': (re.search(rb'tiff:Orientation="(\d)"', marked_after) or [None, b'1'])[1].decode()}, notes, prof.size)
            rb = re.search(r'<crs:MaskGroupBasedCorrections>.*?</crs:MaskGroupBasedCorrections>', remapped.decode('utf-8'), re.S).group(0)
            add(f'jpg_rm{sign}.jpg', jpeg_packet(f['before_jpg'], with_children(minimal_packet({'WhiteBalance': 'As Shot'}), rb))[0], notes=notes)
    (SSD / 'jobs' / 'M_manifest.json').write_text(json.dumps({'jobs': jobs}, indent=1))
    print(len(jobs), 'jobs;', json.dumps({k: sum(1 for j in jobs if j['kind'] == k and j['variant'] == 'raw_noop.dng') for k in ('axis', 'angle', 'paint', 'upright')}))


if __name__ == '__main__':
    build()
