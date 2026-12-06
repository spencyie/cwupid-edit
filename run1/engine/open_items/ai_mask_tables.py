"""Decode the AI-mask rasters Lightroom embeds in XMP as crs:Table_<MaskDigest>.

Encoding (observed): Adobe base-85 (alphabet below), 5 characters -> one little-endian uint32, characters
least-significant first. The decoded block is a 16-byte header followed by a little-endian TIFF holding
the mask raster. Mask/Image nodes reference their table by MaskDigest.
"""
import html, io, re, struct
import numpy as np
from PIL import Image

ALPHA = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#"
_IDX = {c: i for i, c in enumerate(ALPHA)}


def decode_table(s: str) -> bytes:
    s = html.unescape(s)
    out = bytearray()
    for i in range(0, len(s) - len(s) % 5, 5):
        v = 0
        for c in reversed(s[i:i + 5]):
            v = v * 85 + _IDX[c]
        out += struct.pack('<I', v & 0xffffffff)
    r = len(s) % 5
    if r:  # a final short group of r characters carries r-1 bytes
        v = 0
        for c in reversed(s[-r:]):
            v = v * 85 + _IDX[c]
        out += struct.pack('<I', v & 0xffffffff)[:r - 1]
    return bytes(out)


def tables(xmp: bytes) -> dict:
    t = xmp.decode('utf-8', 'replace')
    return {m.group(1): m.group(2) for m in re.finditer(r'crs:Table_([0-9A-F]{32})="([^"]*)"', t)}


def mask_raster(table_str: str):
    """8-bit mask tiles in a TIFF; returns the mosaic as uint8. Tiles are JPEG XL (52546) in most tables; some
    Lightroom versions write Deflate (8), which tifffile decodes itself (masked-renderer work, 21 Oct: 41 of the
    masked dev/test sets' AI tables)."""
    import tifffile, imagecodecs  # noqa: F401  (imagecodecs supplies the JPEG XL codec)
    raw = decode_table(table_str)
    k = raw.find(b'II*\x00')
    with tifffile.TiffFile(io.BytesIO(raw[k:])) as tf:
        page = tf.pages[0]
        w, h = page.imagewidth, page.imagelength
        tw, th = page.tilewidth or w, page.tilelength or h
        if int(page.compression) != 52546:
            out = np.ascontiguousarray(page.asarray(), np.uint8).reshape(h, w)
            return out, {'header': raw[:k].hex(), 'size': (w, h), 'tile': (tw, th), 'compression': int(page.compression)}
        out = np.zeros((h, w), np.uint8)
        fh = tf.filehandle
        for i, (off, n) in enumerate(zip(page.dataoffsets, page.databytecounts)):
            fh.seek(off)
            tile = np.asarray(imagecodecs.jpegxl_decode(fh.read(n))).reshape(-1)
            cols = -(-w // tw)
            y0, x0 = (i // cols) * th, (i % cols) * tw
            hh, ww = min(th, h - y0), min(tw, w - x0)
            tile = tile[:th * tw].reshape(th, tw) if tile.size >= th * tw else tile.reshape(hh, ww)
            out[y0:y0 + hh, x0:x0 + ww] = tile[:hh, :ww]
    return out, {'header': raw[:k].hex(), 'size': (w, h), 'tile': (tw, th), 'compression': 52546}


def mask_nodes(xmp: bytes):
    """Every Mask/Image node with its digest, subtype and placement. Attributes are read from the whole element tag,
    in any order (the earlier regex read only those after crs:What)."""
    t = xmp.decode('utf-8', 'replace')
    nodes = []
    for m in re.finditer(r'<[^<>]*crs:What="Mask/Image"[^<>]*>', t):
        g = dict(re.findall(r'crs:(\w+)="([^"]*)"', m.group(0)))
        nodes.append({k: g.get(k) for k in ('MaskName', 'MaskSubType', 'MaskDigest', 'FullMaskSize', 'Origin', 'MaskInverted', 'MaskValue', 'WholeImageArea')})
    return nodes


def frame_size(node):
    """(W, H) of the mask frame: FullMaskSize, or WholeImageArea (rationals top, left, bottom, right) when absent."""
    if node.get('FullMaskSize'):
        return tuple(int(v) for v in node['FullMaskSize'].split(','))
    q = [float(a) / float(b) for a, b in (r.split('/') for r in node['WholeImageArea'].split(','))]
    return round(q[3] - q[1]), round(q[2] - q[0])


def full_mask(xmp: bytes, digest: str, table_cache=None):
    """Paste a decoded table raster at its Origin (x,y) inside the mask frame (unrotated sensor frame)."""
    node = next(n for n in mask_nodes(xmp) if n['MaskDigest'] == digest)
    T = table_cache if table_cache is not None else tables(xmp)
    a, _ = mask_raster(T[digest])
    W, H = frame_size(node)
    ox, oy = (int(v) for v in (node.get('Origin') or '0,0').split(','))
    full = np.zeros((H, W), np.uint8)
    h, w = min(a.shape[0], H - oy), min(a.shape[1], W - ox)
    full[oy:oy + h, ox:ox + w] = a[:h, :w]
    return full
