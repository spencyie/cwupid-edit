"""Fraction of the frame touched by spot heal/clone and generative remove, rasterized at 256 px.

Ellipse spots: centre X,Y and half-sizes SizeX,SizeY (taken relative to the long edge, an upper-bound
reading). Brush dabs: 'd x y' points with Radius (long-edge units). Patch-match/Firefly removes: their
pm_target pixel box over pm_whole_image (a bounding box, so an upper bound). Coordinates are in the
source frame; the fraction is used only as a gate.
"""
import re
import numpy as np

GRID = 256

def coverage(xmp: bytes, w=3, h=2):
    text = xmp.decode('utf-8', 'replace')
    blocks = [m.group(1) for m in re.finditer(r'<crs:(?:RetouchAreas|RemoveAreas)>(.*?)</crs:(?:RetouchAreas|RemoveAreas)>', text, re.S)]
    if not blocks:
        return 0.0, 0
    gw, gh = (GRID, int(GRID * h / w)) if w >= h else (int(GRID * w / h), GRID)
    yy, xx = np.mgrid[0:gh, 0:gw]
    u, v = (xx + .5) / gw, (yy + .5) / gh
    long_scale_x, long_scale_y = max(w, h) / w, max(w, h) / h
    m = np.zeros((gh, gw), bool); n = 0
    for b in blocks:
        for e in re.finditer(r'crs:What="Mask/Ellipse"([^>]*)', b):
            g = dict(re.findall(r'crs:(\w+)="([^"]*)"', e.group(1)))
            x, y, sx, sy = (float(g.get(k, 0)) for k in ('X', 'Y', 'SizeX', 'SizeY'))
            rx, ry = max(sx * long_scale_x, 1 / gw), max(sy * long_scale_y, 1 / gh)
            m |= ((u - x) / rx) ** 2 + ((v - y) / ry) ** 2 <= 1; n += 1
        paints = list(re.finditer(r'crs:What="Mask/Paint"([^>]*)', b))
        for k, d in enumerate(paints):
            g = dict(re.findall(r'crs:(\w+)="([^"]*)"', d.group(1)))
            r = float(g.get('Radius', 0.01))
            span = b[d.end(): paints[k + 1].start() if k + 1 < len(paints) else len(b)]
            nxt = span.find('crs:What=')
            span = span if nxt < 0 else span[:nxt]
            dabs = re.findall(r'd ([0-9.]+) ([0-9.]+)', g.get('Dabs', '') + span)
            rx, ry = max(r * long_scale_x, 1 / gw), max(r * long_scale_y, 1 / gh)
            for px, py in dabs:
                m |= ((u - float(px)) / rx) ** 2 + ((v - float(py)) / ry) ** 2 <= 1
            n += 1
        for p in re.finditer(r'crs:pm_whole_image_bottom="(\d+)"\s+crs:pm_whole_image_right="(\d+)"\s+crs:pm_target_top="(\d+)"\s+'
                             r'crs:pm_target_left="(\d+)"\s+crs:pm_target_bottom="(\d+)"\s+crs:pm_target_right="(\d+)"', b):
            H, W, t, l, bo, ri = (int(z) for z in p.groups())
            m |= (u >= l / W) & (u <= ri / W) & (v >= t / H) & (v <= bo / H); n += 1
    return float(m.mean()), n
