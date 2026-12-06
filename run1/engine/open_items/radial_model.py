"""Lightroom's radial-gradient geometry, measured on synthetic renders (radial_convention.py, 17 Oct 2026).

(Left, Top) and (Right, Bottom) are two opposite corners of the ellipse's bounding rectangle, in coordinates
normalised to the frame (they may lie outside [0, 1], and Left > Right is legal). The rectangle -- and the
ellipse inscribed in it -- is rotated by Angle degrees in *pixel* space (image y down, positive = clockwise
on screen). Semi-axes come from rotating the corner-to-corner pixel vector by -Angle.
Consequence for remapping into another frame: the corners are ordinary points and the angle is a direction,
so under any similarity (crop, straighten, orientation, resize) map both corners as points and add the
frame's rotation to Angle. Treating the values as an axis-aligned box breaks rotated radials.
Usage: `python radial_model.py` checks the model against the synthetic renders (radial_convention2.json).
"""
import json, math, sys
from pathlib import Path
import numpy as np


def ellipse_px(g, W, H):
    """Centre, semi-axes (along the rotated x, y) and angle in pixels for crs:Left/Top/Right/Bottom/Angle."""
    x1, y1, x2, y2 = g['Left'] * W, g['Top'] * H, g['Right'] * W, g['Bottom'] * H
    th = math.radians(g.get('Angle', 0.0)); c, s = math.cos(th), math.sin(th)
    dx, dy = x2 - x1, y2 - y1
    a, b = abs(dx * c + dy * s) / 2, abs(-dx * s + dy * c) / 2
    return ((x1 + x2) / 2, (y1 + y2) / 2), (a, b), th


def raster(g, W, H):
    (cx, cy), (a, b), th = ellipse_px(g, W, H)
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    u = (xs - cx) * math.cos(th) + (ys - cy) * math.sin(th); v = -(xs - cx) * math.sin(th) + (ys - cy) * math.cos(th)
    return (u / max(a, 1e-9)) ** 2 + (v / max(b, 1e-9)) ** 2 <= 1


def remap(g, fmap, rot_deg):
    """Move a radial into another frame: fmap maps normalised source points to normalised destination points;
    rot_deg is the rotation of the source pixel x-axis in destination pixels (y down), quarter turns included."""
    (l, t), (r, b) = fmap(g['Left'], g['Top']), fmap(g['Right'], g['Bottom'])
    a = (g.get('Angle', 0.0) + rot_deg + 180.0) % 360.0 - 180.0
    return {**g, 'Left': l, 'Top': t, 'Right': r, 'Bottom': b, 'Angle': a}


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from common import SSD
    SIZES = {'land': (1500, 1000), 'port': (1000, 1500), 'square': (1200, 1200)}
    rows = json.loads(Path(__file__).with_name('radial_convention2.json').read_text())
    masks = np.load(SSD / 'out' / 'RC2_masks.npz')
    ious = []
    for r in rows:
        W, H = SIZES[r['size']]; m = np.unpackbits(masks[r['job']])[:W * H].reshape(H, W).astype(bool)
        p = raster(r['params'], W, H); iou = (m & p).sum() / max((m | p).sum(), 1); ious.append(iou)
        if iou < 0.97: print('low', r['size'], r['params'], round(float(iou), 3))
    print(f'{len(ious)} synthetic radials: median IoU {np.median(ious):.4f}, min {min(ious):.4f}, >=0.97: {sum(i >= 0.97 for i in ious)}')
