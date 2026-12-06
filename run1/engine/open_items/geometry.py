"""Map points from a recipe's unrotated sensor frame into the before JPEG's normalized frame.

Same conventions as crop_check.apply_crop (validated on 27/29 non-Upright and 5/6 Auto-Upright crops):
forward Adobe Upright homography in per-axis normalized sensor coordinates, then straighten by the crop
angle about the frame centre (content rotated counter-clockwise by CropAngle degrees in image space),
then the opposite-corner crop box, then EXIF orientation.
"""
import math
import re
import numpy as np
from xmp_fields import top_level, num


def orient(o, a, b):
    return {1: (a, b), 3: (1 - a, 1 - b), 6: (1 - b, a), 8: (b, 1 - a)}[o]


class Frame:
    def __init__(self, xmp: bytes, src_w: float, src_h: float):
        """src_w/src_h: dimensions (or aspect) of the unrotated sensor frame."""
        A = top_level(xmp)
        self.o = int((re.search(rb'tiff:Orientation="(\d)"', xmp) or [None, b'1'])[1])
        self.W, self.H = float(src_w), float(src_h)
        mode = int(num(A.get('PerspectiveUpright'), 0) or 0)
        self.Hn = (np.array([float(v) for v in A[f'UprightTransform_{mode}'].split(',')]).reshape(3, 3)
                   if mode and A.get(f'UprightTransform_{mode}') else None)
        self.upright_mode = mode
        crop = A.get('HasCrop') == 'True'
        L, T, R, B = ((num(A.get(k), d) for k, d in (('CropLeft', 0), ('CropTop', 0), ('CropRight', 1), ('CropBottom', 1)))
                      if crop else (0, 0, 1, 1))
        self.th = math.radians(num(A.get('CropAngle'), 0) or 0) if crop else 0.0
        X, Y = (R - L) * self.W / 2, (B - T) * self.H / 2
        self.p = abs(X * math.cos(self.th) + Y * math.sin(self.th))
        self.q = abs(-X * math.sin(self.th) + Y * math.cos(self.th))
        cx, cy = (L + R) / 2 * self.W - self.W / 2, (T + B) / 2 * self.H - self.H / 2
        a = -self.th
        self.ccx = cx * math.cos(a) - cy * math.sin(a) + self.W / 2
        self.ccy = cx * math.sin(a) + cy * math.cos(a) + self.H / 2

    def map(self, u, v):
        if self.Hn is not None:
            w = self.Hn @ np.array([u, v, 1.0]); u, v = w[0] / w[2], w[1] / w[2]
        x, y = u * self.W, v * self.H
        if self.th:
            c, s, mx, my = math.cos(self.th), math.sin(self.th), self.W / 2, self.H / 2
            x, y = mx + (x - mx) * c + (y - my) * s, my - (x - mx) * s + (y - my) * c
        a = (x - (self.ccx - self.p)) / (2 * self.p)
        b = (y - (self.ccy - self.q)) / (2 * self.q)
        return orient(self.o, a, b)

    def scale(self):
        """Approximate isotropic scale of the long edge from source frame to JPEG frame."""
        return max(self.W, self.H) / max(2 * self.p, 2 * self.q)

    def jpeg_dims(self):
        """Before-JPEG frame size in sensor pixels (oriented), for pixel-space angles and lengths."""
        return (2 * self.q, 2 * self.p) if self.o in (6, 8) else (2 * self.p, 2 * self.q)

    def rot_deg(self):
        """In-plane content rotation applied to the frame, quarter turns excluded (straighten only)."""
        return -math.degrees(self.th)

    def src_dims(self):
        """Unrotated sensor-frame size in pixels (any common scale)."""
        return self.W, self.H


class HomographyFrame:
    """Same interface as Frame, for geometry with no usable Adobe matrix (manual perspective sliders,
    Guided Upright without UprightTransform): H maps the uncropped source render's pixels (EXIF-oriented)
    to the before view's pixels, estimated by feature matching (geometry_upright/estimate_homography.py)."""

    def __init__(self, xmp: bytes, H, src_size, dst_size):
        self.o = int((re.search(rb'tiff:Orientation="(\d)"', xmp) or [None, b'1'])[1])
        self.Hp = np.asarray(H, float); self.sw, self.sh = map(float, src_size); self.dw, self.dh = map(float, dst_size)

    def _px(self, u, v):
        a, b = orient(self.o, u, v)
        w = self.Hp @ np.array([a * self.sw, b * self.sh, 1.0]); return w[0] / w[2], w[1] / w[2]

    def map(self, u, v):
        x, y = self._px(u, v); return x / self.dw, y / self.dh

    def _jac(self, u=0.5, v=0.5, eps=1e-3):
        """Local pixel-to-pixel Jacobian at a sensor-normalized point, oriented-source pixels in."""
        a, b = orient(self.o, u, v); x0, y0 = a * self.sw, b * self.sh; d = eps * max(self.sw, self.sh)
        def f(x, y): w = self.Hp @ np.array([x, y, 1.0]); return np.array([w[0] / w[2], w[1] / w[2]])
        return np.stack([(f(x0 + d, y0) - f(x0 - d, y0)) / (2 * d), (f(x0, y0 + d) - f(x0, y0 - d)) / (2 * d)], 1)

    def scale(self):
        return math.sqrt(abs(np.linalg.det(self._jac()))) * max(self.sw, self.sh) / max(self.dw, self.dh)

    def jpeg_dims(self):
        return self.dw, self.dh

    def src_dims(self):
        return (self.sh, self.sw) if self.o in (6, 8) else (self.sw, self.sh)

    def rot_deg(self):
        J = self._jac(); phi = math.degrees(math.atan2(J[1, 0], J[0, 0]))     # where the source x-axis goes
        return phi - 90.0 * round(phi / 90.0)
