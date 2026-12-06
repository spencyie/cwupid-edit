"""White-balance coordinate math from the public DNG specification (v1.7, chapter 6).

Temperature/tint <-> xy uses Robertson isotemperature lines with the DNG SDK's tint
scale (-3000), as Camera Raw reports them. NeutralToXY iterates the matrix
interpolation the spec defines between the two calibration illuminants.
No Adobe code is used; only the published spec and Robertson's 1968 table.
"""
import math
import struct

import numpy as np

# Robertson (1968): reciprocal megakelvin, u, v, isotemperature slope.
_RUVT = [
    (0, .18006, .26352, -.24341), (10, .18066, .26589, -.25479), (20, .18133, .26846, -.26876),
    (30, .18208, .27119, -.28539), (40, .18293, .27407, -.30470), (50, .18388, .27709, -.32675),
    (60, .18494, .28021, -.35156), (70, .18611, .28342, -.37915), (80, .18740, .28668, -.40955),
    (90, .18880, .28997, -.44278), (100, .19032, .29326, -.47888), (125, .19462, .30141, -.58204),
    (150, .19962, .30921, -.70471), (175, .20525, .31647, -.84901), (200, .21142, .32312, -1.0182),
    (225, .21807, .32909, -1.2168), (250, .22511, .33439, -1.4512), (275, .23247, .33904, -1.7298),
    (300, .24010, .34308, -2.0637), (325, .24792, .34655, -2.4681), (350, .25591, .34951, -2.9641),
    (375, .26400, .35200, -3.5814), (400, .27218, .35407, -4.3633), (425, .28039, .35577, -5.3762),
    (450, .28863, .35714, -6.7262), (475, .29685, .35823, -8.5955), (500, .30505, .35907, -11.324),
    (525, .31320, .35968, -15.628), (550, .32129, .36011, -23.325), (575, .32931, .36038, -40.770),
    (600, .33724, .36051, -116.45)]
TINT_SCALE = -3000.0
D50 = (0.3457, 0.3585)
ILLUMINANT_K = {17: 2856.0, 18: 4874.0, 19: 6774.0, 20: 5503.0, 21: 6504.0, 22: 7504.0, 23: 5003.0,
                1: 5500.0, 2: 4200.0, 3: 2850.0, 4: 5500.0, 9: 5500.0, 10: 6500.0, 11: 7500.0,
                12: 6400.0, 13: 5000.0, 14: 4150.0, 15: 3450.0, 24: 3200.0}


def xy_to_temp_tint(x, y):
    u = 2 * x / (1.5 - x + 6 * y)
    v = 3 * y / (1.5 - x + 6 * y)
    last_dt = last_du = last_dv = 0.0
    for i in range(1, 31):
        du, dv = 1.0, _RUVT[i][3]
        n = math.hypot(du, dv); du /= n; dv /= n
        uu, vv = u - _RUVT[i][1], v - _RUVT[i][2]
        dt = -uu * dv + vv * du
        if dt <= 0 or i == 30:
            dt = -min(dt, 0.0)
            f = 0.0 if i == 1 else dt / (last_dt + dt)
            temp = 1e6 / (_RUVT[i - 1][0] * f + _RUVT[i][0] * (1 - f))
            uu = u - (_RUVT[i - 1][1] * f + _RUVT[i][1] * (1 - f))
            vv = v - (_RUVT[i - 1][2] * f + _RUVT[i][2] * (1 - f))
            du, dv = du * (1 - f) + last_du * f, dv * (1 - f) + last_dv * f
            n = math.hypot(du, dv); du /= n; dv /= n
            return temp, (uu * du + vv * dv) * TINT_SCALE
        last_dt, last_du, last_dv = dt, du, dv


def temp_tint_to_xy(temp, tint):
    r = 1e6 / temp
    offset = tint / TINT_SCALE
    for i in range(30):
        if r < _RUVT[i + 1][0] or i == 29:
            f = (_RUVT[i + 1][0] - r) / (_RUVT[i + 1][0] - _RUVT[i][0])
            u = _RUVT[i][1] * f + _RUVT[i + 1][1] * (1 - f)
            v = _RUVT[i][2] * f + _RUVT[i + 1][2] * (1 - f)
            a = np.array([1.0, _RUVT[i][3]]); a /= np.linalg.norm(a)
            b = np.array([1.0, _RUVT[i + 1][3]]); b /= np.linalg.norm(b)
            c = a * f + b * (1 - f); c /= np.linalg.norm(c)
            u += c[0] * offset; v += c[1] * offset
            return 1.5 * u / (u - 4 * v + 2), v / (u - 4 * v + 2)


def xy_to_XYZ(xy):
    x, y = xy
    return np.array([x / y, 1.0, (1 - x - y) / y])


def XYZ_to_xy(XYZ):
    s = XYZ.sum()
    return (XYZ[0] / s, XYZ[1] / s)


class CameraProfile:
    """Colour calibration of one DNG, enough to place its white points on the Kelvin scale."""

    def __init__(self, tags):
        m = lambda k: np.array(tags[k], float).reshape(3, 3) if k in tags else None
        self.cm1, self.cm2 = m('ColorMatrix1'), m('ColorMatrix2')
        self.cc1, self.cc2 = m('CameraCalibration1'), m('CameraCalibration2')
        self.fm1, self.fm2 = m('ForwardMatrix1'), m('ForwardMatrix2')
        self.ab = np.diag(tags.get('AnalogBalance', [1, 1, 1]))
        self.t1 = ILLUMINANT_K.get(tags.get('CalibrationIlluminant1', 0))
        self.t2 = ILLUMINANT_K.get(tags.get('CalibrationIlluminant2', 0))
        self.as_shot_neutral = tags.get('AsShotNeutral')
        self.as_shot_xy = tags.get('AsShotWhiteXY')
        self.model = tags.get('UniqueCameraModel')
        self.size = (tags.get('ImageWidth'), tags.get('ImageLength'))  # unrotated frame; IFD0 may be a same-aspect thumbnail

    def _weight(self, xy):
        if self.cm2 is None or not self.t1 or not self.t2:
            return 1.0
        t, _ = xy_to_temp_tint(*xy)
        lo, hi = sorted([(self.t1, 1.0), (self.t2, 0.0)])
        if t <= lo[0]:
            return lo[1]
        if t >= hi[0]:
            return hi[1]
        g = (1 / t - 1 / self.t2) / (1 / self.t1 - 1 / self.t2)
        return g

    def _mix(self, a, b, g):
        if a is None:
            return None
        return a if b is None else g * a + (1 - g) * b

    def xyz_to_camera(self, xy):
        g = self._weight(xy)
        cc = self._mix(self.cc1, self.cc2, g)
        cc = np.eye(3) if cc is None else cc
        return self.ab @ cc @ self._mix(self.cm1, self.cm2, g)

    def neutral_to_xy(self, neutral):
        neutral = np.asarray(neutral, float)
        last = np.array(D50)
        for i in range(30):
            nxt = np.array(XYZ_to_xy(np.linalg.solve(self.xyz_to_camera(last), neutral)))
            if np.abs(nxt - last).sum() < 1e-7:
                return tuple(nxt)
            if i == 29:
                return tuple((nxt + last) / 2)
            last = nxt

    def as_shot(self):
        xy = self.as_shot_xy if self.as_shot_xy else self.neutral_to_xy(self.as_shot_neutral)
        return tuple(xy), xy_to_temp_tint(*xy)

    def camera_to_xyz_d50(self, xy):
        """DNG-spec camera->XYZ(D50) for a scene white xy (white-balanced to D50)."""
        g = self._weight(xy)
        cc = self._mix(self.cc1, self.cc2, g)
        cc = np.eye(3) if cc is None else cc
        abcc = self.ab @ cc
        neutral = self.xyz_to_camera(xy) @ xy_to_XYZ(xy)
        neutral = neutral / neutral.max()
        fm = self._mix(self.fm1, self.fm2, g)
        if fm is not None:
            ref = np.linalg.solve(abcc, neutral)
            return fm @ np.diag(1 / ref) @ np.linalg.inv(abcc)
        # No forward matrix: invert the colour matrix and Bradford-adapt the white to D50.
        cam_to_xyz = np.linalg.inv(self.xyz_to_camera(xy))
        scale = 1 / (cam_to_xyz @ neutral)[1]
        return bradford(xy, D50) @ (cam_to_xyz * scale)


_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def bradford(src_xy, dst_xy):
    s = _BRADFORD @ xy_to_XYZ(src_xy)
    d = _BRADFORD @ xy_to_XYZ(dst_xy)
    return np.linalg.inv(_BRADFORD) @ np.diag(d / s) @ _BRADFORD


# --- minimal DNG tag reader (first IFD and SubIFDs; colour tags live in IFD0) ---
_TAGS = {50708: 'UniqueCameraModel', 50721: 'ColorMatrix1', 50722: 'ColorMatrix2',
         50723: 'CameraCalibration1', 50724: 'CameraCalibration2', 50727: 'AnalogBalance',
         50728: 'AsShotNeutral', 50729: 'AsShotWhiteXY', 50778: 'CalibrationIlluminant1',
         50779: 'CalibrationIlluminant2', 50964: 'ForwardMatrix1', 50965: 'ForwardMatrix2',
         50936: 'ProfileName', 274: 'Orientation', 256: 'ImageWidth', 257: 'ImageLength'}
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}


def read_dng_tags(path):
    with open(path, 'rb') as f:
        head = f.read(8)
        bo = '<' if head[:2] == b'II' else '>'
        f.seek(struct.unpack(bo + 'I', head[4:8])[0])
        n = struct.unpack(bo + 'H', f.read(2))[0]
        entries = [struct.unpack(bo + 'HHI4s', f.read(12)) for _ in range(n)]
        out = {}
        for tag, typ, cnt, val in entries:
            if tag not in _TAGS:
                continue
            size = _SIZE.get(typ, 1) * cnt
            if size <= 4:
                raw = val[:size]
            else:
                f.seek(struct.unpack(bo + 'I', val)[0]); raw = f.read(size)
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
            out[_TAGS[tag]] = v[0] if isinstance(v, list) and len(v) == 1 and tag in (274, 50778, 50779, 256, 257) else v
        return out
