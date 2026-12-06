"""Validate the spline the renderer actually evaluates, without repairing it."""
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from .policy import POLICY


class CurveRejected(ValueError):
    pass


@lru_cache(maxsize=512)
def _validate(points, kind, max_slope, tolerance, interpolators):
    values = np.asarray(points, np.float64)
    if (values.ndim != 2 or values.shape[1] != 2 or len(values) < 2
            or not np.isfinite(values).all() or values.min() < 0 or values.max() > 255):
        raise CurveRejected('curve guard: finite integer [0,255] knots required')
    if np.any(values != np.rint(values)):
        raise CurveRejected('curve guard: integer knots required; no implicit truncation')
    x, y = values.T
    if np.any(np.diff(x) <= 0): raise CurveRejected('curve guard: x must increase')
    if np.any(np.diff(y) < 0): raise CurveRejected('curve guard: tone reversals refused')
    if kind not in interpolators: raise CurveRejected('curve guard: unpinned interpolator')
    if len(x) == 2:
        slopes = np.diff(y)/np.diff(x); sampled = y
    else:
        spline = (PchipInterpolator(x, y) if kind == 'pchip' else
                  CubicSpline(x, y, bc_type='not-a-knot' if kind == 'clamped' else 'natural'))
        derivative = spline.derivative()
        roots = spline.derivative(2).roots(extrapolate=False)
        locations = np.r_[x, roots[(roots >= x[0]) & (roots <= x[-1])]]
        slopes = derivative(locations)
        extrema = derivative.roots(extrapolate=False)
        locations = np.r_[x, extrema[(extrema >= x[0]) & (extrema <= x[-1])]]
        sampled = spline(locations)
    if not np.isfinite(slopes).all() or np.min(slopes) < -tolerance:
        raise CurveRejected('curve guard: interpolated tone reversal refused')
    if np.max(slopes) > max_slope + tolerance:
        raise CurveRejected('curve guard: interpolated slope exceeds photographic bound')
    if np.min(sampled) < -tolerance or np.max(sampled) > 255+tolerance:
        raise CurveRejected('curve guard: interpolated clipping/overshoot refused')
    return {'min_slope': float(np.min(slopes)), 'max_slope': float(np.max(slopes))}


def validate_curves(calls, *, spline):
    result = []
    for call in calls:
        if call['op'] != 'curves': continue
        for channel, points in call['params'].get('curves', {}).items():
            if any(isinstance(v, bool) for point in points for v in point):
                raise CurveRejected('curve guard: boolean knot refused')
            result.append({'channel': channel, 'target': call['params'].get('target'),
                           **_validate(tuple(tuple(p) for p in points), spline,
                               POLICY['curve']['max_slope'], POLICY['curve']['tolerance'],
                               tuple(POLICY['curve']['interpolators']))})
    return result
