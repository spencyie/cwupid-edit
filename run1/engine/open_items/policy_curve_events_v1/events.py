"""Adopted Round 13 §3 curve x-vector and nondecreasing integer y chain.

Source JSON integer-shaped floats must first use the existing reversible integer
bridge. No implicit conversion, sorting, clamping or spline repair is allowed.
Evaluated-spline safety remains a separate complete-program check.
"""
import copy
import torch
from action_units_v2 import digest
from policy_probability_v1 import Categorical

VERSION = 'curve-point-events/1'
# Round 13 §3: 256 x positions; 2–64 knots; integer y in 0…255.
POSITIONS = 256
MINIMUM = 2
MAXIMUM = 64


def _points(points):
    if (type(points) is not list or not MINIMUM <= len(points) <= MAXIMUM
            or any(type(p) is not list or len(p) != 2 or any(type(v) is not int or not 0 <= v < POSITIONS for v in p) for p in points)):
        raise ValueError('complete literal integer curve knots required; use reversible integer bridge for original float transport')
    if any(a[0] >= b[0] or a[1] > b[1] for a, b in zip(points, points[1:])):
        raise ValueError('curve x must strictly increase and y must not decrease; no sorting/repair')


def project_curve(points):
    _points(points); before = digest(points)
    selected = {x for x, _ in points}
    body = {'schema': VERSION, 'points_sha256': before,
        'x_knots': [x in selected for x in range(POSITIONS)], 'y_values': [y for _, y in points]}
    if digest(points) != before: raise RuntimeError('original curve changed')
    return {**body, 'projection_sha256': digest(body)}


def restore_curve(packet, *, points_sha256):
    if type(packet) is not dict or set(packet) != {'schema', 'points_sha256', 'x_knots', 'y_values', 'projection_sha256'}:
        raise ValueError('complete exact curve event packet required')
    body = {k: v for k, v in packet.items() if k != 'projection_sha256'}
    if packet['schema'] != VERSION or packet['points_sha256'] != points_sha256 or digest(body) != packet['projection_sha256']:
        raise ValueError('original curve/event identity differs')
    knots = packet['x_knots']; ys = packet['y_values']
    if (type(knots) is not list or len(knots) != POSITIONS or any(type(v) is not bool for v in knots)
            or not MINIMUM <= sum(knots) <= MAXIMUM or type(ys) is not list or len(ys) != sum(knots)):
        raise ValueError('complete boolean x vector and one exact y per actual knot required')
    points = [[x, y] for x, y in zip((x for x, chosen in enumerate(knots) if chosen), ys)]
    _points(points)
    if digest(points) != points_sha256 or digest(project_curve(points)) != digest(packet):
        raise ValueError('curve events do not restore the original knots')
    return copy.deepcopy(points)


def ordered_integer_category(logits, *, low, high, previous=None):
    """Full head parameters -> exact categorical over previous…high.

    This only selects/normalizes the declared locally legal support, as required
    by Round 13 §3. It never applies a network to the previous sampled value.
    A sole remaining value is a forced event and contributes no SFT/RL term.
    """
    if (type(low) is not int or type(high) is not int or not low <= high
            or previous is not None and (type(previous) is not int or not low <= previous <= high)
            or not isinstance(logits, torch.Tensor) or logits.ndim != 1 or len(logits) != high-low+1
            or not bool(torch.isfinite(logits).all())):
        raise ValueError('actual complete finite integer-domain head and literal previous observation required')
    lower = low if previous is None else previous
    return Categorical(tuple(range(lower, high+1)), logits[lower-low:])
