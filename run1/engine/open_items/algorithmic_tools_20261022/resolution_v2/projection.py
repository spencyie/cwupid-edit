"""Bounded deterministic backprojection of a canonical edit onto source detail.

No fitted model or synthesized content. Corrections are low-resolution error
fields enlarged onto the original-detail carrier, with [0,1] clipping. Finite
iteration limits and protected pixels can leave unresolved canonical error.
"""
import cv2
import numpy as np

VERSION = 'bounded-canonical-backprojection/20261022-v2'
MAX_ITERATIONS = 16
TOLERANCE_RGB = 1e-5


def project(base, initial, canonical_before, canonical_edited, mask=None):
    canonical_shape = canonical_before.shape[:2]
    shape = base.shape[:2]
    reduce = lambda value: cv2.resize(value, (canonical_shape[1], canonical_shape[0]), interpolation=cv2.INTER_AREA)
    enlarge = lambda value: cv2.resize(value, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    weight = None if mask is None else np.asarray(mask, np.float32)
    target = canonical_edited
    if weight is not None:
        coverage = reduce(weight)
        target = canonical_before + coverage[..., None] * (canonical_edited - canonical_before)
    output = initial.copy()
    trace=[]
    for iteration in range(MAX_ITERATIONS + 1):
        error = target - reduce(output)
        maximum = float(np.abs(error).max())
        trace.append({'iteration': iteration, 'mean_error_codes': float(np.abs(error).mean() * 255), 'max_error_codes': maximum * 255})
        if maximum <= TOLERANCE_RGB or iteration == MAX_ITERATIONS:
            break
        correction = enlarge(error)
        if weight is not None:
            correction *= weight[..., None]
        output = np.clip(output + correction, 0, 1)
        if weight is not None:
            output = np.where((weight == 0)[..., None], base, output)
    receipt={'version':VERSION,'iteration_cap':MAX_ITERATIONS,'tolerance_rgb':TOLERANCE_RGB,
             'iterations':len(trace)-1,'converged':trace[-1]['max_error_codes'] <= TOLERANCE_RGB * 255,
             'trace':trace,'mask_constraint':'corrections restricted to target-grid mask; zero pixels exactly preserved; canonical target uses area mask coverage',
             'unresolved_mean_codes':trace[-1]['mean_error_codes'],'unresolved_max_codes':trace[-1]['max_error_codes']}
    return output.astype(np.float32),receipt
