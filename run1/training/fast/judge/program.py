"""Small helpers for reading edit programs (lists of tool calls). Standard library only."""
from __future__ import annotations

import json

from .vendor import fact_sheet as fs


def canonical(calls):
    return json.dumps(calls, sort_keys=True, separators=(',', ':'))


def target_of(params):
    target = params.get('target')
    return target if isinstance(target, str) else None


def is_bool(value):
    return isinstance(value, bool) or (isinstance(value, str) and value.lower() in ('true', 'false'))


def truth(value):
    return value if isinstance(value, bool) else str(value).lower() == 'true'


def hits(calls, op, param, target):
    """[(call index, form)] of the calls that carry one control; form: curve, look, bool, number, other."""
    out = []
    for index, call in enumerate(calls):
        if call['op'] != op or target_of(call['params']) != target:
            continue
        curves = call['params'].get('curves')
        if op == 'curves' and isinstance(curves, dict) and param in curves:
            out.append((index, 'curve'))
        elif op == 'look' and param == 'name' and 'name' in call['params']:
            out.append((index, 'look'))
        elif param in call['params']:
            value = call['params'][param]
            out.append((index, 'bool' if is_bool(value) else 'number' if fs._is_number(value) else 'other'))
    return out


def control_factor(base, candidate, control):
    """How a candidate program holds one control relative to the program it was built from:
    1.0 unchanged, f scaled, negative reversed, 0.0 zeroed or removed, None when that cannot be said."""
    op, param, target = control
    hb, hc = hits(base, op, param, target), hits(candidate, op, param, target)
    if not hb:
        return None
    if not hc:
        return 0.0
    forms = {form for _, form in hb} | {form for _, form in hc}
    if len(forms) != 1:
        return None
    form = forms.pop()
    if form == 'number':
        vb = sum(float(base[i]['params'][param]) for i, _ in hb)
        vc = sum(float(candidate[i]['params'][param]) for i, _ in hc)
        return None if vb == 0 else vc / vb
    if form == 'bool':
        same = [truth(base[i]['params'][param]) for i, _ in hb] == [truth(candidate[i]['params'][param]) for i, _ in hc]
        return 1.0 if same else 0.0
    if form == 'look':
        ab, ac = base[hb[0][0]]['params'].get('amount', 1.0), candidate[hc[0][0]]['params'].get('amount', 1.0)
        if base[hb[0][0]]['params'].get('name') != candidate[hc[0][0]]['params'].get('name'):
            return None
        return float(ac) / float(ab) if fs._is_number(ab) and fs._is_number(ac) and ab else 1.0
    if form == 'curve':
        pb, pc = base[hb[0][0]]['params']['curves'][param], candidate[hc[0][0]]['params']['curves'][param]
        if len(hb) != 1 or len(hc) != 1 or [p[0] for p in pb] != [p[0] for p in pc]:
            return None
        ratios = [(yc - x) / float(yb - x) for (x, yb), (_, yc) in zip(pb, pc) if abs(yb - x) >= 4]
        if not ratios:
            return 1.0 if pb == pc else None
        if all(r == 0 for r in ratios):
            return 0.0
        if all(r > 0 for r in ratios) or all(r < 0 for r in ratios):
            return sorted(ratios)[len(ratios) // 2]          # rounding and clipping spread them; the sign is what counts
        return None
    return 1.0 if [base[i]['params'][param] for i, _ in hb] == [candidate[i]['params'][param] for i, _ in hc] else None
