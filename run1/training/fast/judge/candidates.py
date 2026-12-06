"""Candidate edit programs for one pair (DESIGN.md 4.1). Standard library only.

Every candidate is a complete program for the pair's original photo. How a candidate was made is kept only as
a stratum name ('kind'); its label is always the measurement of its render (grade.py). ``check(calls)`` is the
engine's own validation (judge_e4.contrasts.check_program on the box); it raises on an invalid program, and an
edit that fails it is replaced by the next weaker edit or skipped.
"""
from __future__ import annotations

import copy
import json

from .vendor import fact_sheet as fs
from .label import h, unit
from .program import canonical, hits, is_bool, target_of, truth

WEAKEN = 0.3                      # DESIGN 4.1 (PLACEHOLDER)
OVERDO = (2.5, 1.75, 1.4)         # tried in order until the engine accepts the program
TIMID = (0.25, 0.5)
MIXED_SHARES = (('keep', 0.35), ('weaken', 0.15), ('drop', 0.15), ('overdo', 0.15), ('reverse', 0.20))
MAX_SIBLINGS = 3
N_TRANSPLANTS = 2
# One strong unrequested whole-image change for the 'extra' candidate: (attribute, op, param, value).
EXTRA = (('lightness', 'exposure', 'Exposure2012', 1.0), ('warmth', 'wb', 'IncrementalTemperature', 40.0),
         ('tint', 'wb', 'IncrementalTint', 40.0), ('chroma', 'vibsat', 'Saturation', 45.0))
# plan(extras='all'), for the enlarged P8 test only (orchestrator, 13 Nov; DESIGN_V3 section 9, amendment R2 note):
# every EXTRA change and contrast whose attribute the request does not state, both signs, at these shares of its
# value, ADDED to the person's own value where the edit already sets that slider (the default 'extra' only uses
# sliders the edit leaves alone, which leaves most pairs with one or none). PLACEHOLDER values: the second strength
# and the contrast step are there for more comparisons; the measurement decides which are graded below the edit.
EXTRA_STRENGTHS = (1.0, 0.6)
EXTRA_MORE = (('contrast', 'contrast', 'Contrast2012', 50.0),)


canonical, _target, _is_bool, _hits = canonical, target_of, is_bool, hits


def _blend(points, factor):
    """A tone curve moved toward (factor < 1), past (factor > 1) or across (factor < 0) the identity."""
    return [[x, int(min(255, max(0, round(x + factor * (y - x)))))] for x, y in points]


def _scaled(calls, hits, param, factor):
    out = copy.deepcopy(calls)
    for index, form in hits:
        params = out[index]['params']
        if form == 'curve':
            params['curves'][param] = _blend(params['curves'][param], factor)
        elif form == 'number':
            params[param] = float(params[param]) * factor
        elif form == 'look' and fs._is_number(params.get('amount')) and factor >= 0:
            params['amount'] = float(params['amount']) * factor
    return out


def _removed(calls, hits, param):
    """The control taken out; a call left with nothing but its target and shaping parameters is dropped."""
    out, touched, gone = copy.deepcopy(calls), set(), set()
    for index, form in hits:
        params = out[index]['params']
        if form == 'curve':
            del params['curves'][param]
            if not params['curves']:
                del params['curves']
        elif form == 'look':
            gone.add(index)
            continue
        else:
            del params[param]
            for tint in fs.TINTS:
                if tint[0] == out[index]['op'] and tint[2] == param:
                    params.pop(tint[1], None)
        touched.add(index)
    kept = []
    for index, call in enumerate(out):
        if index in gone:
            continue
        if index in touched and set(call['params']) <= {'target'} | fs.QUALIFIERS.get(call['op'], set()):
            continue
        kept.append(call)
    return kept


def _inverted(calls, hits, param):
    out = copy.deepcopy(calls)
    for index, _ in hits:
        value = out[index]['params'][param]
        out[index]['params'][param] = (not value) if isinstance(value, bool) else ('False' if truth(value) else 'True')
    return out


def options(calls, control, action):
    """Edits of one control (op, param, target), most faithful first: [(method, calls)]."""
    op, param, target = control
    hits = _hits(calls, op, param, target)
    if not hits:
        return []
    forms = {form for _, form in hits}
    if forms == {'bool'}:
        return [('inverted', _inverted(calls, hits, param))] if action in ('reverse', 'drop') else []
    if 'other' in forms:
        return [('removed', _removed(calls, hits, param))] if action in ('reverse', 'drop') else []
    if forms == {'look'}:
        if action in ('reverse', 'drop'):
            return [('removed', _removed(calls, hits, param))]
        return [('scaled %g' % WEAKEN, _scaled(calls, hits, param, WEAKEN))] if action == 'weaken' else []
    if action == 'reverse':
        return [('negated', _scaled(calls, hits, param, -1.0)), ('zeroed', _scaled(calls, hits, param, 0.0)),
                ('removed', _removed(calls, hits, param))]
    if action == 'drop':
        return [('zeroed', _scaled(calls, hits, param, 0.0)), ('removed', _removed(calls, hits, param))]
    if action == 'weaken':
        return [('scaled %g' % WEAKEN, _scaled(calls, hits, param, WEAKEN))]
    if action == 'overdo':
        return [('scaled %g' % f, _scaled(calls, hits, param, f)) for f in OVERDO]
    if isinstance(action, float):
        return [('scaled %g' % action, _scaled(calls, hits, param, action))]
    raise ValueError('unknown action %r' % (action,))


def apply(calls, controls, action, check):
    """Apply one action to every control in order. Returns (calls, [{op, param, target, method}]);
    method None = no valid edit, the control keeps its value."""
    current, log = copy.deepcopy(calls), []
    for control in controls:
        chosen = None
        for method, candidate in options(current, control, action):
            try:
                check(candidate)
            except Exception:                 # an invalid program is never rendered; try the next weaker edit
                continue
            current, chosen = candidate, method
            break
        log.append({'op': control[0], 'param': control[1], 'target': control[2], 'method': chosen})
    return current, log


def controls_of(items, rids=None):
    """Distinct program controls behind the given items, in order."""
    seen, out = set(), []
    for item in items:
        if rids is not None and item['rid'] not in rids:
            continue
        scope = item['scope']
        for source in item.get('sources', []):
            target = source.get('target')
            if target is None and scope['type'] == 'region':
                target = scope['ref']
            key = (source['op'], source.get('param'), target)
            if key[1] is not None and key not in seen:
                seen.add(key)
                out.append(key)
    return out


def all_controls(calls):
    """Every amount setting the program fact sheet recognises (for the 'timid' candidate)."""
    seen, out = set(), []
    for fact in fs.build_fact_sheet(list(calls))['facts']:
        scope = fact['scope']
        for source in fact['sources'] + fact.get('negligible_sources', []):
            target = source.get('target')
            if target is None and scope['type'] == 'region':
                target = scope['ref']
            key = (source['op'], source.get('param'), target)
            if key[1] is not None and key not in seen:
                seen.add(key)
                out.append(key)
    return out


def _draw(shares, u):
    running = 0.0
    for name, share in shares:
        running += share
        if u < running:
            return name
    return shares[-1][0]


def _changed(log):
    return any(entry['method'] for entry in log)


def plan(row, own, single_index, check, *, siblings=(), donors=(), extras='one'):
    """Candidates for one pair: [{'cid', 'kind', 'calls', 'meta'}], deduplicated by program.

    own: label.own_request(...)[0]. single_index: label.single_group(...) (the clause that the 'single'
    candidate and the 'single_rev' request both reverse). siblings / donors: manifest rows.
    extras: 'one' (one hashed unrequested change, as always) or 'all' (that one, then every free EXTRA change in
    both signs at each EXTRA_STRENGTHS share; kind 'extra', cid extra_<attribute>_<p|m><percent>).
    """
    pair = row['pair_id']
    human = row['original_program']['calls']
    out = [{'cid': 'human', 'kind': 'human', 'calls': copy.deepcopy(human), 'meta': {}},
           {'cid': 'source', 'kind': 'source', 'calls': [], 'meta': {}}]
    seen = {canonical(human): 'human', canonical([]): 'source'}

    def add(cid, kind, calls, meta):
        key = canonical(calls)
        if key in seen:
            return seen[key]
        seen[key] = cid
        out.append({'cid': cid, 'kind': kind, 'calls': calls, 'meta': meta})
        return cid

    aliases = {}
    items, clauses = own['items'], own['clauses']
    if items and clauses:
        calls, log = apply(human, controls_of(items), 'reverse', check)
        if _changed(log):
            aliases['flipped'] = add('flipped', 'flipped', calls, {'log': log})
        if single_index is not None:
            rids = set(clauses[single_index]['rids'])
            calls, log = apply(human, controls_of(items, rids), 'reverse', check)
            if _changed(log):
                aliases['single'] = add('single', 'single', calls, {'log': log, 'clause': single_index})
        for name in ('mixed_a', 'mixed_b'):
            if len(clauses) == 1:
                actions = ['weaken' if name == 'mixed_a' else 'overdo']
            else:
                actions = [_draw(MIXED_SHARES, unit(pair, name, i)) for i in range(len(clauses))]
                if all(a == 'keep' for a in actions):
                    actions[h(pair, name, 'force') % len(actions)] = ('reverse', 'drop')[h(pair, name, 'how') % 2]
            calls, logs = copy.deepcopy(human), []
            for clause, action in zip(clauses, actions):
                if action == 'keep':
                    continue
                calls, log = apply(calls, controls_of(items, set(clause['rids'])), action, check)
                logs += log
            if _changed(logs):
                add(name, 'mixed', calls, {'actions': actions, 'log': logs})
        if own['role'] == 'specific':
            stated = {item['attribute'] for item in items if item['scope']['type'] == 'whole'}
            free = [e for e in EXTRA if e[0] not in stated
                    and not any(c['op'] == e[1] and _target(c['params']) is None and e[2] in c['params'] for c in human)]
            variants = []
            if free:
                attribute, op, param, value = free[h(pair, 'extra') % len(free)]
                variants.append(('extra', attribute, op, param, value if h(pair, 'extra', 'sign') % 2 else -value))
            if extras == 'all':
                for attribute, op, param, value in EXTRA + EXTRA_MORE:
                    if attribute in stated:
                        continue
                    for sign in (1, -1):
                        for share in EXTRA_STRENGTHS:
                            cid = 'extra_%s_%s%d' % (attribute, 'p' if sign > 0 else 'm', round(100 * share))
                            variants.append((cid, attribute, op, param, sign * value * share))
            for cid, attribute, op, param, value in variants:
                calls = copy.deepcopy(human)
                host = next((c for c in calls if c['op'] == op and _target(c['params']) is None), None)
                meta = {'attribute': attribute, 'value': value}
                if host is not None:
                    if cid != 'extra' and isinstance(host['params'].get(param), (int, float)) and not isinstance(host['params'][param], bool):
                        meta['added_to'] = host['params'][param]          # the edit's own value: the change goes on top
                        value = host['params'][param] + value
                    host['params'][param] = value
                else:
                    calls.append({'op': op, 'params': {param: value}})
                try:
                    check(calls)
                    add(cid, 'extra', calls, meta)
                except Exception:
                    pass
        regions = sorted({item['scope']['ref'] for item in items if item['scope']['type'] == 'region'})
        if regions:
            calls = []
            for call in copy.deepcopy(human):
                if call['op'] == 'mask' and call['params'].get('name') in regions:
                    continue
                if _target(call['params']) in regions:
                    del call['params']['target']
                calls.append(call)
            try:
                check(calls)
                add('globalised', 'globalised', calls, {'regions': regions})
            except Exception:
                pass
    if human:
        factor = TIMID[h(pair, 'timid') % len(TIMID)]
        calls, log = apply(human, all_controls(human), factor, check)
        if _changed(log):
            add('timid', 'timid', calls, {'factor': factor})
    for index, other in enumerate(siblings[:MAX_SIBLINGS]):
        add('sibling_%d' % index, 'sibling', copy.deepcopy(other['original_program']['calls']),
            {'pair_id': other['pair_id']})
    for index, other in enumerate(donors[:N_TRANSPLANTS]):
        add('transplant_%d' % index, 'transplant', copy.deepcopy(other['original_program']['calls']),
            {'pair_id': other['pair_id']})
    return out, aliases


# ---------------------------------------------------------------------------------------- who is paired with whom
def components(rows):
    """{pair_id: component id}: pairs linked by family_id or before_sha256 (the split unit, DESIGN 5 L1)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in rows:
        a, b = find('f:' + row['family_id']), find('p:' + row['before_sha256'])
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {row['pair_id']: find('p:' + row['before_sha256']) for row in rows}


def is_global(calls):
    return bool(calls) and not any(c['op'] == 'mask' or _target(c['params']) is not None for c in calls)


def neighbours(rows):
    """For every pair of one split: its siblings (same original photo, another program) and its transplant
    donors (another component, a global program), both chosen by hash. {pair_id: {'siblings', 'donors'}}"""
    component = components(rows)
    by_photo = {}
    for row in rows:
        by_photo.setdefault(row['before_sha256'], []).append(row)
    pool = sorted((r for r in rows if is_global(r['original_program']['calls'])), key=lambda r: r['pair_id'])
    out = {}
    for row in rows:
        pair = row['pair_id']
        sha = row['original_program'].get('program_sha256') or canonical(row['original_program']['calls'])
        seen, siblings = {sha}, []
        for other in sorted(by_photo[row['before_sha256']], key=lambda r: h(pair, 'sibling', r['pair_id'])):
            other_sha = other['original_program'].get('program_sha256') or canonical(other['original_program']['calls'])
            if other['pair_id'] != pair and other_sha not in seen and other['original_program']['calls']:
                seen.add(other_sha)
                siblings.append(other)
        donors, attempt = [], 0
        while pool and len(donors) < N_TRANSPLANTS and attempt < 64:
            other = pool[h(pair, 'donor', attempt) % len(pool)]
            attempt += 1
            if component[other['pair_id']] != component[pair] and all(other['pair_id'] != d['pair_id'] for d in donors):
                donors.append(other)
        out[pair] = {'siblings': siblings[:MAX_SIBLINGS], 'donors': donors, 'all_siblings': len(siblings)}
    return out
