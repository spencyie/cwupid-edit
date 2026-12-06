"""Requests for the judge: a pair's own request as judge items, and request-side variants (DESIGN.md 4.2).

Standard library only (Python 3.9+). Builds on the labeling session's measured label ('lab-tmpl-v1',
vendor/measured_sheet.build_label_v1): the request text, its requirements and the wording facts behind them.
Every variant is worded by the same phrase code as the own request, so nothing in the wording marks a variant.

  request   {'kind', 'role', 'text', 'items': [item], 'clauses': [{'text', 'rids'}], 'meta'}
  item      see grade.py; plus 'sources' (the program controls behind it) and 'fact' (wording fact id)
"""
from __future__ import annotations

import copy
import hashlib

from .vendor import fact_sheet as fs
from .vendor import measured_sheet as ms
from . import grade as gr

NUMERIC_NAME = {label: (op, param) for op, param, label in fs.NUMERIC}
EXACT_WEIGHT = 2                 # PLACEHOLDER: an exact number weighs as a moderate requirement
ADDED_WEIGHT = 2                 # PLACEHOLDER: a clause added to a request counts as a main (critical) requirement
ADD_ATTRIBUTES = ('lightness', 'warmth', 'tint', 'chroma')
ADD_QUIET = 0.5                  # an added clause names an attribute whose net change is under half the visible bound
GRADED_ROLES = ('general', 'specific', 'selective', 'numeric')


def h(*parts):
    """Stable 64-bit hash for every seeded choice in this package."""
    text = '\x1f'.join(['cjudge-v0'] + [str(p) for p in parts])
    return int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'big')


def unit(*parts):
    return h(*parts) / float(1 << 64)


def ablation_controls(calls, kinds):
    """The program controls of attribute-less sources (a creative look, calibration, per-channel curves): a
    fact the measurement found through one of them is produced by these."""
    out = []
    for call in calls:
        params = call['params']
        target = params.get('target') if isinstance(params.get('target'), str) else None
        if call['op'] == 'look' and 'look' in kinds and not str(params.get('name', '')).upper().startswith('B&W'):
            out.append({'op': 'look', 'param': 'name', 'target': target})
        elif call['op'] == 'calibration' and 'calibration' in kinds:
            out += [{'op': 'calibration', 'param': p, 'target': target} for p, v in sorted(params.items()) if fs._is_number(v)]
        elif call['op'] == 'curves' and 'channel_curves' in kinds and isinstance(params.get('curves'), dict):
            out += [{'op': 'curves', 'param': p, 'target': target} for p in fs.CURVE_CHANNELS if p in params['curves']]
    return [{k: v for k, v in source.items() if v is not None} for source in out]


def context(label, calls=None):
    """What the phrase code needs to word a requirement list of this pair."""
    sheet = label['fact_sheet']
    facts = {}
    for f in sheet['facts']:
        if not f.get('wordable'):
            continue
        fact = ms._wording_fact(f)
        if not fact.get('sources') and f.get('supported_by') and calls is not None:
            fact['sources'] = ablation_controls(calls, f['supported_by'])
        facts[f['id']] = fact
    return {'pair_id': label['pair_id'], 'key': label['key'], 'seed': label['seed'], 'register': label['register'],
            'role': label['role'], 'regions': {r['name']: r for r in sheet['regions']}, 'facts': facts,
            'mono': bool(sheet.get('monochrome_confirmed'))}


def _item(requirement, fact):
    item = {'rid': requirement['rid'], 'fact': requirement['fact'], 'scope': requirement['scope'],
            'attribute': requirement['attribute'], 'direction': fact['direction'], 'mode': requirement['mode'],
            'tier': requirement['tier'] if requirement['mode'] == 'word' else None,
            'critical': bool(requirement['critical']), 'weight': requirement['weight'],
            'sources': [dict(s) for s in fact.get('sources', [])]}
    for name in ('colour', 'toward'):
        if name in fact:
            item[name] = fact[name]
    # The fact as the program has it (a reversed request keeps these): the program-side witness of grade.py.
    item['fact_direction'] = fact.get('origin_direction', fact['direction'])
    item['fact_colour'] = fact.get('origin_colour', fact.get('colour'))
    return item


def _exact_item(index, parameter, value):
    op, param = NUMERIC_NAME[parameter]
    attribute, zone = fs.SIMPLE[(op, param)]
    return {'rid': 'X%d' % (index + 1), 'fact': None, 'scope': fs._scope(None, zone=zone), 'attribute': attribute,
            'direction': 1 if value > 0 else -1, 'mode': 'exact', 'tier': None, 'critical': True,
            'weight': EXACT_WEIGHT, 'exact': {'op': op, 'param': param, 'value': float(value), 'name': parameter},
            'sources': [{'op': op, 'param': param, 'value': float(value)}]}


def _exact_text(item):
    spec = item['exact']
    return '%s %s' % (spec['name'], fs._number(spec['value'], spec['name'] == 'Exposure'))


def _numeric_text(ctx, exact_items, requirements, facts, silent, slot=''):
    """The numeric request's sentence, as build_label_v1 writes it."""
    seed, key = ctx['seed'], ctx['key']
    names = [(i['exact']['name'], i['exact']['value'], i['exact']['name'] == 'Exposure') for i in exact_items]
    text = fs._join(['%s %s' % (name, fs._number(value, exposure)) for name, value, exposure in names])
    if fs._unit(seed, key, 'numeric_form') < 0.5:
        text = 'Set ' + fs._join(['%s to %s' % (name, fs._number(value, exposure)) for name, value, exposure in names])
    groups = fs._group(requirements, facts)
    if groups:
        clauses = fs._clauses(groups, facts, ctx['regions'], 'photographer', seed, key, numeric=True)
        tail = fs._sentences(clauses)
        text += '. ' + fs._pick(fs.NUMERIC_BRIDGES, seed, key, 'bridge') + tail[0] + '.'
        text += ''.join(' ' + fs._capital(s) + '.' for s in tail[1:])
    elif silent:
        text += '.'
    else:
        text += fs._pick(fs.NUMERIC_CLOSERS, seed, key, 'closer') + '.'
    return text


def word(ctx, requirements, facts, *, role, exact_items=(), silent=False):
    """(text, clauses) for a requirement list. clauses: the judge's item list, [{'text', 'rids'}]."""
    seed, key, register = ctx['seed'], ctx['key'], ctx['register']
    groups = fs._group(requirements, facts) if requirements else []
    clauses = [{'text': _exact_text(i), 'rids': [i['rid']]} for i in exact_items]
    if groups:
        terse = fs._clauses(groups, facts, ctx['regions'], 'terse', seed, key, numeric=role == 'numeric')
        clauses += [{'text': t, 'rids': [r['rid'] for r in g]} for g, t in zip(groups, terse)]
    if role == 'numeric':
        return _numeric_text(ctx, list(exact_items), requirements, facts, silent), clauses
    closer = None
    if role == 'selective':
        closer = fs._pick(fs.SELECTIVE_CLOSERS['terse' if register == 'terse' else 'full'], seed, key, 'closer')
    body = fs._clauses(groups, facts, ctx['regions'], register, seed, key)
    return fs._compose(body, register, seed, key, closer), clauses


def own_request(label, calls=None):
    """The pair's own request as judge items. Roles 'open' and 'none' carry no item. calls: the pair's
    program (lets facts found through a look or calibration name their controls)."""
    ctx = context(label, calls)
    role = label['role']
    request = {'kind': 'own', 'role': role, 'text': label['text'], 'items': [], 'clauses': [], 'meta': {}}
    if role not in GRADED_ROLES:
        return request, ctx
    facts = ctx['facts']
    exact = [_exact_item(i, e['parameter'], e['value']) for i, e in enumerate(label.get('exact') or [])]
    requirements = label['requirements']
    items = exact + [_item(r, facts[r['fact']]) for r in requirements]
    silent = False
    if role == 'numeric':
        # build_label_v1's 'silent' flag is not stored on the label: recover it from the text it produced.
        for candidate in (False, True):
            if _numeric_text(ctx, exact, requirements, facts, candidate) == label['text']:
                silent = candidate
                break
    text, clauses = word(ctx, requirements, facts, role=role, exact_items=exact, silent=silent)
    request.update(items=items, clauses=clauses, meta={'silent': silent, 'reproduces_text': text == label['text']})
    ctx.update(requirements=requirements, exact=exact, silent=silent)
    return request, ctx


# ---------------------------------------------------------------------------------------- variants
def _amount_wordable(fact, register):
    phrase = fs._phrase_key(fact)
    direction = 1 if phrase in ('band_hue', 'tint_whole', 'tint_zone', 'tint_region', 'monochrome') else fact['direction']
    entry = fs.PHRASES.get((phrase, direction))
    if not entry:
        return False
    return all(any(any(s in v for s in fs.AMOUNT_SLOTS) for v in entry[style]) for style in ('terse', 'full'))


def reversed_fact(fact):
    """The same fact asked the other way, or None where no phrase says it (a conversion, a positive-only one)."""
    out = dict(fact)
    attribute = out['attribute']
    if attribute == 'monochrome':
        return None
    if attribute == 'tint_colour':
        if out.get('colour') not in gr.OPPOSITE_COLOUR:
            return None
        out['colour'] = gr.OPPOSITE_COLOUR[out['colour']]
    elif attribute == 'band_hue':
        out['direction'] = -out['direction']
        pair = fs.HUE_TOWARD.get(str(out['scope'].get('ref', '')).capitalize())
        if pair is None:
            return None
        out['toward'] = pair[0] if out['direction'] < 0 else pair[1]
    else:
        out['direction'] = -out['direction']
    return out if ms._phrase_exists(out, out['direction']) else None


def _reverse(ctx, rids):
    """(requirements, facts, exact items, reversed rids) with the named requirements asked the other way."""
    facts = dict(ctx['facts'])
    requirements, done = [], []
    for requirement in ctx['requirements']:
        requirement = dict(requirement)
        if requirement['rid'] in rids:
            original = facts[requirement['fact']]
            flipped = reversed_fact(original)
            if flipped is not None:
                flipped['id'] = requirement['fact'] + '~'
                flipped['origin_direction'] = original.get('origin_direction', original['direction'])
                flipped['origin_colour'] = original.get('origin_colour', original.get('colour'))
                facts[flipped['id']] = flipped
                requirement.update(fact=flipped['id'], direction=flipped['direction'])
                done.append(requirement['rid'])
        requirements.append(requirement)
    exact = []
    for item in ctx['exact']:
        item = copy.deepcopy(item)
        if item['rid'] in rids:
            item['exact']['value'] = -item['exact']['value']
            item['direction'] = -item['direction']
            item['sources'][0]['value'] = item['exact']['value']
            done.append(item['rid'])
        exact.append(item)
    return requirements, facts, exact, done


def _build(ctx, kind, requirements, facts, exact, meta):
    text, clauses = word(ctx, requirements, facts, role=ctx['role'], exact_items=exact, silent=ctx.get('silent', False))
    items = list(exact) + [_item(r, facts[r['fact']]) for r in requirements]
    return {'kind': kind, 'role': ctx['role'], 'text': text, 'items': items, 'clauses': clauses, 'meta': meta}


def single_group(ctx, clauses):
    """Index of the clause the 'single' candidate and the 'single_rev' request both reverse, or None."""
    reversible = []
    for index, clause in enumerate(clauses):
        _, _, _, done = _reverse(ctx, set(clause['rids']))
        if len(done) == len(clause['rids']):
            reversible.append(index)
    if not reversible:
        return None
    return reversible[h(ctx['pair_id'], 'single') % len(reversible)]


def variants(own, ctx, measurement=None, view=None, single=None):
    """Request-side variants of a graded own request: opposite, single_rev, partial_rev, partial_tier,
    partial_add. measurement (the human edit's net change) and view (grade.program_view of the human
    program) are needed only for partial_add, which names an attribute the edit left alone."""
    if own['role'] not in GRADED_ROLES or not own['items']:
        return []
    pair, out = ctx['pair_id'], []
    all_rids = [i['rid'] for i in own['items']]

    requirements, facts, exact, done = _reverse(ctx, set(all_rids))
    if done:
        kept = [r for r in requirements if r['rid'] in done]         # what cannot be reversed is left out
        kept_exact = [i for i in exact if i['rid'] in done]
        if kept or kept_exact:
            out.append(_build(ctx, 'opposite', kept, facts, kept_exact, {'reversed': done}))

    # single: the clause to reverse when the 'single' candidate was rendered for another version of the
    # request (build_examples with v2 amounts); otherwise the hashed choice the candidate plan also makes.
    index = single if single is not None else single_group(ctx, own['clauses'])
    if index is not None and len(own['clauses']) > 1:
        rids = set(own['clauses'][index]['rids'])
        requirements, facts, exact, done = _reverse(ctx, rids)
        out.append(_build(ctx, 'single_rev', requirements, facts, exact, {'reversed': done, 'clause': index}))

    if len(own['clauses']) > 2:                                      # a proper subset of two or more clauses
        order = sorted(range(len(own['clauses'])), key=lambda i: h(pair, 'partial_rev', i))
        count = 2 + h(pair, 'partial_rev', 'n') % (len(order) - 2)
        rids = {rid for i in order[:count] for rid in own['clauses'][i]['rids']}
        requirements, facts, exact, done = _reverse(ctx, rids)
        if done and len(done) < len(all_rids):
            out.append(_build(ctx, 'partial_rev', requirements, facts, exact, {'reversed': done}))

    tiered = [r for r in ctx['requirements'] if ctx['facts'][r['fact']].get('tier')
              and r['attribute'] != 'monochrome' and _amount_wordable(ctx['facts'][r['fact']], ctx['register'])]
    if tiered:
        target = tiered[h(pair, 'partial_tier') % len(tiered)]
        measured = ctx['facts'][target['fact']]['tier']
        other = {'slight': 'strong', 'strong': 'slight',
                 'moderate': ('slight', 'strong')[h(pair, 'partial_tier', 'side') % 2]}[measured]
        requirements = [dict(r, mode='word', tier=other) if r['rid'] == target['rid'] else dict(r)
                        for r in ctx['requirements']]
        out.append(_build(ctx, 'partial_tier', requirements, ctx['facts'], ctx['exact'],
                          {'rid': target['rid'], 'tier': other, 'measured_tier': measured}))

    if measurement is not None and own['role'] != 'numeric':
        stated = {(gr.scope_key(i['scope']), i['attribute']) for i in own['items']}
        quiet = []
        for attribute in ADD_ATTRIBUTES:
            if ((('whole', '', ''), attribute)) in stated:
                continue
            block = ms.measure_fact({'type': 'whole'}, attribute, measurement)
            probe = {'scope': {'type': 'whole'}, 'attribute': attribute, 'direction': 1}
            if block['measurable'] and abs(block['value']) < ADD_QUIET * ms.BOUNDS[block['kind']][0] \
                    and (view is None or 'absent' in (gr.witness(probe, view=view) or ())):
                quiet.append(attribute)
        if quiet and not ctx['mono']:
            attribute = quiet[h(pair, 'partial_add') % len(quiet)]
            direction = 1 if h(pair, 'partial_add', 'direction') % 2 else -1
            fact = {'id': 'A1', 'scope': {'type': 'whole'}, 'attribute': attribute, 'direction': direction,
                    'tier': None, 'weight': ADDED_WEIGHT, 'sources': []}
            if ms._phrase_exists(fact, direction):
                facts = dict(ctx['facts'], A1=fact)
                added = {'rid': 'RA', 'fact': 'A1', 'kind': 'effect', 'scope': fact['scope'], 'attribute': attribute,
                         'direction': direction, 'mode': 'direction', 'tier': None, 'critical': True,
                         'weight': ADDED_WEIGHT, 'basis': 'added', 'interval': None}
                position = h(pair, 'partial_add', 'position') % (len(ctx['requirements']) + 1)
                requirements = [dict(r) for r in ctx['requirements']]
                requirements.insert(position, added)
                out.append(_build(ctx, 'partial_add', requirements, facts, ctx['exact'],
                                  {'added': attribute, 'direction': direction}))
    return [v for v in out if v['text'] != own['text']]


def no_edit_request(pair_id, seed=0):
    return {'kind': 'no_edit', 'role': 'none', 'text': fs._pick(fs.NO_EDIT_BANK, seed, pair_id, 'cjudge_no_edit'),
            'items': [], 'clauses': [], 'meta': {}}


def borrowed(own, kind, donor_pair):
    """Another pair's own request, scored against this pair's edit (kinds 'sibling' and 'unrelated')."""
    return {'kind': kind, 'role': own['role'], 'text': own['text'], 'items': copy.deepcopy(own['items']),
            'clauses': copy.deepcopy(own['clauses']), 'meta': {'from': donor_pair}}


def has_region(request):
    return any(item['scope']['type'] == 'region' for item in request['items'])


def clause_outcomes(request, outcomes):
    """One outcome per clause of the judge's item list: the worst resolved member (reversed < absent < under,
    over < met), or 'unresolved' when no member resolved."""
    order = {'reversed': 0, 'absent': 1, 'under': 2, 'over': 2, 'met': 3}
    by_rid = {item['rid']: o['outcome'] for item, o in zip(request['items'], outcomes)}
    out = []
    for clause in request['clauses']:
        resolved = [by_rid[r] for r in clause['rids'] if by_rid.get(r) in order]
        out.append(min(resolved, key=order.get) if resolved else 'unresolved')
    return out
