"""Request ladders -> graded examples for the judge (DESIGN_V3 sections 2.3, 4.1, 4.3, 4.4 and 5.2).

A ladder arrives from the labeling session as one object per line (request_ladder.py, `ladder-v1`): a base request
for one (original, edit) and rungs that change it by one named step each. This file grades every rung by
measurement on the image the judge will be shown, applies the keep rule, and writes examples in the format of
build_examples.py, so the trainer and the metrics read them unchanged.

Two sources of edits:
  renders   generate.py's record of a pair: the person's settings rendered by our renderer, plus the constructed
            candidates. A rung is graded with both witnesses (grade.py, DESIGN.md amendment A1).
  finals    stage_finals.py's record of an RL-pool pair: the person's final JPEG, other people's finals of the
            same photo, and opacity candidates. There are no settings, so a rung is graded on the measurement
            alone, and only on the attributes the final sheet reads (FINAL_ATTRIBUTES).

Groups an example can belong to (the ranking loss and the tests pair members of one group):
  L2|<ladder>|<cid>            one edit, the rungs of one ladder          (same edit, varied request)
  L1|<ladder>                  the base rung, every edit of the photo     (same request, varied edit; finals only)
  L4|<ladder>|<rung>           a look or open rung (its list hidden), the ladder's edit and a few other edits of the
                               photo (STYLE_EDITS): the look and open tests W2 and W3 of DESIGN_V3 section 8.3
  L3|<ladder>|<cid>|<rung>     the ladder's edit and a second edit x the base rung and one other rung, kept when
                               the four measured grades cross by INTERACTION_MIN or more. In such a group every
                               image and every request is once the better and once the worse one, so a model that
                               reads only the text, or only the images, scores 50% (DESIGN_V3 4.1).

    python3 -m training.fast.judge.ladder_examples --mode finals --split rl_train --manifest rl_train.jsonl.gz \
        --staged STAGED.jsonl --ladders LADDERS.jsonl.gz --out DIR
Renders: build_examples.py --ladders LADDERS.jsonl.gz (the hook at the end of this file).

Standard library only (Python 3.9+). Numbers and text only.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import build_examples as be
from . import candidates as cand
from . import grade as gr
from . import label as lab
from . import ladder as ld
from .vendor import measured_sheet as ms

LADDER_EXAMPLES_VERSION = 'lex-v2'    # v2 (13 Nov): open-rung examples carry `order_only` (DESIGN_V3 5.2)
REQ_PREFIX = 'L:'                # req_kind of a rung is 'L:' + its step
INTERACTION_MIN = be.INTERACTION_MIN
MAX_SQUARES = 4                  # PLACEHOLDER: counterbalanced groups kept per ladder; amount steps first
AMOUNT_STEPS = ('amount_one_tier', 'amount_two_tiers')
# Second edits tried for a counterbalanced group, by source.
SQUARE_KINDS = {'renders': ('timid', 'mixed', 'single', 'flipped', 'extra'), 'finals': ('opacity', 'sibling')}
# Edits the base rung is shown with (same request, varied edit). Renders already have G1 for the own request.
SAME_REQUEST_KINDS = {'renders': (), 'finals': ('human', 'source', 'sibling', 'opacity')}
# Other edits a look or open rung is shown with (first of each kind, by candidate id). An open rung is shown only
# with the edits that have bounds under it (OPEN_BOUNDS).
STYLE_EDITS = {'renders': ('source', 'flipped', 'timid', 'transplant'), 'finals': ('source', 'opacity', 'sibling')}
# What a net measurement of a final JPEG can be trusted for (labeling session, FINAL_SHEETS_RL_20261112.md
# section 1): not sharpening, noise, grain, texture, clarity, haze, vignette, and not a tone zone's colour cast.
FINAL_ATTRIBUTES = ('lightness', 'contrast', 'warmth', 'tint', 'chroma', 'black_point', 'white_point', 'monochrome',
                    'band_saturation', 'band_luminance', 'band_hue')
# DESIGN_V3 5.2 (PLACEHOLDER values): an open request has no list, so only these edits are shown under it. Their
# bounds order them (the person's edit above the unedited photo and above the wrecked one; nothing between the
# other two). Only the unedited photo's bound is certain (grade 1), so it is the only one taught as a grade; the
# others are `order_only`: ranking pairs, no ordinal target (data.ordinal_bounds).
OPEN_BOUNDS = {'human': (4, 5), 'source': (1, 1), 'flipped': (1, 2)}
OPEN_CERTAIN = ('source',)


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def read_ladders(paths):
    """{pair_id: [ladder objects]} in file order, from one file or several (a pair may have a code ladder and a
    checked Luna ladder, and ladders on more than one base request). The labeling session writes the same ladder
    into more than one file (its `drawn` file repeats ladders of its `specific` and `general` files), so a ladder
    with an id and wording source already read is skipped."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out, seen = defaultdict(list), set()
    for path in paths:
        with _open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                ladder = json.loads(line)
                key = (ladder['ladder_id'], tuple(sorted({r.get('text_source', 'template') for r in ladder.get('rungs') or []})))
                if ladder.get('rungs') and key not in seen:
                    seen.add(key)
                    out[ladder['pair_id']].append(ladder)
    return out


def item_of(requirement, edit_facts, ctx_facts=None):
    """A requirement in the label schema as a grade.py item. edit_facts: the sheet's own facts by place and
    attribute (what the edit did there); ctx_facts: label.context()['facts'], which names the settings behind a
    fact, so the settings-side witness can see what a constructed candidate did to them."""
    item = {'rid': requirement['rid'], 'fact': requirement.get('fact'), 'scope': requirement['scope'],
            'attribute': requirement['attribute'], 'direction': requirement['direction'], 'mode': requirement['mode'],
            'tier': requirement.get('tier') if requirement['mode'] == 'word' else None,
            'critical': bool(requirement['critical']), 'weight': requirement['weight'], 'sources': []}
    for name in ('colour', 'toward'):
        if requirement.get(name):
            item[name] = requirement[name]
    fact = edit_facts.get((gr.scope_key(requirement['scope']), requirement['attribute']))
    if fact is not None:
        item['fact_direction'] = fact['direction']
        item['fact_colour'] = fact.get('colour')
        known = (ctx_facts or {}).get(fact.get('id')) or {}
        item['sources'] = [dict(s) for s in known.get('sources', [])]
    return item


def rung_request(ladder, row, ctx_facts=None):
    """One rung as a request of build_examples.py. A base request is graded as 'specific' (an unrequested strong
    change lowers the grade) only when the ladder says its base states every change the sheet words."""
    edit_facts = {(gr.scope_key(f['scope']), f['attribute']): f for f in ladder.get('edit_facts') or []}
    role = 'specific' if row['role'] == 'specific' and not row['incomplete'] else 'general'
    tag = ladder['ladder_id'][len(str(ladder['pair_id'])) + 1:] if ladder['ladder_id'].startswith(str(ladder['pair_id']) + '|') \
        else ladder['ladder_id']
    return {'kind': REQ_PREFIX + row['step'], 'role': role, 'text': row['text'],
            'items': [item_of(r, edit_facts, ctx_facts) for r in row['requirements']], 'clauses': [],
            'meta': {'n': '|%s|%s%d' % (tag, 'l' if row['text_source'] == 'luna' else 'c', row['rung'])}}


def evaluate_final(items, measurement, role, mono=False):
    """Grade against a final JPEG: no settings exist, so the measurement is the only witness, and a requirement
    on an attribute the final sheet does not read is left unresolved."""
    result = gr.evaluate(items, measurement, role=role, calls=None, mono=mono, guard=False)
    changed = False
    for item, outcome in zip(items, result['outcomes']):
        if item['attribute'] not in FINAL_ATTRIBUTES:
            outcome.update(outcome='unresolved', reason='not_read_from_a_final')
            changed = True
    if changed:
        outcomes = result['outcomes']
        result = gr.grade(items, outcomes, role=role, measurement=measurement)
        result['outcomes'] = outcomes
    return result


class LadderBuilder:
    """mode 'renders': rows are SFT manifest rows (with the person's settings) and ctx is build_examples.Builder.ctx.
    mode 'finals': rows are RL manifest rows; no settings."""

    def __init__(self, split, rows, mode, ctx=None, component=None, for_test=False, squares=True, programs=None):
        if mode not in SQUARE_KINDS:
            raise ValueError('mode must be renders or finals')
        self.split, self.mode, self.for_test, self.squares = split, mode, for_test, squares
        self.programs = programs or {}                  # pair id -> settings, for other pairs' edits (transplant, sibling)
        self.rows = rows if isinstance(rows, dict) else {r['pair_id']: r for r in rows}
        self.ctx = ctx or {}
        self.component = component if component is not None else cand.components(list(self.rows.values()))
        self.attributes = set(ms.MEASURE)
        self.stats = {'ladders': 0, 'pairs_with_a_ladder': 0, 'pairs_without_the_edit': 0, 'pairs_outside_this_split': 0, 'rungs': defaultdict(lambda: defaultdict(int)),
                      'grade_by_step': defaultdict(Counter), 'intended_minus_computed': defaultdict(Counter),
                      'squares': Counter(), 'examples': Counter(), 'outcome_unresolved': Counter()}

    # ---- grading one rung on one edit
    def _calls(self, pair, entry):
        if self.mode == 'finals':
            return None
        if 'calls' in entry:
            return entry['calls']
        if entry['kind'] == 'source':
            return []
        if entry['kind'] == 'human':
            return self.rows[pair]['original_program']['calls']
        donor = entry['meta']['pair_id']
        if donor in self.programs:
            return self.programs[donor]
        return self.rows[donor]['original_program']['calls']

    def grade(self, pair, entry, request, row):
        if row['step'] == 'style_open':
            lo, hi = OPEN_BOUNDS.get(entry['kind'], (None, None))
            return {'grade': None, 'lo': lo, 'hi': hi, 'S': None, 'caps': [], 'reason': 'open_request_bounds_only', 'outcomes': []}
        mono = be.candidate_is_mono(entry['main'])
        if self.mode == 'finals':
            return evaluate_final(request['items'], entry['main'], request['role'], mono)
        base = self.rows[pair]['original_program']['calls'] if entry['kind'] in be.DERIVED else None
        return gr.evaluate(request['items'], entry['main'], role=request['role'], calls=self._calls(pair, entry),
                           base_calls=base, mono=mono)

    def example(self, pair, ladder, row, entry, request, result, groups, original):
        manifest = self.rows[pair]
        return {'id': '%s|%s|%s%s' % (pair, entry['cid'], request['kind'], request['meta']['n']),
                'split': self.split, 'component': self.component[pair], 'pair_id': pair,
                'photo': manifest['before_sha256'], 'cid': entry['cid'], 'cand_kind': entry['kind'],
                'req_kind': request['kind'], 'role': request['role'], 'request': request['text'], 'request_of': None,
                'clauses': [], 'clause_outcomes': [], 'clause_attrs': [],
                'grade': result['grade'], 'lo': result['lo'], 'hi': result['hi'], 'S': result['S'],
                'caps': result['caps'], 'reason': result['reason'], 'groups': sorted(groups),
                'change': gr.change_vector(entry['main']), 'sim': entry.get('sim'),
                'delta_e': (entry['main'].get('whole') or {}).get('delta_e'),
                'image': entry['image'], 'original': original, 'version': LADDER_EXAMPLES_VERSION,
                # A rung has no clause list to show; a Luna or look wording must never be shown one.
                'no_items': True, 'ladder_id': ladder['ladder_id'], 'rung': row['rung'], 'step': row['step'],
                'intended': row['intended'], 'generator': row['generator'], 'text_source': row['text_source'],
                'wording_check': ld.wording_check(row), 'hidden': row['hidden'], 'style': row['style'],
                'measured_against': 'final' if self.mode == 'finals' else 'render',
                'order_only': row['step'] == 'style_open' and entry['kind'] not in OPEN_CERTAIN,
                'outcomes': [o['outcome'] for o in result['outcomes']]}

    # ---- one pair
    def build(self, record, ladders):
        """record: generate.py's or stage_finals.py's record of one pair. -> examples, contiguous by ladder."""
        pair = record['pair_id']
        entries = {e['cid']: e for e in record.get('candidates') or [] if e.get('status') == 'rendered'}
        if not ladders:
            return []
        if pair not in self.rows:                                # a ladder of a pair outside this split is never used
            self.stats['pairs_outside_this_split'] += 1
            return []
        self.stats['pairs_with_a_ladder'] += 1
        if not record.get('ok') or 'human' not in entries or 'source' not in entries:
            self.stats['pairs_without_the_edit'] += 1
            return []
        original, human = entries['source']['image'], entries['human']
        ctx_facts = (self.ctx.get(pair) or {}).get('facts')
        base_grade, out = {}, []
        for ladder in ladders:                                   # the code ladder's base rung is every rung's parent
            for row in ld.rows_of(ladder):
                if row['step'] == 'exact' and row['text_source'] == 'template' and not ld.validate(row, self.attributes):
                    request = rung_request(ladder, row, ctx_facts)
                    base_grade[ladder['ladder_id']] = (self.grade(pair, human, request, row), request, row)
        for ladder in ladders:
            self.stats['ladders'] += 1
            out += self._ladder(pair, ladder, entries, human, original, ctx_facts, base_grade.get(ladder['ladder_id']))
        self.stats['examples']['all'] += len(out)
        return out

    def _ladder(self, pair, ladder, entries, human, original, ctx_facts, base):
        examples, kept = {}, []
        lid = ladder['ladder_id']
        parent = base[0]['grade'] if base else None

        def put(row, entry, request, result, groups):
            key = (entry['cid'], request['kind'], request['meta']['n'])
            if key in examples:
                examples[key]['groups'] = sorted(set(examples[key]['groups']) | set(groups))
            else:
                examples[key] = self.example(pair, ladder, row, entry, request, result, groups, original)
                self.stats['examples'][entry['kind']] += 1
            return examples[key]

        for row in ld.rows_of(ladder):
            tally = self.stats['rungs']['%s|%s' % (row['generator'], row['step'])]
            tally['rows'] += 1
            problems = ld.validate(row, self.attributes)
            if problems:
                tally['invalid'] += 1
                tally['invalid: ' + problems[0]] += 1
                continue
            request = rung_request(ladder, row, ctx_facts)
            result = self.grade(pair, human, request, row)
            for outcome in result['outcomes']:                 # requirements the measurement could not settle, on the ladder's own edit
                if outcome['outcome'] == 'unresolved':
                    self.stats['outcome_unresolved'][outcome.get('reason')] += 1
            ok, reason = ld.keep(row, result['grade'], parent, result['lo'], result['hi'], self.for_test)
            if result['grade'] is not None:
                self.stats['grade_by_step'][row['step']][result['grade']] += 1
                if row['intended'] is not None:
                    self.stats['intended_minus_computed'][row['step']][row['intended'] - result['grade']] += 1
            if not ok:
                tally['dropped'] += 1
                tally['dropped: ' + reason] += 1
                continue
            tally['kept'] += 1
            kept.append((row, request, result))
            put(row, human, request, result, ['L2|%s|%s' % (lid, human['cid'])])
            if row['hidden']:
                group, used = 'L4|%s|%d%s' % (lid, row['rung'], 'l' if row['text_source'] == 'luna' else 'c'), set()
                put(row, human, request, result, [group])
                for entry in sorted(entries.values(), key=lambda e: e['cid']):
                    if entry['kind'] not in STYLE_EDITS[self.mode] or entry['kind'] in used:
                        continue
                    if row['step'] == 'style_open' and entry['kind'] not in OPEN_BOUNDS:
                        continue
                    used.add(entry['kind'])
                    put(row, entry, request, self.grade(pair, entry, request, row), [group])

        if base is None:
            return list(examples.values())
        base_result, base_request, base_row = base
        # Same request, varied edit: the base rung with the other edits of this photo.
        for entry in entries.values():
            if entry['kind'] in SAME_REQUEST_KINDS[self.mode]:
                put(base_row, entry, base_request, self.grade(pair, entry, base_request, base_row), ['L1|' + lid])
        # Counterbalanced groups: a second edit for which the changed rung is the better request.
        if base_result['grade'] is None or not self.squares:
            return list(examples.values())
        seconds = sorted((e for e in entries.values() if e['kind'] in SQUARE_KINDS[self.mode]), key=lambda e: e['cid'])
        found = []
        for row, request, result in kept:
            if row['step'] == 'exact' or row['hidden'] or result['grade'] is None:
                continue
            for entry in seconds:
                b_base, b_rung = self.grade(pair, entry, base_request, base_row), self.grade(pair, entry, request, row)
                name = '%s|%s' % (entry['kind'], row['step'])
                self.stats['squares'][name + '|tried'] += 1
                if b_base['grade'] is None or b_rung['grade'] is None:
                    continue
                interaction = base_result['grade'] + b_rung['grade'] - b_base['grade'] - result['grade']
                self.stats['squares'][name + '|graded'] += 1
                if interaction >= INTERACTION_MIN:
                    self.stats['squares'][name + '|valid'] += 1
                    order = (row['step'] not in AMOUNT_STEPS, lab.h(lid, 'square', entry['cid'], row['rung']))
                    found.append((order, row, request, result, entry, b_base, b_rung, interaction))
        for _, row, request, result, entry, b_base, b_rung, interaction in sorted(found, key=lambda f: f[0])[:MAX_SQUARES]:
            group = 'L3|%s|%s|%d%s' % (lid, entry['cid'], row['rung'], 'l' if row['text_source'] == 'luna' else 'c')
            second = 'L2|%s|%s' % (lid, entry['cid'])
            cells = [put(base_row, human, base_request, base_result, [group]), put(base_row, entry, base_request, b_base, [group, second]),
                     put(row, human, request, result, [group]), put(row, entry, request, b_rung, [group, second])]
            for cell in cells:
                cell.setdefault('interaction', {})[group] = interaction
            self.stats['squares']['kept'] += 1
        return list(examples.values())

    def summary(self):
        s = self.stats
        return {'version': LADDER_EXAMPLES_VERSION, 'mode': self.mode, 'for_test': self.for_test,
                'ladders': s['ladders'], 'pairs_with_a_ladder': s['pairs_with_a_ladder'],
                'pairs_without_the_edit': s['pairs_without_the_edit'], 'pairs_outside_this_split': s['pairs_outside_this_split'],
                'rungs': ld.summary(s['rungs']),
                'grade_by_step': be.plain(s['grade_by_step']), 'intended_minus_computed': be.plain(s['intended_minus_computed']),
                'squares': be.plain(s['squares']), 'examples': be.plain(s['examples']),
                'outcome_unresolved': be.plain(s['outcome_unresolved']),
                'rule': {'tolerance': ld.TOLERANCE, 'min_kept_share': ld.MIN_KEPT_SHARE, 'interaction_min': INTERACTION_MIN,
                         'max_squares': MAX_SQUARES, 'open_bounds': {k: list(v) for k, v in OPEN_BOUNDS.items()}}}


def contexts_from_sheets(path, rows):
    """{pair_id: label.context(...)} from the labeling session's sheet file ({pair_id, sheet, label} per line), for
    the pairs in rows. This is what names the settings behind each fact; it needs no measurement record. A pair
    whose sheet was made from other settings than the manifest row holds is left out and counted."""
    ctx, mismatched = {}, 0
    with _open(path) as handle:
        for line in handle:
            entry = json.loads(line)
            row = rows.get(entry['pair_id'])
            if row is None:
                continue
            program = row['original_program']
            if entry['sheet'].get('program_sha256') != program.get('program_sha256'):
                mismatched += 1
                continue
            ctx[entry['pair_id']] = lab.context(dict(entry['label'], fact_sheet=entry['sheet']), program['calls'])
    return ctx, mismatched


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=sorted(SQUARE_KINDS), default='finals')
    ap.add_argument('--split', required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--staged', type=Path, required=True, help="stage_finals.py's records (finals) or generate.py's (renders)")
    ap.add_argument('--ladders', type=Path, nargs='+', required=True)
    ap.add_argument('--sheets', type=Path, nargs='+', default=None, help='renders: the measured sheets the ladders were built from')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--for-test', action='store_true', help='keep only rungs with an exact grade (DESIGN_V3 4.4)')
    ap.add_argument('--shard', default=None, help='i/n: only the pairs whose hash falls in part i of n (run the parts in parallel)')
    ap.add_argument('--no-squares', action='store_true', help='no counterbalanced groups (fewer examples to score)')
    a = ap.parse_args(argv)
    part, parts = (int(v) for v in a.shard.split('/')) if a.shard else (0, 1)
    ladders = read_ladders(a.ladders)
    everything, rows, programs = [], {}, {}
    keep = ('pair_id', 'family_id', 'before_sha256') + (('original_program',) if a.mode == 'renders' else ())
    with _open(a.manifest) as handle:
        for line in handle:
            row = json.loads(line)
            everything.append({k: row[k] for k in ('pair_id', 'family_id', 'before_sha256')})
            if a.mode == 'renders':
                programs[row['pair_id']] = row['original_program']['calls']
            if row['pair_id'] in ladders and lab.h('ladder_shard', row['pair_id']) % parts == part:
                rows[row['pair_id']] = {k: row[k] for k in keep}
    component = cand.components(everything)              # over the whole split, as build_examples.py does
    ctx, mismatched = {}, 0
    if a.mode == 'renders':
        if not a.sheets:
            raise SystemExit('renders: --sheets is needed (it names the settings behind each fact)')
        for path in a.sheets:
            more, wrong = contexts_from_sheets(path, rows)
            ctx.update(more)
            mismatched += wrong
        rows = {pair: row for pair, row in rows.items() if pair in ctx}
    builder = LadderBuilder(a.split, rows, a.mode, ctx=ctx, component=component, for_test=a.for_test, squares=not a.no_squares,
                            programs=programs)
    a.out.mkdir(parents=True, exist_ok=True)
    tag = '' if parts == 1 else '.%02dof%02d' % (part, parts)
    count = 0
    with open(a.out / ('EXAMPLES_%s_ladders%s.jsonl' % (a.split, tag)), 'w') as handle, _open(a.staged) as staged:
        for line in staged:
            record = json.loads(line)
            if record['pair_id'] in rows:
                for example in builder.build(record, ladders.get(record['pair_id'])):
                    handle.write(json.dumps(example) + '\n')
                    count += 1
    summary = builder.summary()
    summary.update(split=a.split, examples_written=count, pairs_in_this_part=len(rows), shard=a.shard,
                   pairs_whose_sheet_is_of_other_settings=mismatched)
    (a.out / ('SUMMARY_%s_ladders%s.json' % (a.split, tag))).write_text(json.dumps(summary, indent=1))
    print(json.dumps({'split': a.split, 'shard': a.shard, 'examples': count, 'ladders': summary['ladders'],
                      'squares_kept': summary['squares'].get('kept', 0), 'sheet_of_other_settings': mismatched}))


def merge_summaries(paths):
    """One summary from the parts of a sharded run: counts added, shares recomputed."""
    total = None

    def add(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return {k: add(a.get(k), b.get(k)) if k in a and k in b else (a.get(k) if k in a else b.get(k)) for k in sorted(set(a) | set(b), key=str)}
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return a
        return a + b
    for path in paths:
        part = json.loads(Path(path).read_text())
        total = part if total is None else add(total, part)
    for cell in (total or {}).get('rungs', {}).values():
        cell['kept_share'] = round(cell.get('kept', 0) / cell['rows'], 4) if cell.get('rows') else None
        cell['usable_at_scale'] = bool(cell['kept_share'] is not None and cell['kept_share'] >= ld.MIN_KEPT_SHARE)
    if total is not None:
        total['shard'] = 'merged from %d parts' % len(paths)
    return total


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == 'merge-summaries':          # merge-summaries OUT.json PART.json...
        Path(sys.argv[2]).write_text(json.dumps(merge_summaries(sys.argv[3:]), indent=1))
    else:
        main()
