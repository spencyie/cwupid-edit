"""Turn rendered and measured candidates into graded examples and groups (DESIGN.md sections 3 and 4).

Standard library only (Python 3.9+), so it runs on the burner (numbers and text only) and on the box.

Inputs: a split's manifest, the labeling session's MEASUREMENTS file (unless generate.py measured the records
itself), and generate.py's GENERATED_<split>.jsonl. Output: EXAMPLES_<split>.jsonl (one graded example per
line), and SUMMARY_<split>.json (every count M1 reports).

  example  one (original, candidate, request): text, clause list, per-clause outcomes, grade, the groups it
           belongs to, the auxiliary targets, and the two image paths (relative to the generation folder).
  group    G1|pair          one request (the pair's own), every candidate
           G2|pair|cid      one candidate, several requests
           G3|pair|name     two candidates x two requests (counterbalanced)
           E4|pair          the frozen-judge test's three candidates (held-out only; label = expected verdict)

  python3 -m training.fast.judge.build_examples --split heldout --manifest heldout.jsonl.gz \
      --measurements MEASUREMENTS.jsonl.gz --generated GENERATED_heldout.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from . import candidates as cand
from . import grade as gr
from . import label as lab
from .vendor import fact_sheet as fs
from .vendor import measured_sheet as ms

EXAMPLES_VERSION = 'ex-v0'
N_UNRELATED = 2
LEND_MAX_ITEMS = 3               # an unrelated request is a short one: each extra clause is one more that may be unreadable
NO_EDIT_SHARE = 0.10             # DESIGN 4.2 (PLACEHOLDER)
INTERACTION_MIN = 2              # a 2x2 group counts for T4 when the diagonal beats the crossed pairs by 2 grades
E4_EXPECTED = {'human': 'follows', 'source': 'not', 'flipped': 'not'}
# Requests worded from the pair's own label, and candidates built from the pair's human program.
LABEL_OF_PAIR = ('own', 'opposite', 'single_rev', 'partial_rev', 'partial_tier', 'partial_add', 'e4')
DERIVED = ('human', 'source', 'flipped', 'single', 'mixed', 'timid', 'extra', 'globalised', 'e4_flipped')


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def read_rows(path):
    return [json.loads(line) for line in _open(path) if line.strip()]


def candidate_is_mono(measurement):
    return bool(ms.measure_fact({'type': 'whole'}, 'monochrome', measurement).get('visible'))


def v0_request(row):
    """The frozen-judge test's request (fs-prog-v0, seed 0) as gradable items: for the measurement's own
    accuracy on that test. The clause list shown to the judge comes from the E4 plan, not from here."""
    label = fs.build_label(row, seed=0)
    facts = {f['id']: f for f in label['fact_sheet']['facts']}
    exact = [lab._exact_item(i, e['parameter'], e['value']) for i, e in enumerate(label.get('exact') or [])]
    items = exact + [lab._item(r, facts[r['fact']]) for r in label['requirements']]
    return {'kind': 'e4', 'role': label['role'], 'text': label['text'], 'items': items, 'clauses': [], 'meta': {}}


def _facts_of(request, clause=None):
    """The fact ids behind a request (or behind one of its clauses)."""
    rids = None if clause is None else set(request['clauses'][clause]['rids'])
    return frozenset(i['fact'] or i['rid'] for i in request['items'] if rids is None or i['rid'] in rids)


class Builder:
    def __init__(self, split, rows, sensitivity=False, amounts='own'):
        # amounts: 'own' = fs-meas-v1 requests (M1/M2), 'net' = fs-meas-v2 (amount words from the net change).
        # The candidates were rendered once, planned from the v1 request; with 'net' the request-side
        # variants are rebuilt and the 2x2 groups keep only the pairs where the rendered candidate still
        # matches the rebuilt request (DESIGN amendment A8).
        self.sensitivity, self.amounts = sensitivity, amounts
        self.planned = {}
        self.split, self.rows = split, {r['pair_id']: r for r in rows}
        self.component = cand.components(rows)
        self.near = cand.neighbours(rows)
        self.own, self.ctx = {}, {}
        self.stats = {'pairs': 0, 'generated_ok': 0, 'generated_failed': 0, 'role': Counter(),
                      'reproduces_text': Counter(), 'renders': Counter(), 'render_failed': Counter(),
                      'grade': Counter(), 'no_grade_reason': Counter(), 'bounds_without_grade': Counter(), 'kind_bounds': defaultdict(Counter), 'kind_grade': defaultdict(Counter),
                      'request_grade': defaultdict(Counter), 'item_outcome': defaultdict(Counter),
                      'unresolved_reason': defaultdict(Counter), 'human_own_grade': Counter(),
                      'human_own_by_role': defaultdict(Counter), 'pairs_with_sibling_candidate': 0,
                      'sibling_candidates': 0, 'groups': Counter(), 'groups_ranked': Counter(),
                      'two_by_two': Counter(), 'examples': 0, 'caps': Counter(), 'e4': Counter(),
                      'pairs_with_all_siblings': Counter(), 'variant_kinds': Counter(),
                      'sensitivity': defaultdict(Counter)}

    # ---- pass 1: every pair's own request (needed to lend requests to other pairs)
    def add_label(self, pair, record):
        calls = self.rows[pair]['original_program']['calls']
        label = ms.build_label_v1(self.rows[pair], record, seed=0, amounts=self.amounts)
        own, ctx = lab.own_request(label, calls)
        self.own[pair], self.ctx[pair] = own, ctx
        if self.amounts != 'own':
            # What generate.py planned the candidates from: the v1 request and its single-clause choice.
            first, first_ctx = lab.own_request(ms.build_label_v1(self.rows[pair], record, seed=0), calls)
            index = lab.single_group(first_ctx, first['clauses']) if first['items'] else None
            self.planned[pair] = {'all': _facts_of(first), 'clauses': len(first['clauses']),
                                  'single': None if index is None else _facts_of(first, index)}

    def _single_index(self, pair, own):
        """The clause of this build's own request that the rendered 'single' candidate reversed, or None.
        With v1 amounts it is label.single_group's choice (None here: variants() computes it)."""
        planned = self.planned.get(pair)
        if planned is None or planned['single'] is None:
            return None
        return next((i for i in range(len(own['clauses'])) if _facts_of(own, i) == planned['single']), None)

    def lendable(self):
        """Pairs whose own request can be scored against another photo's edit: graded, no region."""
        return sorted(p for p, own in self.own.items() if own['items'] and own['role'] in lab.GRADED_ROLES
                      and own['role'] != 'selective' and not lab.has_region(own) and len(own['items']) <= LEND_MAX_ITEMS)

    # ---- pass 2: one generated pair -> examples
    def _calls(self, pair, entry):
        if 'calls' in entry:
            return entry['calls']
        if entry['kind'] == 'source':
            return []
        if entry['kind'] == 'human':
            return self.rows[pair]['original_program']['calls']
        return self.rows[entry['meta']['pair_id']]['original_program']['calls']

    def _base(self, pair, entry, request):
        """The program the request's label was built from, when this candidate was derived from it
        (grade.witness then reads what was done to each requirement's own controls)."""
        if request['kind'] in LABEL_OF_PAIR:
            return self.rows[pair]['original_program']['calls'] if entry['kind'] in DERIVED else None
        if request['kind'] == 'sibling' and entry['kind'] == 'sibling' and entry['meta']['pair_id'] == request['meta']['from']:
            return self.rows[request['meta']['from']]['original_program']['calls']
        return None

    def _example(self, pair, entry, request, groups, original, count=True):
        row = self.rows[pair]
        calls = self._calls(pair, entry)
        result = gr.evaluate(request['items'], entry['main'], role=request['role'], calls=calls,
                             base_calls=self._base(pair, entry, request), mono=candidate_is_mono(entry['main']))
        clause_out = lab.clause_outcomes(request, result['outcomes'])
        s = self.stats
        if count and self.sensitivity and result['grade'] is not None and request['items']:
            # How many graded examples change grade when one placeholder of the rule moves.
            variants = {name: gr.grade(request['items'], result['outcomes'], role=request['role'],
                                       measurement=entry['main'], rule=rule)['grade']
                        for name, rule in gr.RULE_VARIANTS.items()}
            for name, share in gr.TOLERANCE_VARIANTS.items():
                variants[name] = gr.evaluate(request['items'], entry['main'], role=request['role'], calls=calls,
                                             base_calls=self._base(pair, entry, request),
                                             mono=candidate_is_mono(entry['main']), tier_tolerance=share)['grade']
            for name, other in variants.items():
                tally = s['sensitivity'][name]
                tally['graded'] += 1
                if other is None:
                    tally['loses_grade'] += 1
                    continue
                tally['delta_%+d' % (other - result['grade'])] += 1
                tally['changed'] += other != result['grade']
                tally['crosses_accept_line'] += (other >= 3) != (result['grade'] >= 3)
        if count:
            for item, o in zip(request['items'], result['outcomes']):
                s['item_outcome'][item['attribute']][o['outcome']] += 1
                if o['outcome'] == 'unresolved':
                    s['unresolved_reason'][item['attribute']][o.get('reason')] += 1
            if result['grade'] is None:
                s['no_grade_reason'][result['reason']] += 1
                s['bounds_without_grade']['%s-%s' % (result['lo'], result['hi'])] += 1
                s['kind_bounds'][entry['kind'] + '/' + request['kind']]['%s-%s' % (result['lo'], result['hi'])] += 1
            else:
                s['grade'][result['grade']] += 1
                s['kind_grade'][entry['kind']][result['grade']] += 1
                s['request_grade'][request['kind']][result['grade']] += 1
                for cap in result['caps']:
                    s['caps'][cap] += 1
            s['examples'] += 1
        return {'id': '%s|%s|%s' % (pair, entry['cid'], request['kind'] + str(request['meta'].get('n', ''))),
                'split': self.split, 'component': self.component[pair], 'pair_id': pair,
                'photo': row['before_sha256'], 'cid': entry['cid'], 'cand_kind': entry['kind'],
                'req_kind': request['kind'], 'role': request['role'], 'request': request['text'],
                # The pair whose own request this is, word for word (own, sibling, unrelated): the key a
                # rewording of that request is joined on. None for constructed requests.
                'request_of': pair if request['kind'] == 'own' else request['meta'].get('from'),
                'clauses': [c['text'] for c in request['clauses']], 'clause_outcomes': clause_out,
                'clause_attrs': [sorted({i['attribute'] for i in request['items'] if i['rid'] in c['rids']})
                                 for c in request['clauses']],
                'grade': result['grade'], 'lo': result['lo'], 'hi': result['hi'], 'S': result['S'],
                'caps': result['caps'], 'reason': result['reason'],
                'groups': list(groups), 'change': gr.change_vector(entry['main']), 'sim': entry.get('sim'),
                'delta_e': (entry['main'].get('whole') or {}).get('delta_e'),
                'image': entry['image'], 'original': original, 'version': EXAMPLES_VERSION}

    def build(self, generated, lend_pool):
        pair = generated['pair_id']
        s = self.stats
        s['pairs'] += 1
        if not generated.get('ok'):
            s['generated_failed'] += 1
            return []
        s['generated_ok'] += 1
        own, ctx = self.own[pair], self.ctx[pair]
        s['role'][own['role']] += 1
        s['reproduces_text'][str(generated['label'].get('reproduces_text'))] += 1
        entries = {}
        for entry in generated['candidates']:
            s['renders'][entry['kind']] += 1
            if entry.get('status') == 'rendered':
                entries[entry['cid']] = entry
            else:
                s['render_failed'][entry['kind']] += 1
        if 'human' not in entries or 'source' not in entries:
            return []
        original = entries['source']['image']
        human = entries['human']
        examples = {}

        def put(entry, request, groups):
            key = (entry['cid'], request['kind'], request['meta'].get('n', ''))
            if key in examples:
                examples[key]['groups'] = sorted(set(examples[key]['groups']) | set(groups))
            else:
                examples[key] = self._example(pair, entry, request, groups, original)
            return examples[key]

        graded_own = bool(own['items']) and own['role'] in lab.GRADED_ROLES
        siblings = [e for e in entries.values() if e['kind'] == 'sibling']
        s['sibling_candidates'] += len(siblings)
        s['pairs_with_sibling_candidate'] += bool(siblings)
        s['pairs_with_all_siblings'][min(self.near[pair]['all_siblings'], 5)] += 1

        # G1: the pair's own request, every candidate.
        if graded_own or own['role'] == 'none':
            for entry in entries.values():
                if entry['kind'] != 'e4_flipped':
                    put(entry, own, ['G1|' + pair])
            result = examples[('human', 'own', '')]
            s['human_own_grade'][result['grade']] += 1
            s['human_own_by_role'][own['role']][result['grade']] += 1

        # G2: the human edit, several requests.
        g2 = 'G2|%s|human' % pair
        requests = []
        matched = self._single_index(pair, own) if self.amounts != 'own' else None
        if graded_own:
            requests += lab.variants(own, ctx, human['main'], gr.program_view(self.rows[pair]['original_program']['calls']),
                                     single=matched)
        for index, sibling in enumerate(siblings):
            other = self.own.get(sibling['meta']['pair_id'])
            if other and other['items'] and other['role'] in lab.GRADED_ROLES:
                request = lab.borrowed(other, 'sibling', sibling['meta']['pair_id'])
                request['meta']['n'] = index
                requests.append(request)
        attempt, taken, texts = 0, 0, {own['text']} | {r['text'] for r in requests}
        while lend_pool and taken < N_UNRELATED and attempt < 32:
            donor = lend_pool[lab.h(pair, 'unrelated', attempt) % len(lend_pool)]
            attempt += 1
            if self.component[donor] != self.component[pair] and self.own[donor]['text'] not in texts:
                texts.add(self.own[donor]['text'])
                request = lab.borrowed(self.own[donor], 'unrelated', donor)
                request['meta']['n'] = taken
                requests.append(request)
                taken += 1
        if lab.unit(pair, 'no_edit') < NO_EDIT_SHARE and own['role'] != 'none':
            requests.append(lab.no_edit_request(pair))
            put(entries['source'], requests[-1], ['G2|%s|source' % pair, 'G1n|' + pair])
            put(human, requests[-1], ['G1n|' + pair])
        if graded_own or own['role'] == 'none':
            put(human, own, [g2])
        by_kind = {}
        for request in requests:
            s['variant_kinds'][request['kind']] += 1
            put(human, request, [g2])
            by_kind.setdefault(request['kind'], []).append(request)

        # G3: two candidates x two requests.
        def two_by_two(name, b_entry, rb):
            group = 'G3|%s|%s' % (pair, name)
            cells = [put(human, own, [group]), put(b_entry, own, [group]), put(human, rb, [group]),
                     put(b_entry, rb, [group, 'G2|%s|%s' % (pair, b_entry['cid'])])]
            put(b_entry, own, ['G2|%s|%s' % (pair, b_entry['cid'])])
            grades = [c['grade'] for c in cells]
            s['two_by_two'][name.rstrip('0123456789') + '_built'] += 1
            if None not in grades:
                interaction = grades[0] + grades[3] - grades[1] - grades[2]
                s['two_by_two'][name.rstrip('0123456789') + '_graded'] += 1
                s['two_by_two'][name.rstrip('0123456789') + '_valid'] += interaction >= INTERACTION_MIN
                for cell in cells:
                    cell.setdefault('interaction', {})[group] = interaction

        if graded_own:
            clauses = len(own['clauses'])
            b_cid = generated.get('aliases', {}).get('single' if clauses > 1 else 'flipped')
            rb = (by_kind.get('single_rev') if clauses > 1 else by_kind.get('opposite')) or [None]
            fits = True
            if self.amounts != 'own':
                # The rendered candidate reversed the v1 request's clause (or all of it): keep the group only
                # where this build's request variant reverses the same facts.
                planned = self.planned[pair]
                fits = (matched is not None and rb[0] is not None and rb[0]['meta'].get('clause') == matched) if clauses > 1 \
                    else planned['all'] == _facts_of(own)
                s['two_by_two']['single_fits_rendered' if fits else 'single_not_rendered_for_this_request'] += 1
            if fits and b_cid in entries and rb[0] is not None:
                two_by_two('single', entries[b_cid], rb[0])
            for request in by_kind.get('sibling', []):
                sibling = next(e for e in siblings if e['meta']['pair_id'] == request['meta']['from'])
                two_by_two('sib%d' % request['meta']['n'], sibling, request)

        # E4: the frozen-judge test's packets (held-out only). The label is the expected verdict.
        e4 = generated.get('e4') or {}
        out = list(examples.values())
        if e4.get('items'):
            request = v0_request(self.rows[pair])
            request['clauses'] = [{'text': item['text'], 'rids': []} for item in e4['items']]
            if request['text'] != e4['request']:
                raise ValueError('seed-0 request differs from the E4 plan for ' + pair)
            for kind, cid in (('human', 'human'), ('source', 'source'), ('flipped', e4.get('flipped_cid'))):
                if cid not in entries:
                    s['e4']['missing_' + kind] += 1
                    continue
                example = self._example(pair, entries[cid], request, ['E4|' + pair], original, count=False)
                example.update(id='%s|%s|e4' % (pair, kind), e4_kind=kind, e4_expected=E4_EXPECTED[kind],
                               e4_role=e4['role'], e4_item_ids=[item['id'] for item in e4['items']],
                               clause_outcomes=None)
                s['e4'][kind] += 1
                out.append(example)
        for example in out:
            for group in example['groups']:
                s['groups'][group.split('|')[0]] += 1
        return out


# ------------------------------------------------------------------------------- shortcut checks (CPU)
def pairwise(examples, score, prefix):
    """Within every group whose id starts with prefix: over member pairs with different grades, how often
    the higher grade has the higher score (ties count half). Returns (accuracy, pairs)."""
    groups = defaultdict(list)
    for example in examples:
        if example['grade'] is None:
            continue
        for group in example['groups']:
            if group.startswith(prefix):
                groups[group].append(example)
    right, total = 0.0, 0
    for members in groups.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if a['grade'] == b['grade']:
                    continue
                hi, lo = (a, b) if a['grade'] > b['grade'] else (b, a)
                sh, sl = score(hi), score(lo)
                right += 1.0 if sh > sl else 0.5 if sh == sl else 0.0
                total += 1
    return (right / total if total else None), total


def text_model(train):
    """Naive Bayes on request words: P(grade >= 4) against P(grade <= 2). Returns a scoring function."""
    counts = {True: Counter(), False: Counter()}
    docs = Counter()
    for example in train:
        if example['grade'] is None or example['grade'] == 3:
            continue
        high = example['grade'] >= 4
        docs[high] += 1
        counts[high].update(set(example['request'].lower().replace(',', ' ').replace('.', ' ').split()))
    vocabulary = set(counts[True]) | set(counts[False])

    def score(example):
        words = set(example['request'].lower().replace(',', ' ').replace('.', ' ').split())
        total = math.log((docs[True] + 1) / (docs[False] + 1))
        for word in words & vocabulary:
            total += math.log((counts[True][word] + 1) / (docs[True] + 2)) - math.log((counts[False][word] + 1) / (docs[False] + 2))
        return total
    return score


def shortcut_checks(train, test):
    """How far the grade can be guessed without relating the request to the change (DESIGN section 5)."""
    out = {}
    words = text_model(train)
    kind_mean = defaultdict(list)
    for example in train:
        if example['grade'] is not None:
            kind_mean[(example['cand_kind'], example['req_kind'])].append(example['grade'])
    kind_mean = {k: sum(v) / len(v) for k, v in kind_mean.items()}
    scorers = {'request_words_only': words,
               'size_of_change_only': lambda e: e.get('delta_e') or 0.0,
               'how_it_was_made_only': lambda e: kind_mean.get((e['cand_kind'], e['req_kind']), 3.0)}
    for name, scorer in scorers.items():
        out[name] = {}
        for prefix, meaning in (('G1|', 'same_request_varied_edit'), ('G2|', 'same_edit_varied_request'), ('G3|', 'two_by_two')):
            accuracy, pairs = pairwise(test, scorer, prefix)
            out[name][meaning] = {'pairwise_accuracy': None if accuracy is None else round(accuracy, 4), 'pairs': pairs}
    return out


def plain(value):
    if isinstance(value, (Counter, defaultdict, dict)):
        return {str(k): plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    return value


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--measurements', type=Path, default=None)
    ap.add_argument('--generated', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sensitivity', action='store_true', help='also count grade changes under each rule variant')
    ap.add_argument('--amounts', choices=sorted(ms.VERSIONS), default='own',
                    help="'own': fs-meas-v1 requests (M1/M2); 'net': fs-meas-v2 (amount words from the net change)")
    ap.add_argument('--ladders', type=Path, nargs='+', default=None,
                    help="request ladders from the labeling session (DESIGN_V3 section 4); their examples follow each pair's own")
    ap.add_argument('--ladders-for-test', action='store_true', help='keep only rungs with an exact grade (DESIGN_V3 4.4)')
    a = ap.parse_args(argv)
    rows = read_rows(a.manifest)
    builder = Builder(a.split, rows, sensitivity=a.sensitivity, amounts=a.amounts)
    wanted, seen = set(builder.rows), set()
    if a.measurements:
        for line in _open(a.measurements):
            record = json.loads(line)
            if record.get('pair_id') in wanted:
                builder.add_label(record['pair_id'], record)
                seen.add(record['pair_id'])
    for line in _open(a.generated):                        # records measured by generate.py itself
        generated = json.loads(line)
        if generated.get('record') and generated['pair_id'] not in seen:
            builder.add_label(generated['pair_id'], generated['record'])
            seen.add(generated['pair_id'])
    for pair in wanted - seen:
        builder.add_label(pair, None)
    pool = builder.lendable()
    a.out.mkdir(parents=True, exist_ok=True)
    count = 0
    ladders, ladder_builder = {}, None
    if a.ladders:
        from . import ladder_examples as lex            # imported here: that module imports this one
        ladders = lex.read_ladders(a.ladders)
        ladder_builder = lex.LadderBuilder(a.split, builder.rows, 'renders', ctx=builder.ctx, component=builder.component,
                                           for_test=a.ladders_for_test)
    with open(a.out / ('EXAMPLES_%s.jsonl' % a.split), 'w') as handle:
        for line in _open(a.generated):
            generated = json.loads(line)
            if generated['pair_id'] not in wanted:
                continue
            for example in builder.build(generated, pool):
                handle.write(json.dumps(example) + '\n')
                count += 1
            if ladder_builder is not None:
                for example in ladder_builder.build(generated, ladders.get(generated['pair_id'])):
                    handle.write(json.dumps(example) + '\n')
                    count += 1
    summary = plain(builder.stats)
    summary.update(split=a.split, manifest_rows=len(rows), labels_without_record=len(wanted - seen),
                   lendable_requests=len(pool), examples_written=count, versions={
                       'examples': EXAMPLES_VERSION, 'grade': gr.GRADE_VERSION, 'sheet': ms.VERSIONS[a.amounts][0],
                       'bounds': ms.BOUNDS_VERSION, 'label': ms.VERSIONS[a.amounts][1], 'amounts': a.amounts})
    if ladder_builder is not None:
        summary['ladders'] = ladder_builder.summary()
    (a.out / ('SUMMARY_%s.json' % a.split)).write_text(json.dumps(summary, indent=1))
    print(json.dumps({'split': a.split, 'examples': count, 'pairs': summary['pairs'],
                      'generated_failed': summary['generated_failed'], 'grade': summary['grade']}))


if __name__ == '__main__':
    main()
