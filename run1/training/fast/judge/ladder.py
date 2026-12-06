"""Request ladders (DESIGN_V3 section 4): the receiving side.

A ladder is one (original, edit) shown with several requests that differ from a base request by small, named
steps, so that the edit's grade falls from 5 toward 1 a little at a time. The requests are produced elsewhere
(by code and by Luna, text only; the labeling session owns both and every Luna call). This file is what the judge
session does with a ladder when it arrives:

  rows_of       one row per rung of a ladder object, in the labeling session's own format (request_ladder.py,
                `ladder-v1`): the step, the intended level, the text and the requirement list in the schema its
                labels already use (`scope`, `attribute`, `direction`, `mode`, `tier`, ...)
  validate      is the row well formed, and can every requirement be graded?
  keep          the rule that decides whether a rung is used, fixed before any ladder was built (DESIGN_V3 4.4)
  accept        apply both to rows whose grades have been recomputed by measurement (grade.py), and count what
                was dropped, by generator and step
  pairs         per pair of steps, how often the judge orders two requests for one edit the way the measured
                grades do (the slight-difference tests of DESIGN_V3 8). It also runs on the rows of the second
                judge, where the field is `req_kind`, to give the baseline those tests start from.

The label is never the generator's intended level. It is always the grade computed from the measured change of
the image the judge is shown. The intended level only decides whether the rung is kept.

    python3 -m training.fast.judge.ladder pairs --rows ROWS.jsonl.gz --field req_kind --out PAIRS.json

Standard-library Python 3.9. Numbers and text only.
"""
import argparse
import gzip
import itertools
import json
from collections import defaultdict

# step -> is the step meant to lower the grade of the edit the ladder was built on (None: not known in advance).
# Names are the labeling session's (request_ladder.py EXPLICIT_STEPS, STYLE_STEPS, FREE_STEP).
STEPS = {
    'exact': False,                 # the base request: what the edit did
    'clause_dropped': False,        # one requirement left out (lowers the grade only for a specific request)
    'amount_one_tier': True,        # one amount word moved one tier
    'amount_two_tiers': True,       # one amount word moved two tiers
    'clause_added': True,           # one requirement added that the edit does not show
    'place_swapped': True,          # one requirement moved to another tone zone
    'band_swapped': True,           # one requirement moved to another colour band or tint colour
    'clause_reversed': True,        # one requirement asked the other way
    'half_changed': True,           # about half of the requirements reversed
    'different': True,              # requirements the edit did not meet at all
    'opposite': True,               # every requirement asked the other way
    'luna_near': True,              # Luna's own nearly-right request; its list is validated and graded
    'style_look': False,            # a look word standing for the base list, which stays hidden
    'style_look_opposite': True,    # a look word standing for the opposite list
    'style_open': False,            # "make it better": the base list stays hidden; graded by bounds only
}
# Names used in DESIGN_V3 section 10 before the labeling session's file existed.
ALIASES = {'own': 'exact', 'reworded': 'exact', 'amount_moved': 'amount_one_tier', 'partly_different': 'half_changed',
           'wholly_different': 'different', 'style': 'style_look', 'open': 'style_open'}
HIDDEN_STEPS = ('style_look', 'style_look_opposite', 'style_open')
SCOPE_TYPES = ('whole', 'zone', 'band', 'region')
TIERS = ('slight', 'moderate', 'strong')
MIN_KEPT_SHARE = 0.70       # DESIGN_V3 4.4: a generator x step below this on its trial is not used at scale
TOLERANCE = 1               # kept when the computed grade is within one grade of the intended level


def step_name(name):
    return ALIASES.get(name, name)


def rows_of(ladder):
    """One row per rung of a labeling-session ladder object (the code generator's or the checked Luna one's)."""
    incomplete = bool(ladder.get('base_incomplete', True))
    out = []
    for rung in ladder.get('rungs') or []:
        hidden = bool(rung.get('hidden_requirements'))
        out.append({'ladder_id': ladder['ladder_id'], 'pair_id': ladder['pair_id'], 'rung': rung['rung'],
                    'step': step_name(rung['step']), 'intended': rung.get('intended_level'),
                    'text': rung['request'], 'generator': rung.get('generator', 'code'),
                    'text_source': rung.get('text_source', 'template'), 'register': rung.get('register'),
                    'role': ladder.get('base_role'), 'incomplete': incomplete, 'hidden': hidden,
                    'style': rung.get('style'), 'requirements': rung.get('requirements') or [],
                    'round_trip': rung.get('round_trip'), 'measured_against': ladder.get('measured_against'),
                    'sheet': ladder.get('fact_sheet_version'), 'ladder_version': ladder.get('ladder_version')})
    return out


def cell(requirement):
    """One key per place and kind of change (fact_sheet._scope_key: type, ref, and a region's tone zone)."""
    scope = requirement.get('scope') or {}
    return (scope.get('type'), str(scope.get('ref', '')).lower(), str(scope.get('zone', '')).lower(), requirement.get('attribute'))


def signature(requirement):
    return cell(requirement) + (requirement.get('direction'), str(requirement.get('colour') or '').lower(),
                                str(requirement.get('toward') or '').lower(),
                                requirement.get('tier') if requirement.get('mode') == 'word' else None)


def same_requirements(listed, parsed):
    """A wording says what its list says when a second, blind reading of the wording gives the same set of
    (place, attribute, direction, colour), with the same amount wherever one is stated."""
    return sorted(map(signature, listed), key=repr) == sorted(map(signature, parsed), key=repr)


def validate(row, attributes=None):
    """Problems of one row as a list of short strings; empty when the row can be graded.
    attributes: the attribute names grade.py can read (None skips that check, for tests without the vendored code)."""
    problems = [name + ' missing' for name in ('ladder_id', 'pair_id', 'rung', 'step', 'text', 'requirements') if row.get(name) is None]
    if problems:
        return problems
    step = row['step']
    if step not in STEPS:
        return ['unknown step ' + str(step)]
    if not isinstance(row['text'], str) or not row['text'].strip():
        problems.append('empty text')
    intended = row.get('intended')
    if intended is not None and intended not in (1, 2, 3, 4, 5):
        problems.append('intended level %r' % (intended,))
    if intended is None and step not in HIDDEN_STEPS:
        problems.append('no intended level')
    if not row['requirements']:
        problems.append('no requirement')
    seen = set()
    for item in row['requirements']:
        missing = [k for k in ('rid', 'scope', 'attribute', 'direction', 'mode', 'weight', 'critical') if item.get(k) is None]
        if missing:
            problems.append('requirement lacks ' + ', '.join(missing))
            continue
        if item['scope'].get('type') not in SCOPE_TYPES:
            problems.append('unknown scope type')
        if item['direction'] not in (-1, 1):
            problems.append('direction must be -1 or 1')
        if item['mode'] not in ('direction', 'word') or item.get('tier') not in TIERS + (None,) \
                or (item['mode'] == 'word' and item.get('tier') not in TIERS):
            problems.append('mode %r with size %r' % (item['mode'], item.get('tier')))
        if attributes is not None and item['attribute'] not in attributes:
            problems.append('attribute the measurement cannot read: ' + str(item['attribute']))
        if cell(item) in seen:
            problems.append('two requirements on one place and attribute')
        seen.add(cell(item))
    if row.get('round_trip') is not None and not same_requirements(row['requirements'], row['round_trip']):
        problems.append('second reading differs from the requirement list')
    return problems


def wording_check(row):
    """How the wording of a rung was checked against its list: 'template' (worded by the phrase code from the
    list), 'second_reading' (a blind reading returned the same list) or 'labeling_rules' (the labeling session's
    rule checks passed; no second reading)."""
    if row.get('text_source', 'template') == 'template':
        return 'template'
    return 'second_reading' if row.get('round_trip') is not None else 'labeling_rules'


def keep(row, grade, parent_grade, lo=None, hi=None, for_test=False):
    """DESIGN_V3 4.4. grade: the exact computed grade or None; lo/hi: computed bounds when there is no exact grade;
    parent_grade: the exact computed grade of the base rung on the same edit (None when unknown).
    Returns (kept, reason)."""
    lowers, intended = STEPS[row['step']], row.get('intended')
    if grade is None:
        if for_test and row['step'] != 'style_open':        # an open rung never has a grade; its test (W3) uses bounds
            return False, 'no exact grade'
        if lo is None or hi is None:
            return False, 'no grade and no bounds'
        if lo <= 1 and hi >= 5:
            return False, 'bounds say nothing'
        if intended is not None and not (lo - TOLERANCE <= intended <= hi + TOLERANCE):
            return False, 'intended level outside the computed bounds'
        return True, 'bounds'
    if intended is not None and abs(grade - intended) > TOLERANCE:
        return False, 'computed grade differs from the intended level by more than %d' % TOLERANCE
    if parent_grade is not None and row['step'] != 'exact':
        if grade > parent_grade:
            return False, 'graded above the base rung'
        if lowers and for_test and grade == parent_grade:
            return False, 'step did not lower the grade'
    return True, 'exact'


def accept(rows, grades, for_test=False, attributes=None):
    """rows: rows_of(...) rows; grades: {(ladder_id, rung): {'grade', 'lo', 'hi'}} recomputed by measurement on the
    edit the ladder was built on. -> (kept rows with the computed label attached, counts by generator and step)."""
    kept, counts = [], defaultdict(lambda: defaultdict(int))
    base = {}
    for row in rows:
        if row.get('step') == 'exact' and row.get('text_source', 'template') == 'template':
            base[row['ladder_id']] = (grades.get((row['ladder_id'], row['rung'])) or {}).get('grade')
    for row in rows:
        tally = counts['%s|%s' % (row.get('generator', '?'), row.get('step'))]
        tally['rows'] += 1
        problems = validate(row, attributes)
        if problems:
            tally['invalid'] += 1
            tally['invalid: ' + problems[0]] += 1
            continue
        label = grades.get((row['ladder_id'], row['rung']))
        if label is None:
            tally['not graded'] += 1
            continue
        ok, reason = keep(row, label.get('grade'), base.get(row['ladder_id']), label.get('lo'), label.get('hi'), for_test)
        if not ok:
            tally['dropped'] += 1
            tally['dropped: ' + reason] += 1
            continue
        tally['kept'] += 1
        kept.append(dict(row, grade=label.get('grade'), lo=label.get('lo'), hi=label.get('hi')))
    return kept, summary(counts)


def summary(counts):
    out = {}
    for key, tally in sorted(counts.items()):
        tally = dict(tally)
        tally['kept_share'] = round(tally.get('kept', 0) / tally['rows'], 4) if tally.get('rows') else None
        tally['usable_at_scale'] = bool(tally['kept_share'] is not None and tally['kept_share'] >= MIN_KEPT_SHARE)
        out[key] = tally
    return out


def pair_accuracy(rows, field='step', score='z', group=('pair_id', 'cid')):
    """For every two rows of one edit (same pair and candidate) whose exact grades differ: is the higher-graded
    request scored higher (ties count half)? Reported per unordered pair of `field` values, per grade gap, and for
    all pairs."""
    by_edit = defaultdict(list)
    for row in rows:
        if row.get('grade') is None or row.get(score) is None or row.get('e4_kind'):
            continue
        by_edit[tuple(row.get(k) for k in group)].append(row)
    cells = defaultdict(lambda: [0.0, 0])
    for members in by_edit.values():
        for a, b in itertools.combinations(members, 2):
            if a['grade'] == b['grade']:
                continue
            high, low = (a, b) if a['grade'] > b['grade'] else (b, a)
            won = 1.0 if high[score] > low[score] else 0.5 if high[score] == low[score] else 0.0
            gap = high['grade'] - low['grade']
            names = ' vs '.join(sorted((str(a.get(field)), str(b.get(field)))))
            for key in ('all', 'kinds: ' + names, 'grade gap: %d' % gap):
                cells[key][0] += won
                cells[key][1] += 1
    return {key: {'right': round(v[0], 1), 'pairs': v[1], 'share': round(v[0] / v[1], 4)}
            for key, v in sorted(cells.items())}


def read(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('pairs')
    p.add_argument('--rows', required=True)
    p.add_argument('--field', default='step')
    p.add_argument('--score', default='z')
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    result = pair_accuracy(read(a.rows), a.field, a.score)
    with open(a.out, 'w') as handle:
        json.dump(result, handle, indent=1)
    for key, tally in result.items():
        print('%-60s %6.1f%%  of %d' % (key, 100 * tally['share'], tally['pairs']))


if __name__ == '__main__':
    main()
