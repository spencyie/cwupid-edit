"""One compact label row per RL pair, for the reward: the visit's request joined to the pair's facts.

The reward's label reader (training/fast/reward/labels.py, ``label_from_export(row, edit_facts)``)
needs two things per pair that live in different files of the labeling export:

  the visit row      visits/rl-1/current/rl-1.jsonl.gz: the request, its role and wording style,
                     and Luna's list of the facts the request is built on (``measured_facts``; an
                     old clause list has ``requirements`` and ``verified_fact_ids`` instead)
  the fact sheet     exports/current/note-decisions.jsonl.gz, field ``edit_facts``: every visible
                     change of the person's edit (id, attribute, direction, tier, scope)

This tool pulls both for a list of pairs, plus the label row the visit was drawn from
(exports/current/rl-labels.jsonl.gz, the row with the visit's slot), and writes one JSON line
per pair:

  {"schema": "rl-pair-label/1", "pair_id": ..., "identity": {before/final/source hashes},
   "visit": <the visit row, unchanged>,
   "edit_facts": [...],                      the fact sheet, unchanged
   "notes": [...], "verdicts": {"1": "clear", ...}, "open_allowed": true,
   "luna": {"measured_facts", "about_measured_facts", "about_original_notes", "measured_whole",
            "sort_of_change", "note_mapping"} or null (a bank phrase or an old clause list has no
            Luna label row)}

    label = label_from_export(row["visit"], row["edit_facts"])       # the reward's own call

IT RUNS WHERE THE EXPORT IS (the burner): standard library only, no import from this repository,
so this one file can be copied there and run by itself. Each gzip file is read once, front to
back; a line is parsed only if it is one of the wanted pairs. Memory holds the wanted pairs'
compact rows only (about 2 KB per pair); --shard I/N takes every pair whose position in the pair
list is I modulo N, for a pool too large for one pass.

THE REWARD CHECK reads the same file (reward/check_files.py, labels.label_from_pair_row): each
line also carries ``before_sha256``, ``final_sha256`` and ``measured_whole`` (Luna's label row's
whole-picture numbers, when the pair has a Luna row) at the top level.

OTHER EXPORTS. --note-decisions and --labels take several files (the validation request run of
24 Nov keeps them per shard: run/shards/*/note-decisions.jsonl.gz, editor-labels.jsonl.gz).
That run's files differ from the RL export's in three ways, each handled by an option:
  --fill-visit-from-labels  its visit files hold no ``measured_facts``, ``about_original_notes``,
                     ``writer_policy``, ``word_count`` or ``language``: they are copied into the
                     visit from the label row with the visit's slot (the row the visit was built
                     from: build_visits.py), after checking that request, role, style, slot,
                     source, length class and writer request id agree. The copied names are listed
                     in the output row (``visit_filled_from_label``).
  --identity FILE    its rows carry no before_sha256, final_sha256 or family_id: a pair list with
                     them (the scoreboard's pairs.json, a JSON list, or any JSONL with pair_id) gives
                     them, and is checked against every row that does carry them.
  --slot X           (instead of --visits) for an export with label rows but no visit file: each
                     pair's visit is made from its label row with slot X, the way the campaign makes
                     a Luna visit (production_visits.visit / build_visits.py: the label row's
                     request, source, slot, role, wording_style, length_class, writer_policy,
                     word_count, writer_request_id, measured_facts and about_original_notes, plus
                     its source identity, language and visit number). WHICH slot a set of pairs is
                     scored with is not this tool's choice: it takes the slot it is given.
  (no option)        its note decisions have no ``label_outcome``: such a row counts; an explicit
                     outcome other than "accepted" never does, and a Luna-written request still needs
                     its label row, which an omitted pair does not have.

IT FAILS LOUDLY and writes nothing when a wanted pair has no visit, no accepted note decision,
or (for a Luna-written request) no label row with the visit's slot; when the three rows disagree
on the pair's identity or on the request text; or when a request asks for a fact its fact sheet
does not hold (the reward's reader would refuse that row later).

    python3 rl_labels.py extract --pairs PILOT/pairs.jsonl --visits visits/rl-1/current/rl-1.jsonl.gz \\
        --note-decisions exports/current/note-decisions.jsonl.gz --labels exports/current/rl-labels.jsonl.gz \\
        --out pilot-labels.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

SCHEMA = 'rl-pair-label/1'
IDENTITY = ('family_id', 'before_sha256', 'final_sha256', 'source_record_sha256')
# What is kept of the label row a visit was drawn from (the rest is the writer's working text).
LUNA_FIELDS = ('measured_facts', 'about_measured_facts', 'about_original_notes', 'measured_whole', 'sort_of_change')
_PAIR = re.compile(rb'"pair_id"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _open(path):
    path = str(path)
    return gzip.open(path, 'rb') if path.endswith('.gz') else open(path, 'rb')


def _pair_of(line):
    """The pair id of a JSON line without parsing it (None when the line has none)."""
    match = _PAIR.search(line)
    return json.loads(b'"' + match.group(1) + b'"') if match else None


def read_rows(path):
    """The rows of a pair list: a JSON list of objects with ``pair_id`` (pairs.json), a .jsonl[.gz]
    of such objects, or a text file of one pair id per line (rows {'pair_id': ...})."""
    with _open(path) as handle:
        data = handle.read()
    text = data.lstrip()
    if text.startswith(b'['):
        return [row if isinstance(row, dict) else {'pair_id': row} for row in json.loads(data)]
    return [json.loads(line) if line.startswith(b'{') else {'pair_id': line.decode('utf-8')}
            for line in (raw.strip() for raw in data.splitlines()) if line]


def read_pairs(path, shard=None):
    """The wanted pair ids, in order (any file ``read_rows`` reads). shard=(i, n) keeps the pairs at
    positions i, i + n, i + 2n, ..."""
    pairs = [row['pair_id'] for row in read_rows(path)]
    if len(set(pairs)) != len(pairs):
        raise ValueError('%s lists a pair more than once' % path)
    if shard is not None:
        index, count = shard
        pairs = pairs[index::count]
    if not pairs:
        raise ValueError('no pair to extract')
    return pairs


def _wanted_rows(paths, wanted):
    """(pair id, parsed row) of every line of one or several gzip JSONL files that belongs to a wanted pair."""
    for path in ([paths] if isinstance(paths, (str, Path)) else paths):
        with _open(path) as handle:
            for line in handle:
                pid = _pair_of(line)
                if pid in wanted:
                    yield pid, json.loads(line)


VISIT_FIELDS = ('request', 'source', 'slot', 'role', 'wording_style', 'length_class', 'writer_policy', 'word_count',
                'writer_request_id', 'measured_facts', 'about_original_notes')       # build_visits.FIELDS
SOURCE_IDENTITY = ('pair_id', 'pool', 'family_id', 'split', 'before_sha256', 'final_sha256', 'source_record_sha256',
                   'original_program_sha256')                                         # production_export.IDENTITY
SLOTS = 'ABCDEF'


def visits_from_labels(labels, wanted, slot):
    """{pair_id: visit row} made from the label rows with ``slot`` (see --slot)."""
    if slot not in SLOTS:
        raise ValueError('slot must be one of %s, found %r' % (SLOTS, slot))
    out = {}
    for pid, row in _wanted_rows(labels, wanted):
        if row.get('slot') != slot:
            continue
        if pid in out:
            raise ValueError('pair %r has two label rows with slot %s' % (pid, slot))
        visit = {k: row[k] for k in SOURCE_IDENTITY if row.get(k) is not None}
        visit.update(visit=SLOTS.index(slot) + 1, language=row.get('language') or 'en')
        visit.update({k: row[k] for k in VISIT_FIELDS if k in row})
        out[pid] = visit
    return out


# What a visit row takes from its label row when the visit file lacks them (build_visits.FIELDS and
# production_visits.visit: the visit is a copy of these fields of the label row of its slot).
FILL_FIELDS = ('measured_facts', 'about_original_notes', 'writer_policy', 'word_count', 'language')
AGREE_FIELDS = ('request', 'role', 'wording_style', 'slot', 'source', 'length_class', 'writer_request_id')


def _asked_facts(visit):
    """The fact ids a request asks for, as the reward's reader takes them from a visit row."""
    if visit.get('role') == 'open':
        return []
    if visit.get('wording_style') == 'old_rigid':
        verified = visit.get('verified_fact_ids') or {}
        return [str(verified[r['rid']]) for r in visit.get('requirements') or () if verified.get(r['rid']) is not None]
    return [str(f) for f in visit.get('measured_facts') or ()]


def extract(pairs, visits, note_decisions, labels, out, *, log=print, fill_visit=False, identity=None, slot=None):
    """Write the compact rows of ``pairs`` (a list of pair ids, the output's order) to ``out``.

    note_decisions, labels: a path or a list of paths. fill_visit: copy FILL_FIELDS a visit lacks
    from its label row. identity: {pair_id: row with before_sha256 / final_sha256 / family_id}.
    Returns a summary. Raises, with nothing written, on any pair that cannot be joined (see the
    module docstring); the message says how many and names the first few.
    """
    started = time.monotonic()
    wanted = set(pairs)
    identity = identity or {}
    problems = []

    def problem(kind, pid, detail=''):
        problems.append((kind, pid, detail))

    held_visits = {}
    if (visits is None) == (slot is None):
        raise ValueError('give a visit file or a slot to make the visits from the label rows, not both')
    rows = _wanted_rows(visits, wanted) if visits is not None else visits_from_labels(labels, wanted, slot).items()
    for pid, row in rows:
        if pid in held_visits:
            problem('two visit rows', pid)
        if not isinstance(row.get('request'), str) or not row['request'].strip():
            problem('visit without a request', pid)
        given = identity.get(pid, {})
        bad = [k for k in IDENTITY if k in given and row.get(k) is not None and row[k] != given[k]]
        if bad:
            problem('visit and the identity list disagree on', pid, ', '.join(bad))
        held_visits[pid] = row
    log(json.dumps({'visits_found': len(held_visits), 'of': len(wanted), 'seconds': round(time.monotonic() - started, 1)}))
    facts = {}
    for pid, row in _wanted_rows(note_decisions, wanted):
        if row.get('label_outcome', 'accepted') != 'accepted':
            continue                                 # an omitted pair has no fact sheet to give
        if pid in facts:
            problem('two accepted note decisions', pid)
        known = {**identity.get(pid, {}), **{k: v for k, v in held_visits.get(pid, {}).items() if v is not None}}
        bad = [k for k in IDENTITY if row.get(k) is not None and known.get(k) is not None and row[k] != known[k]]
        if bad:
            problem('note decision and visit disagree on', pid, ', '.join(bad))
        facts[pid] = {'edit_facts': row.get('edit_facts') or [], 'notes': row.get('notes') or [],
                      'verdicts': {n: (v or {}).get('shows') for n, v in (row.get('verdicts') or {}).items()},
                      'open_allowed': row.get('open_allowed')}
    log(json.dumps({'note_decisions_found': len(facts), 'seconds': round(time.monotonic() - started, 1)}))
    needs_label = {pid for pid, row in held_visits.items() if row.get('slot') is not None}
    luna = {}
    for pid, row in _wanted_rows(labels, needs_label):
        visit = held_visits[pid]
        if row.get('slot') != visit['slot']:
            continue
        if pid in luna:
            problem('two label rows for one slot', pid)
        if row.get('request') != visit.get('request'):
            problem('label row and visit differ in the request', pid, 'slot %s' % visit['slot'])
        if fill_visit:
            bad = [k for k in AGREE_FIELDS if k in visit and row.get(k) != visit[k]]
            if bad:
                problem('label row and visit differ on', pid, ', '.join(bad))
            added = [k for k in FILL_FIELDS if k not in visit and k in row]
            if added:
                visit.update({k: row[k] for k in added})
                visit['visit_filled_from_label'] = added
        if [str(f) for f in row.get('measured_facts') or ()] != [str(f) for f in visit.get('measured_facts') or ()]:
            problem('label row and visit differ in Luna\'s list', pid, 'slot %s' % visit['slot'])
        kept = {k: row.get(k) for k in LUNA_FIELDS}
        kept['note_mapping'] = [{k: m.get(k) for k in ('original_n', 'writer_n', 'fact_ids', 'shows')}
                                for m in row.get('writer_note_mapping') or ()]
        luna[pid] = kept
    log(json.dumps({'label_rows_found': len(luna), 'of': len(needs_label),
                    'seconds': round(time.monotonic() - started, 1)}))
    for pid in pairs:
        if pid in held_visits and not all(held_visits[pid].get(k) or identity.get(pid, {}).get(k)
                                          for k in ('before_sha256', 'final_sha256')):
            problem('no before_sha256 or final_sha256 (give --identity)', pid)
        if pid not in held_visits:
            problem('no visit', pid)
        if pid not in facts:
            problem('no accepted note decision', pid)
        if pid in needs_label and pid not in luna:
            problem('no label row with the visit\'s slot', pid, 'slot %s' % held_visits[pid].get('slot'))
        if pid in held_visits and pid in facts:
            known = {str(f.get('id')) for f in facts[pid]['edit_facts']}
            missing = sorted(set(_asked_facts(held_visits[pid])) - known)
            if missing:
                problem('the request asks for facts its fact sheet does not hold', pid, ', '.join(missing))
    if problems:
        kinds = {}
        for kind, pid, detail in problems:
            kinds.setdefault(kind, []).append('%s%s' % (pid, ' (%s)' % detail if detail else ''))
        text = '; '.join('%s: %d, e.g. %s' % (kind, len(found), ' | '.join(found[:3])) for kind, found in kinds.items())
        raise ValueError('%d of %d pairs cannot be joined, nothing written. %s' % (
            len({pid for _, pid, _ in problems}), len(pairs), text))
    out = Path(out)
    tmp = out.with_name(out.name + '.tmp')
    kinds, with_facts, digest = {}, 0, hashlib.sha256()
    opener = gzip.open if out.name.endswith('.gz') else open
    with opener(tmp, 'wb') as handle:
        for pid in pairs:
            visit = dict(held_visits[pid])
            added = visit.pop('visit_filled_from_label', None)
            known = {**identity.get(pid, {}), **{k: v for k, v in visit.items() if v is not None}}
            row = {'schema': SCHEMA, 'pair_id': pid, 'identity': {k: known[k] for k in IDENTITY if known.get(k) is not None},
                   'before_sha256': known['before_sha256'], 'final_sha256': known['final_sha256'],
                   'visit': visit, **facts[pid], 'luna': luna.get(pid)}
            if luna.get(pid) and luna[pid].get('measured_whole') is not None:
                row['measured_whole'] = luna[pid]['measured_whole']
            if added:
                row['visit_filled_from_label'] = added
            line = (json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
            handle.write(line)
            digest.update(line)
            kind = '%s/%s' % (visit.get('role'), visit.get('wording_style'))
            kinds[kind] = kinds.get(kind, 0) + 1
            with_facts += bool(_asked_facts(visit))
    os.replace(tmp, out)
    summary = {'out': str(out), 'pairs': len(pairs), 'by_kind': dict(sorted(kinds.items())),
               'requests_that_ask_for_a_fact': with_facts, 'with_a_luna_label_row': len(luna),
               'rows_sha256': digest.hexdigest(), 'seconds': round(time.monotonic() - started, 1)}
    log(json.dumps(summary))
    return summary


def load(path):
    """{pair_id: row} of a file written by ``extract`` (the trainer's side)."""
    rows = {}
    with _open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if row.get('schema') != SCHEMA:
                raise ValueError('%s is not a %s file' % (path, SCHEMA))
            if row['pair_id'] in rows:
                raise ValueError('%s holds pair %r twice' % (path, row['pair_id']))
            rows[row['pair_id']] = row
    return rows


def reward_inputs(row):
    """(visit row, edit facts): the two arguments of the reward's ``label_from_export``."""
    return row['visit'], row['edit_facts']


def _shard(text):
    match = re.fullmatch(r'(\d+)/(\d+)', text)
    if not match or not 0 <= int(match.group(1)) < int(match.group(2)):
        raise argparse.ArgumentTypeError('expected I/N with 0 <= I < N, found %r' % text)
    return int(match.group(1)), int(match.group(2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    e = sub.add_parser('extract', help='one compact row per pair, joined from the export')
    e.add_argument('--pairs', type=Path, required=True, help='pairs.jsonl of rl_subset, a visit file, or pair ids one per line')
    e.add_argument('--visits', type=Path, default=None, help='rl-<n>.jsonl.gz (or a visit file of another export)')
    e.add_argument('--slot', default=None, help='instead of --visits: make each visit from the label row with this slot')
    e.add_argument('--note-decisions', type=Path, nargs='+', required=True,
                   help='note-decisions.jsonl.gz of the export (several files: per-shard exports)')
    e.add_argument('--labels', type=Path, nargs='+', required=True,
                   help='rl-labels.jsonl.gz of the export (several files: per-shard editor-labels.jsonl.gz)')
    e.add_argument('--fill-visit-from-labels', action='store_true',
                   help='copy measured_facts and the other Luna fields a visit file lacks from the label row of its slot')
    e.add_argument('--identity', type=Path, default=None,
                   help='pair list giving before_sha256 / final_sha256 / family_id for rows that lack them')
    e.add_argument('--out', type=Path, required=True, help='.jsonl or .jsonl.gz')
    e.add_argument('--shard', type=_shard, default=None, help='I/N: only the pairs at positions I, I+N, ... of the list')
    args = ap.parse_args(argv)
    try:
        identity = None
        if args.identity is not None:
            identity = {row['pair_id']: {k: row[k] for k in IDENTITY if row.get(k) is not None}
                        for row in read_rows(args.identity)}
        extract(read_pairs(args.pairs, args.shard), args.visits, args.note_decisions, args.labels, args.out,
                fill_visit=args.fill_visit_from_labels, identity=identity, slot=args.slot)
    except ValueError as error:
        print('FAILED: %s' % error, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
