"""Production request visits: one preselected request per pair per visit.

The Q18 label workspace's ``production_visits.py`` assembles, from a complete
production export, ``visits/sft/current/sft-{1..6}.jsonl.gz`` and ``mix.json``:
exactly one request per accepted pair per pass, already drawn by the plan's
role and style shares (plan 2026-11-22.50, A3). The trainer must use that draw
as is, so this module only loads, checks and looks up; it never selects.

RL (adopted proposal of 25 Nov 2026, section 3: "RL requests wired into the RL
trainer"). ``production_visits.py --pool rl --rl-visit N`` writes the same
format for the RL pool: ``visits/rl-N/current/rl-N.jsonl.gz`` and ``mix.json``
with ``pool: "rl"`` and ``passes: [N]``, one request per accepted RL pair.
``load_visits(directory, pool='rl')`` reads it with the same checks. RL pairs
have no recorded edit program, so their rows carry no
``original_program_sha256``; an RL row must name its photo instead
(``before_sha256``), because that is what the RL trainer binds a record to
(``bind_rows``). Leaving kinds of request out of a run (``parse_kinds``; the
pilot leaves feeling, scene and open requests out, proposal sections 4.8 and
4.11) happens when the pool is bound, never by editing the visit files.

A visit is bound to its teacher target by source identity, not by pair id
alone: each compiled record carries ``source_identity`` (written by
``cpu_capture`` from its manifest row, whose ``original_program.calls`` the
capture restored exactly), and the records directory carries
``RECORD_INDEX.jsonl`` with the same identity per file. The trainer refuses a
record whose identity disagrees with its visit on any shared field.

    python -m training.fast.visits manifest --visits visits/sft/current \
        --pairs editor-production-pairs.jsonl.gz --native sft_train.jsonl.gz --out accepted.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import sys
from pathlib import Path

from .requests import file_sha256

VISIT_VERSION = 'request-visits-v1'
INDEX_NAME = 'RECORD_INDEX.jsonl'
# Identity fields shared by native rows, frozen production pairs, labels and visits.
IDENTITY = ('pair_id', 'family_id', 'before_sha256', 'final_sha256', 'source_record_sha256',
            'original_program_sha256')
# Every label and visit row carries these (production_export.source_identity).
REQUIRED = ('pair_id', 'source_record_sha256', 'original_program_sha256')
# RL rows: production_export.source_identity requires source_record_sha256 for both pools and
# original_program_sha256 for SFT only; the photo's hash is what the RL trainer binds by.
RL_REQUIRED = ('pair_id', 'before_sha256', 'source_record_sha256')
RL_IDENTITY = tuple(k for k in IDENTITY if k != 'original_program_sha256')
POOLS = {'sft': ('SFT training', REQUIRED), 'rl': ('RL', RL_REQUIRED)}
METADATA = ('role', 'wording_style', 'source', 'slot', 'tier', 'length_class', 'writer_request_id')


def program_sha256(calls):
    """Digest of a native human program, as the production export computes it."""
    text = json.dumps(calls, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def record_identity(row):
    """Source identity of a native SFT manifest row (the capture's input)."""
    program = row['original_program']
    if program.get('before_sha256') not in (None, row['before_sha256']):
        raise ValueError('program before_sha256 differs from the row on %r' % row['pair_id'])
    identity = {'pair_id': row['pair_id'], 'family_id': row.get('family_id'),
                'before_sha256': row['before_sha256'], 'final_sha256': row.get('final_sha256'),
                'source_record_sha256': row.get('source_record_sha256'),
                'original_program_sha256': program.get('program_sha256')}
    identity = {k: v for k, v in identity.items() if v is not None}
    missing = [k for k in REQUIRED if k not in identity]
    if missing:
        raise ValueError('manifest row %r lacks %s' % (row['pair_id'], ', '.join(missing)))
    return identity


def conflicts(a, b, required=REQUIRED):
    """Names of identity fields that are missing from either side or that disagree."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return ['source_identity']
    bad = [k for k in required if k not in a or k not in b]
    return bad + [k for k in IDENTITY if k in a and k in b and a[k] != b[k] and k not in bad]


def _rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for lineno, line in enumerate(handle, 1):
            yield lineno, json.loads(line)


def load_visits(directory, split='train', pool='sft'):
    """Load a completed visit generation: identity per pair and one entry per pass.

    Checks mix.json's pool, split and passes, one row per accepted pair in every
    pass file, the visit number, the split, a nonempty request and the same
    source identity on every pass. Texts may repeat across passes. split='train'
    is the training generation (production_visits.py); split='validation' is the
    held-out generation of build_validation_visits, where visit k is slot k.

    pool='rl' reads an RL generation (``rl-<n>.jsonl.gz``; production_visits.py
    writes one visit number per folder, so ``passes`` is ``[n]``): the same
    checks, with RL_REQUIRED in place of REQUIRED.
    """
    if pool not in POOLS:
        raise ValueError('unknown visit pool %r' % (pool,))
    wanted, required = pool, POOLS[pool][1]
    directory = Path(directory)
    mix_path = directory / 'mix.json'
    mix = json.loads(mix_path.read_text())
    pool, numbers = mix.get('pool'), mix.get('passes')
    if pool != wanted:
        raise ValueError('%s: %s needs pool "%s", found %r' % (mix_path, POOLS[wanted][0], wanted, pool))
    if mix.get('split', 'train') != split:
        raise ValueError('%s is a %s visit generation; a %s one is needed here'
                         % (mix_path, mix.get('split', 'train'), split))
    if pool == 'sft':
        if not isinstance(numbers, list) or numbers != list(range(1, len(numbers) + 1)):
            raise ValueError('%s: passes must be 1..n, found %r' % (mix_path, numbers))
    elif (not isinstance(numbers, list) or not numbers or len(set(numbers)) != len(numbers)
          or any(type(n) is not int or n < 1 for n in numbers)):
        raise ValueError('%s: passes must be distinct positive visit numbers, found %r' % (mix_path, numbers))
    pairs, visits, digests = {}, {}, {}
    for number in numbers:
        path = directory / ('%s-%d.jsonl.gz' % (pool, number))
        digests[path.name] = file_sha256(path)
        seen = set()
        for lineno, row in _rows(path):
            where = '%s:%d' % (path, lineno)
            pid = row.get('pair_id')
            if row.get('visit') != number or row.get('pool') != pool:
                raise ValueError('%s: expected visit %d of pool %s' % (where, number, pool))
            if row.get('split', 'train') != split:
                raise ValueError('%s: expected a row of the %s split' % (where, split))
            text = row.get('request')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('%s: request must be a nonempty string' % where)
            if pid in seen:
                raise ValueError('%s: pair %r repeats within pass %d' % (where, pid, number))
            seen.add(pid)
            identity = {k: row[k] for k in IDENTITY if k in row}
            if pid in pairs:
                bad = conflicts(pairs[pid], identity, required)
                if bad:
                    raise ValueError('%s: %s differ from pass 1 on %r' % (where, ', '.join(bad), pid))
            elif number != numbers[0]:
                raise ValueError('%s: pair %r is absent from pass 1' % (where, pid))
            else:
                missing = [k for k in required if k not in identity]
                if missing:
                    raise ValueError('%s: lacks %s' % (where, ', '.join(missing)))
                pairs[pid], visits[pid] = identity, []
            entry = {'request': text}
            entry.update({k: sys.intern(row[k]) for k in METADATA if isinstance(row.get(k), str)})
            visits[pid].append(entry)
        if seen != set(pairs):
            raise ValueError('%s covers %d pairs; pass 1 covers %d' % (path, len(seen), len(pairs)))
    if mix.get('accepted_pairs') != len(pairs):
        raise ValueError('%s: accepted_pairs %r but the pass files hold %d pairs'
                         % (mix_path, mix.get('accepted_pairs'), len(pairs)))
    config = {'version': VISIT_VERSION, 'pool': pool, 'passes': numbers, 'accepted_pairs': len(pairs),
              'mix_sha256': file_sha256(mix_path), 'files': digests, 'seed': mix.get('seed'),
              'base_writer_policy': mix.get('base_writer_policy'), 'source_manifest': mix.get('source_manifest'),
              'fixture': mix.get('fixture')}
    if split != 'train':
        config.update(split=split, slots=mix.get('slots'))
    return {'pairs': pairs, 'visits': visits, 'config': config}


VALIDATION_SLOTS = 'ABCDEF'


def build_validation_visits(labels, out):
    """Held-out visit generation from finished validation labels: visit k is slot k of every pair.

    Owner, 23 Nov 2026 (val.six_requests): held-out evaluation uses all six Luna requests of each
    validation pair. labels are the shard files editor-labels.jsonl.gz of the validation request run.
    Every accepted pair must have exactly the six slots A-F with one identity; nothing is drawn or
    dropped. Writes mix.json and sft-{1..6}.jsonl.gz in the format load_visits(split='validation') reads.
    """
    out = Path(out)
    if out.exists():
        raise ValueError('%s exists; write a validation visit generation to a new folder' % out)
    by_pair, identities, digests, policies = {}, {}, {}, set()
    for path in sorted(Path(p) for p in labels):
        digests['%s/%s' % (path.parent.name, path.name)] = file_sha256(path)
        for lineno, row in _rows(path):
            where = '%s:%d' % (path, lineno)
            pid, slot, text = row.get('pair_id'), row.get('slot'), row.get('request')
            if row.get('pool') != 'sft' or row.get('split', 'validation') != 'validation':
                raise ValueError('%s: not an SFT validation label' % where)
            if slot not in VALIDATION_SLOTS or not isinstance(text, str) or not text.strip():
                raise ValueError('%s: needs a slot A-F and a nonempty request' % where)
            identity = {k: row[k] for k in IDENTITY if k in row}
            missing = [k for k in REQUIRED if k not in identity]
            if missing:
                raise ValueError('%s: lacks %s' % (where, ', '.join(missing)))
            if identities.setdefault(pid, identity) != identity:
                raise ValueError('%s: identity of %r differs between its labels' % (where, pid))
            if slot in by_pair.setdefault(pid, {}):
                raise ValueError('%s: slot %s of %r appears twice' % (where, slot, pid))
            by_pair[pid][slot] = row
            policies.add(row.get('writer_policy'))
    short = sorted(pid for pid, rows in by_pair.items() if set(rows) != set(VALIDATION_SLOTS))
    if not by_pair or short:
        raise ValueError('%d pairs lack one of the six slots, e.g. %s' % (len(short), short[:3]))
    tmp = out.with_name(out.name + '.tmp')
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for number, slot in enumerate(VALIDATION_SLOTS, 1):
        with gzip.open(tmp / ('sft-%d.jsonl.gz' % number), 'wt', encoding='utf-8') as handle:
            for pid in sorted(by_pair):
                row = by_pair[pid][slot]
                visit = {**identities[pid], 'pool': 'sft', 'split': 'validation', 'visit': number, 'slot': slot,
                         'request': row['request']}
                visit.update({k: row[k] for k in METADATA if isinstance(row.get(k), str) and k != 'slot'})
                handle.write(json.dumps(visit, ensure_ascii=False, sort_keys=True) + '\n')
    mix = {'pool': 'sft', 'split': 'validation', 'passes': list(range(1, len(VALIDATION_SLOTS) + 1)),
           'slots': VALIDATION_SLOTS, 'accepted_pairs': len(by_pair), 'seed': None,
           'base_writer_policy': policies.pop() if len(policies) == 1 else None, 'labels': digests}
    (tmp / 'mix.json').write_text(json.dumps(mix, indent=1, sort_keys=True) + '\n')
    tmp.replace(out)
    return {'visits': str(out), 'accepted_pairs': len(by_pair), 'label_rows': 6 * len(by_pair),
            'label_files': len(digests)}


def kind_of(entry):
    """'role/wording_style' of a visit entry, e.g. 'general/plain' or 'specific/vision'."""
    return '%s/%s' % (entry.get('role'), entry.get('wording_style'))


def parse_kinds(text):
    """``--visit-kinds``: comma-separated roles ('specific') or 'role/wording_style' pairs
    ('general/plain') -> a sorted tuple, or None for no limit."""
    if text is None or not str(text).strip():
        return None
    kinds = [part.strip() for part in str(text).split(',')]
    if any(not k or k.count('/') > 1 or any(not piece.strip() for piece in k.split('/')) for k in kinds):
        raise ValueError('--visit-kinds takes roles or role/style pairs separated by commas, found %r' % (text,))
    return tuple(sorted(set(kinds)))


def bind_rows(rows, generation, *, kinds=None):
    """RL: bind the pool's records (their manifest rows, in record order) to an RL visit generation.

    Every record must have an accepted visit and agree with it on the pair and the photo
    (``before_sha256``) and on every other identity field both sides carry; a pair may be
    compiled once. kinds (``parse_kinds``) keeps only visits whose role or role/style is listed;
    the others are left out of the run and counted, never dropped silently. RL has one visit per
    pair: the entry used is the generation's first (production_visits.py writes one per folder).

    Returns {'entries': per record its visit entry or None when left out, 'eligible': the record
    indices of the run in record order, 'by_pair', 'pairs', 'left_out', 'coverage', 'config'}.
    """
    if generation['config'].get('pool') != 'rl':
        raise ValueError('an RL visit generation is needed to bind an RL pool, found pool %r'
                         % (generation['config'].get('pool'),))
    pairs, visits = generation['pairs'], generation['visits']
    known = {kind_of(entries[0]) for entries in visits.values()}
    if kinds is not None:
        unmatched = [k for k in kinds if k not in known and k not in {kind.split('/')[0] for kind in known}]
        if unmatched:
            raise ValueError('--visit-kinds %s match no visit; the visit files hold %s'
                             % (', '.join(unmatched), ', '.join(sorted(known))))
    entries, eligible, by_pair, left_out, owner = [], [], {}, set(), {}
    eligible_kinds, left_kinds, checked = {}, {}, None
    for index, row in enumerate(rows):
        pid = row.get('pair_id')
        if pid not in pairs:
            raise ValueError('record %d holds pair %r, which has no accepted visit' % (index, pid))
        bad = conflicts(row, pairs[pid], ('pair_id', 'before_sha256'))
        if bad:
            raise ValueError('record %d: %s differ between the manifest row and its visit for %r'
                             % (index, ', '.join(bad), pid))
        if pid in owner:
            raise ValueError('pair %r is compiled twice (records %d and %d)' % (pid, owner[pid], index))
        owner[pid] = index
        shared = {k for k in RL_IDENTITY if k in row and k in pairs[pid]}
        checked = shared if checked is None else checked & shared
        entry = visits[pid][0]
        kind = kind_of(entry)
        if kinds is None or kind in kinds or entry.get('role') in kinds:
            entries.append(entry)
            eligible.append(index)
            by_pair[pid] = entry
            eligible_kinds[kind] = eligible_kinds.get(kind, 0) + 1
        else:
            entries.append(None)
            left_out.add(pid)
            left_kinds[kind] = left_kinds.get(kind, 0) + 1
    if not eligible:
        raise ValueError('no record is left to visit')
    coverage = {'records': len(rows), 'accepted_pairs': len(pairs),
                'accepted_pairs_without_record': len(pairs) - len(owner), 'eligible': len(eligible),
                'left_out': len(left_out), 'left_out_by_kind': left_kinds, 'eligible_by_kind': eligible_kinds,
                'kinds': None if kinds is None else list(kinds),
                'identity_fields_checked': sorted(checked or ())}
    config = {**generation['config'], 'kinds': None if kinds is None else list(kinds), 'eligible': len(eligible)}
    return {'entries': entries, 'eligible': eligible, 'by_pair': by_pair, 'pairs': pairs, 'left_out': left_out,
            'coverage': coverage, 'config': config}


def request_map(generation, pair_ids, *, visit=1):
    """{pair_id: request text} of one visit number for the given pairs: the requests of fixed
    record sets (RL's replay and probe edits are SFT pairs; ``rl_train --fixed-requests``)."""
    out = {}
    numbers = generation['config']['passes']
    if visit not in numbers:
        raise ValueError('visit %d is not in this generation (%s)' % (visit, numbers))
    for pid in pair_ids:
        if pid not in generation['visits']:
            raise ValueError('no accepted visit for pair %r' % (pid,))
        out[pid] = generation['visits'][pid][numbers.index(visit)]['request']
    return out


def read_index(records):
    """file name -> index row of RECORD_INDEX.jsonl (a later row for a file wins)."""
    path = Path(records) / INDEX_NAME
    if not path.exists():
        raise ValueError('%s is missing: --request-visits needs records captured with source identity '
                         '(training.fast.cpu_capture writes it); recapture these originals' % path)
    rows = {}
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            rows[row['file']] = row
    return rows


def check_records(files, index, visits, *, verify=8):
    """Up-front binding of every record file to an accepted visit; returns coverage counts."""
    owner = {}
    for path in files:
        row = index.get(Path(path).name)
        if row is None:
            raise ValueError('%s has no %s row; it was not captured with source identity' % (path, INDEX_NAME))
        identity = row['identity']
        pid = identity['pair_id']
        if pid not in visits['pairs']:
            raise ValueError('%s holds pair %r, which has no accepted visit' % (path, pid))
        bad = conflicts(identity, visits['pairs'][pid])
        if bad:
            raise ValueError('%s: %s differ between the record and its visit for %r' % (path, ', '.join(bad), pid))
        if pid in owner:
            raise ValueError('pair %r is compiled twice (%s and %s)' % (pid, owner[pid], Path(path).name))
        owner[pid] = Path(path).name
    for path in files[:verify]:
        stored = pickle.loads(Path(path).read_bytes()).get('source_identity')
        if stored != index[Path(path).name]['identity']:
            raise ValueError('%s: embedded source_identity differs from %s' % (path, INDEX_NAME))
    return {'records': len(files), 'accepted_pairs': len(visits['pairs']),
            'accepted_pairs_without_record': len(visits['pairs']) - len(owner)}


def lookup(mix, record, pass_number):
    """The visit for a loaded record on a 1-based pass, after its identity check."""
    pid = record['pair_id']
    identity = mix['pairs'].get(pid)
    if identity is None:
        raise ValueError('no accepted visit for pair %r' % pid)
    bad = conflicts(record.get('source_identity'), identity)
    if bad:
        raise ValueError('record for %r disagrees with its visit on %s' % (pid, ', '.join(bad)))
    entries = mix['visits'][pid]
    if not 1 <= pass_number <= len(entries):
        raise ValueError('pass %d is outside the %d visit files' % (pass_number, len(entries)))
    return entries[pass_number - 1]


def build_manifest(visits_dir, pairs_path, native_path, out, *, sources=None):
    """Capture manifest of accepted SFT pairs: native rows unchanged plus a release block.

    Joins each accepted pair by exact pair_id to the frozen production pair
    (pool sft, split train) and to the unchanged native row, requiring equal
    identity on every shared field and recomputing the human program digest.
    """
    visits = load_visits(visits_dir)
    wanted = visits['pairs']
    frozen = {}
    for lineno, row in _rows(pairs_path):
        if row['pair_id'] in wanted:
            where = '%s:%d' % (pairs_path, lineno)
            if row.get('pool') != 'sft' or row.get('split') != 'train':
                raise ValueError('%s: frozen pair is not an SFT train pair' % where)
            bad = conflicts({k: row[k] for k in IDENTITY if k in row}, wanted[row['pair_id']])
            if bad:
                raise ValueError('%s: %s differ from the visits' % (where, ', '.join(bad)))
            frozen[row['pair_id']] = {k: row[k] for k in IDENTITY if k in row}
    if len(frozen) != len(wanted):
        raise ValueError('%d accepted pairs are missing from %s' % (len(wanted) - len(frozen), pairs_path))
    release = {'schema': 'luna-sft-release/1', 'pool': 'sft', 'label_outcome': 'accepted',
               'writer_policy': visits['config']['base_writer_policy'],
               'visits_mix_sha256': visits['config']['mix_sha256'], 'fixture': visits['config']['fixture']}
    written = 0
    tmp = Path(out).with_suffix('.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8') as handle:
        for lineno, row in _rows(native_path):
            pid = row.get('pair_id')
            if pid not in frozen:
                continue
            where = '%s:%d' % (native_path, lineno)
            if row.get('split') != 'train':
                raise ValueError('%s: native row is not split=train' % where)
            identity = record_identity(row)
            bad = conflicts(identity, frozen[pid])
            if bad or set(frozen[pid]) - set(identity):
                raise ValueError('%s: %s differ from the frozen pair' % (where, ', '.join(bad) or 'fields'))
            if program_sha256(row['original_program']['calls']) != identity['original_program_sha256']:
                raise ValueError('%s: original_program.calls do not hash to program_sha256' % where)
            if row['r2']['before_jpg']['sha256'] != identity['before_sha256']:
                raise ValueError('%s: r2.before_jpg is not the before image' % where)
            if sources is not None:
                image = Path(sources) / (identity['before_sha256'] + '.jpg')
                if file_sha256(image) != identity['before_sha256']:
                    raise ValueError('%s: %s does not hash to before_sha256' % (where, image))
            frozen.pop(pid)
            handle.write(json.dumps({**row, 'release': release}, ensure_ascii=False) + '\n')
            written += 1
    if frozen:
        tmp.unlink()
        raise ValueError('%d accepted pairs are missing from %s, e.g. %s' % (len(frozen), native_path,
                                                                          sorted(frozen)[:3]))
    tmp.replace(out)
    return {'manifest': str(out), 'rows': written, 'visits': visits['config']}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    m = sub.add_parser('manifest', help='native capture manifest of the accepted SFT pairs')
    m.add_argument('--visits', type=Path, required=True)
    m.add_argument('--pairs', type=Path, required=True, help='frozen editor-production-pairs.jsonl.gz')
    m.add_argument('--native', type=Path, required=True, help='native sft_train.jsonl.gz')
    m.add_argument('--sources', type=Path, default=None, help='optional <before_sha256>.jpg folder to hash')
    m.add_argument('--out', type=Path, required=True)
    v = sub.add_parser('validation', help='held-out visit generation: visit k is slot k of every validation pair')
    v.add_argument('--labels', type=Path, nargs='+', required=True, help='editor-labels.jsonl.gz shard files')
    v.add_argument('--out', type=Path, required=True)
    r = sub.add_parser('requests', help='{pair_id: request} of one visit for the records of a folder '
                                        '(rl_train --fixed-requests: replay and probe edits)')
    r.add_argument('--visits', type=Path, required=True, help='SFT visit generation')
    r.add_argument('--split', default='train', choices=('train', 'validation'))
    r.add_argument('--visit', type=int, required=True, help='which visit number\'s request each pair gets')
    r.add_argument('--records', type=Path, nargs='+', required=True, help='compiled record folders')
    r.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.command == 'validation':
        print(json.dumps(build_validation_visits(args.labels, args.out), indent=1))
        return
    if args.command == 'requests':
        pair_ids = [pickle.loads(path.read_bytes())['pair_id'] for folder in args.records
                    for path in sorted(folder.glob('[0-9]*.pkl'))]
        mapping = request_map(load_visits(args.visits, split=args.split), pair_ids, visit=args.visit)
        args.out.write_text(json.dumps(mapping, ensure_ascii=False, indent=1, sort_keys=True))
        print(json.dumps({'out': str(args.out), 'pairs': len(mapping), 'visit': args.visit, 'split': args.split}))
        return
    print(json.dumps(build_manifest(args.visits, args.pairs, args.native, args.out, sources=args.sources),
                     indent=1))


if __name__ == '__main__':
    main()
