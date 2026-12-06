"""The pairs an RL pilot will visit, in order, so only those get records compiled.

Given the RL manifest, the RL visit file, a kinds filter, a shuffle seed and a number of
updates, this writes the first N updates of the visit order, 32 pairs each, as a small
self-contained folder for the box:

  PILOT/pairs.jsonl         one row per visit, in order: update, position, pair_id, photo, kind
  PILOT/manifest.jsonl.gz   those pairs' RL manifest rows, unchanged, in visit order
                            (rl_capture compile --manifest; rl_train --manifest)
  PILOT/visits/             mix.json + rl-<n>.jsonl.gz: those pairs' visit rows, unchanged, in
                            visit order (rl_train --request-visits)
  PILOT/photos.json         {before_sha256: {key, bytes}}: the distinct photos to fetch
                            (rl_capture links)
  PILOT/PLAN.json           every setting, the input files' hashes, the counts, how much the
                            updates repeat a photo, and how to run the trainer on it

THE ORDER is the trainer's own. The pool is the manifest's rows that have an accepted visit, in
manifest order (a row without one is counted and left out: the trainer refuses a record without
a visit). On that pool the tool calls what ``rl_train --request-visits --visit-kinds
--shuffle-seed --passes 1 --max-updates N`` calls (visits.bind_rows, rl.PassPlan), so the list
is exactly the first N updates that run would visit (test_rl_subset runs the trainer and
compares).

THE PILOT THEN RUNS ON THE SUBSET IN FILE ORDER: record i is row i of PILOT/manifest.jsonl.gz,
so update u visits rows 32u .. 32u+31. Pass ``--request-visits PILOT/visits --passes 1
--max-updates N`` and NOT ``--shuffle-seed``: the folder is already in visit order, and a seed
would shuffle these same pairs again into another order. rl_capture copies PLAN.json into the
records folder (VISIT_PLAN.json), and the trainer refuses --shuffle-seed on such a folder.

--no-repeat-photo (off by default). A plain shuffle leaves updates holding one photo twice
(28.5% of 32-pair updates on the SFT visit pairs). With this option a pair whose photo is
already in the update being filled is postponed to the next update, where it is offered first
(rl.no_repeat_updates). No update then holds a photo twice. What it does to the order: every
other pair keeps its place in the shuffled order and moves up to fill the gap; a postponed pair
runs one or more updates later; and because the first N updates then reach a little further
down the shuffled order, a few pairs differ from the plain list's (the postponed pairs of the
last update drop out, later pairs come in). This order is the tool's, not the trainer's: the
trainer has no such option, which is fine for a subset run in file order and not available for
a run on the whole pool.

  python -m training.fast.rl_subset --manifest inputs/rl_train.jsonl.gz --visits rl-1.jsonl.gz \\
      --visit-kinds specific,general/plain --shuffle-seed 20261125 --updates 100 --out PILOT

--visits takes a visit folder (mix.json + rl-<n>.jsonl.gz) or the bare rl-<n>.jsonl.gz file.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import tempfile
from pathlib import Path

from . import rl, visits as visits_module
from .requests import file_sha256

GROUPS = rl.GROUPS_PER_UPDATE      # 32 source/request groups per update (adopted design, allocation amendment)


def load_generation(path):
    """An RL visit generation from a folder, or from a bare ``rl-<n>.jsonl.gz`` (its mix.json is
    then made here from the file itself, so the pair count cannot be checked against one)."""
    path = Path(path)
    if path.is_dir():
        generation = visits_module.load_visits(path, pool='rl')
        number = generation['config']['passes'][0]
        return generation, path / ('rl-%d.jsonl.gz' % number), number, True
    match = re.fullmatch(r'rl-(\d+)\.jsonl\.gz', path.name)
    if match is None:
        raise ValueError('--visits takes a visit folder or a file named rl-<n>.jsonl.gz, found %s' % path.name)
    number = int(match.group(1))
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        count = sum(1 for _ in handle)
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / path.name).symlink_to(path.resolve())
        (Path(folder) / 'mix.json').write_text(json.dumps({'pool': 'rl', 'passes': [number],
                                                           'accepted_pairs': count}))
        generation = visits_module.load_visits(folder, pool='rl')
    return generation, path, number, False


def plan_subset(rows, generation, *, kinds=None, shuffle_seed=None, updates, groups=GROUPS, no_repeat_photo=False):
    """(updates as lists of indices into ``pool``, pool, binding, dropped) for manifest rows.

    pool: the rows with an accepted visit, in manifest order. The plan over it is the trainer's
    (visits.bind_rows + rl.PassPlan); with no_repeat_photo the same shuffled order is cut by
    rl.no_repeat_updates. Every update must be full: the pool has to hold enough pairs."""
    pool = [row for row in rows if row['pair_id'] in generation['pairs']]
    dropped = len(rows) - len(pool)
    if not pool:
        raise ValueError('no manifest row has an accepted visit')
    binding = visits_module.bind_rows(pool, generation, kinds=kinds)
    if no_repeat_photo:
        order = rl.visit_order(binding['eligible'], 0, shuffle_seed)
        planned = rl.no_repeat_updates(order, [row['before_sha256'] for row in pool], groups, updates=updates)
    else:
        plan = rl.PassPlan(len(pool), groups, 1, updates, shuffle_seed=shuffle_seed, members=binding['eligible'])
        planned = [plan.ids(u) for u in range(len(plan))]
    if len(planned) < updates or any(len(ids) != groups for ids in planned):
        raise ValueError('%d full updates of %d pairs were asked for; the %d eligible pairs give %d'
                         % (updates, groups, len(binding['eligible']), sum(len(ids) == groups for ids in planned)))
    return planned, pool, binding, dropped


def _manifest_rows(path):
    """(reduced rows, raw lines) of an RL manifest: the identity fields and the photo's object."""
    rows, raw = [], []
    with gzip.open(path, 'rb') as handle:
        for line in handle:
            row = json.loads(line)
            obj = row['r2']['before_jpg']
            if obj['sha256'] != row['before_sha256']:
                raise ValueError('row %r: r2.before_jpg is not the before image' % row['pair_id'])
            kept = {k: row[k] for k in ('pair_id', 'family_id', 'before_sha256', 'final_sha256',
                                        'source_record_sha256') if row.get(k) is not None}
            kept['photo'] = {'key': obj['key'], 'bytes': obj['bytes'], 'bucket': row['r2'].get('bucket')}
            rows.append(kept)
            raw.append(line if line.endswith(b'\n') else line + b'\n')
    return rows, raw


def write_subset(manifest, visits, out, *, kinds=None, shuffle_seed=None, updates, groups=GROUPS,
                 no_repeat_photo=False):
    """Write the PILOT folder (see the module docstring); returns PLAN.json's content."""
    out = Path(out)
    if out.exists():
        raise ValueError('%s exists; write a subset to a new folder' % out)
    generation, visit_file, number, had_mix = load_generation(visits)
    rows, raw = _manifest_rows(manifest)
    line_of = {row['pair_id']: i for i, row in enumerate(rows)}
    if len(line_of) != len(rows):
        raise ValueError('%s holds a pair twice' % manifest)
    kinds = visits_module.parse_kinds(kinds)
    planned, pool, binding, dropped = plan_subset(rows, generation, kinds=kinds, shuffle_seed=shuffle_seed,
                                                  updates=updates, groups=groups, no_repeat_photo=no_repeat_photo)
    chosen = [pool[i] for ids in planned for i in ids]
    wanted = {row['pair_id'] for row in chosen}
    if len(wanted) != len(chosen):
        raise ValueError('the plan visits a pair twice')
    visit_rows = {}
    with gzip.open(visit_file, 'rt', encoding='utf-8') as handle:
        for line in handle:
            pid = json.loads(line)['pair_id']
            if pid in wanted:
                visit_rows[pid] = line if line.endswith('\n') else line + '\n'
    tmp = out.with_name(out.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / 'visits').mkdir(parents=True)
    photos, pairs = {}, []
    with gzip.open(tmp / 'manifest.jsonl.gz', 'wb') as manifest_out, \
            gzip.open(tmp / 'visits' / ('rl-%d.jsonl.gz' % number), 'wt', encoding='utf-8') as visits_out, \
            open(tmp / 'pairs.jsonl', 'w', encoding='utf-8') as pairs_out:
        for position, row in enumerate(chosen):
            pid = row['pair_id']
            manifest_out.write(raw[line_of[pid]])
            visits_out.write(visit_rows[pid])
            photos[row['before_sha256']] = {'key': row['photo']['key'], 'bytes': row['photo']['bytes']}
            entry = {'update': position // groups, 'position': position % groups, 'record': position, 'pair_id': pid,
                     'before_sha256': row['before_sha256'], 'kind': visits_module.kind_of(binding['by_pair'][pid]),
                     'manifest_line': line_of[pid] + 1}
            pairs.append(entry)
            pairs_out.write(json.dumps(entry) + '\n')
    buckets = {row['photo']['bucket'] for row in chosen}
    (tmp / 'photos.json').write_text(json.dumps(photos))
    kind_counts = {}
    for entry in pairs:
        kind_counts[entry['kind']] = kind_counts.get(entry['kind'], 0) + 1
    subset_plan = rl.PassPlan(len(chosen), groups, 1, updates)             # the subset in file order
    plan = {
        'schema': 'rl-pilot-subset/1', 'pairs': len(chosen), 'updates': updates, 'groups': groups,
        'visit_kinds': None if kinds is None else list(kinds), 'shuffle_seed': shuffle_seed,
        'no_repeat_photo': bool(no_repeat_photo), 'visit_number': number,
        'order': ('the first %d updates of rl_train --request-visits --visit-kinds --shuffle-seed %s on the pool'
                  % (updates, shuffle_seed)) if not no_repeat_photo else
                 ('the same shuffled order with a pair postponed to the next update while its photo is already '
                  'in the update being filled (rl.no_repeat_updates); not an order the trainer can make itself'),
        'run': 'file order: rl_train --records RECORDS --manifest manifest.jsonl.gz --request-visits visits '
               '--passes 1 --max-updates %d, WITHOUT --shuffle-seed' % updates,
        'pool': {'manifest_rows': len(rows), 'rows_without_an_accepted_visit': dropped, 'rows_with_a_visit': len(pool),
                 'eligible': binding['coverage']['eligible'], 'left_out_by_kind': binding['coverage']['left_out_by_kind'],
                 'identity_fields_checked': binding['coverage']['identity_fields_checked']},
        'kinds_in_the_subset': dict(sorted(kind_counts.items())),
        'photos': {'distinct': len(photos), 'bytes': sum(p['bytes'] for p in photos.values()),
                   'bucket': sorted(b for b in buckets if b)},
        'photo_repeats': rl.repeat_share(subset_plan, [row['before_sha256'] for row in chosen]),
        'first_pair': pairs[0]['pair_id'], 'last_pair': pairs[-1]['pair_id'],
        'inputs': {'manifest': str(manifest), 'manifest_sha256': file_sha256(manifest), 'visits': str(visit_file),
                   'visits_sha256': file_sha256(visit_file), 'visit_folder_had_mix_json': had_mix,
                   'visit_generation': generation['config'] if had_mix else None},
    }
    mix = {'pool': 'rl', 'passes': [number], 'accepted_pairs': len(chosen), 'split': 'train',
           'subset_of': {'visits_sha256': plan['inputs']['visits_sha256'], 'visit_kinds': plan['visit_kinds'],
                         'shuffle_seed': shuffle_seed, 'updates': updates, 'no_repeat_photo': bool(no_repeat_photo)},
           'seed': generation['config'].get('seed'), 'base_writer_policy': generation['config'].get('base_writer_policy')}
    (tmp / 'visits' / 'mix.json').write_text(json.dumps(mix, indent=1) + '\n')
    (tmp / 'PLAN.json').write_text(json.dumps(plan, indent=1) + '\n')
    tmp.replace(out)
    return plan


def write_pool(manifest, visits, out, *, kinds=None):
    """The whole pool for a full run: the manifest rows with an accepted visit (and, with kinds,
    only those kinds), unchanged, in manifest order, as PILOT-like folder: manifest.jsonl.gz,
    photos.json, POOL.json. No order is fixed: the full run passes --request-visits on the
    complete visit folder and its own --shuffle-seed (this folder has no VISIT_PLAN.json)."""
    out = Path(out)
    if out.exists():
        raise ValueError('%s exists; write the pool to a new folder' % out)
    generation, visit_file, number, had_mix = load_generation(visits)
    rows, raw = _manifest_rows(manifest)
    kinds = visits_module.parse_kinds(kinds)
    pool = [i for i, row in enumerate(rows) if row['pair_id'] in generation['pairs']]
    binding = visits_module.bind_rows([rows[i] for i in pool], generation, kinds=kinds)
    kept = [pool[k] for k in binding['eligible']]
    tmp = out.with_name(out.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    photos = {}
    with gzip.open(tmp / 'manifest.jsonl.gz', 'wb') as handle:
        for i in kept:
            handle.write(raw[i])
            photos[rows[i]['before_sha256']] = {'key': rows[i]['photo']['key'], 'bytes': rows[i]['photo']['bytes']}
    (tmp / 'photos.json').write_text(json.dumps(photos))
    summary = {'schema': 'rl-pool/1', 'pairs': len(kept), 'visit_kinds': None if kinds is None else list(kinds),
               'manifest_rows': len(rows), 'rows_without_an_accepted_visit': len(rows) - len(pool),
               'left_out_by_kind': binding['coverage']['left_out_by_kind'],
               'photos': {'distinct': len(photos), 'bytes': sum(p['bytes'] for p in photos.values())},
               'run': 'rl_train --records RECORDS --manifest manifest.jsonl.gz --request-visits <the complete visit '
                      'folder> --passes 1 --shuffle-seed SEED%s' % ('' if kinds is None else ' --visit-kinds ' + ','.join(kinds)),
               'inputs': {'manifest': str(manifest), 'manifest_sha256': file_sha256(manifest), 'visits': str(visit_file),
                          'visits_sha256': file_sha256(visit_file), 'visit_folder_had_mix_json': had_mix}}
    (tmp / 'POOL.json').write_text(json.dumps(summary, indent=1) + '\n')
    tmp.replace(out)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, required=True, help='RL manifest (rl_train.jsonl.gz or rl_validation.jsonl.gz)')
    ap.add_argument('--visits', type=Path, required=True, help='RL visit folder, or the bare rl-<n>.jsonl.gz')
    ap.add_argument('--visit-kinds', default=None, help='as rl_train --visit-kinds; the pilot: specific,general/plain')
    ap.add_argument('--shuffle-seed', type=int, default=None, help='as rl_train --shuffle-seed; default: file order')
    ap.add_argument('--updates', type=int, default=None, help='updates to plan, %d pairs each' % GROUPS)
    ap.add_argument('--whole-pool', action='store_true',
                    help='instead of a plan: every pair with an accepted visit, in manifest order (write_pool)')
    ap.add_argument('--groups', type=int, default=GROUPS, help='pairs per update (rl_train --groups)')
    ap.add_argument('--no-repeat-photo', action='store_true',
                    help='postpone a pair to the next update while its photo is already in the one being filled')
    ap.add_argument('--out', type=Path, required=True, help='new folder')
    args = ap.parse_args()
    if args.whole_pool:
        if args.updates is not None or args.shuffle_seed is not None or args.no_repeat_photo:
            ap.error('--whole-pool fixes no order: drop --updates, --shuffle-seed and --no-repeat-photo')
        print(json.dumps(write_pool(args.manifest, args.visits, args.out, kinds=args.visit_kinds), indent=1))
        return
    if args.updates is None:
        ap.error('--updates is required (or --whole-pool)')
    plan = write_subset(args.manifest, args.visits, args.out, kinds=args.visit_kinds, shuffle_seed=args.shuffle_seed,
                        updates=args.updates, groups=args.groups, no_repeat_photo=args.no_repeat_photo)
    print(json.dumps({k: plan[k] for k in ('pairs', 'updates', 'visit_kinds', 'shuffle_seed', 'no_repeat_photo',
                                           'pool', 'kinds_in_the_subset', 'photos', 'photo_repeats', 'run')}, indent=1))


if __name__ == '__main__':
    main()
