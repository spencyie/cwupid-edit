"""The stages of a whole-pool RL pass: which pairs and photos each stage of N updates visits.

The first full run (handoff of 26 Nov 2026, A3 settings 1 to 3) visits every RL pair once, in the seeded
shuffle with no photo twice in one update, in stages of 1,000 updates. The whole-pool records and finals
(126 blocks each, training/fast/WHOLE_POOL_PREP.md) fit on the box together; the photos (261 GB) do not,
and a shuffled stage draws its 32,000 pairs from every block. So a stage's photos are fetched by name,
and this tool says which they are.

The order is the trainer's own: the same calls ``rl_train --request-visits --passes 1 --shuffle-seed S
--no-repeat-photo 1`` makes (rl_train.manifest_rows, visits.load_visits, visits.bind_rows,
rl.NoRepeatPlan). test_rl_stage.py holds the two against each other.

    python -m training.fast.rl_stage plan --manifest POOL/manifest.jsonl.gz --visits VISITS \\
        --shuffle-seed 20261125 --stage-updates 1000 --out STAGES [--stages 1:3]

writes STAGES/STAGES.json (the pass and every stage: updates, pairs, distinct photos, bytes, request kinds)
and, for the stages asked for (default: all), STAGES/stage-NN.photos.json: {before_sha256: {key, bytes}},
what ``rl_capture links`` signs and ``fetch_many.py`` fetches. Standard library and this package only; no
image, no model.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path

from . import rl, visits as visits_module
from .requests import file_sha256

GROUPS = rl.GROUPS_PER_UPDATE
SCHEMA = 'rl-pass-stages/1'


def manifest_photos(manifest):
    """(the rows the trainer binds, {before_sha256: {key, bytes}}) of an RL pool manifest."""
    rows, photos = [], {}
    with gzip.open(manifest, 'rb') as handle:
        for line in handle:
            row = json.loads(line)
            obj = row['r2']['before_jpg']
            if obj['sha256'] != row['before_sha256']:
                raise ValueError('row %r: r2.before_jpg is not the before image' % row['pair_id'])
            # rl_train.manifest_rows(identity=True): the fields a record is bound to its visit on
            kept = {'pair_id': row['pair_id'], 'before_sha256': row['before_sha256']}
            kept.update({k: row[k] for k in ('family_id', 'final_sha256', 'source_record_sha256') if row.get(k) is not None})
            rows.append(kept)
            photos[row['before_sha256']] = {'key': obj['key'], 'bytes': obj['bytes']}
    return rows, photos


def pass_plan(rows, visit_dir, *, shuffle_seed, groups=GROUPS, kinds=None):
    """(plan, binding): the pass the trainer lays out for these manifest rows and this visit folder."""
    binding = visits_module.bind_rows(rows, visits_module.load_visits(visit_dir, pool='rl'),
                                      kinds=visits_module.parse_kinds(kinds))
    plan = rl.NoRepeatPlan(len(rows), groups, shuffle_seed=shuffle_seed, members=binding['eligible'],
                           photo_of=[row['before_sha256'] for row in rows])
    return plan, binding


def stage_ranges(updates, stage_updates):
    """[(stage number from 1, first update, one past the last)] covering ``updates`` updates."""
    if stage_updates <= 0:
        raise ValueError('positive stage size required')
    return [(k + 1, start, min(start + stage_updates, updates))
            for k, start in enumerate(range(0, updates, stage_updates))]


def stage_summary(rows, plan, binding, first, stop):
    """One stage: its pairs in visit order, its distinct photos and its request kinds."""
    indices = [i for u in range(first, stop) for i in plan.ids(u)]
    kinds = collections.Counter(visits_module.kind_of(binding['entries'][i]) for i in indices)
    photos = list(dict.fromkeys(rows[i]['before_sha256'] for i in indices))
    return indices, photos, dict(sorted(kinds.items()))


def write_plan(manifest, visit_dir, out, *, shuffle_seed, groups=GROUPS, stage_updates=1000, stages=None, kinds=None):
    """STAGES.json and the asked stages' photos.json files under ``out``. Returns the summary."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, photo_objects = manifest_photos(manifest)
    plan, binding = pass_plan(rows, visit_dir, shuffle_seed=shuffle_seed, groups=groups, kinds=kinds)
    ranges = stage_ranges(len(plan), stage_updates)
    wanted = set(range(1, len(ranges) + 1)) if stages is None else set(stages)
    unknown = sorted(wanted - {number for number, _, _ in ranges})
    if unknown:
        raise ValueError('the pass has %d stages; no stage %s' % (len(ranges), unknown))
    photo_of = [row['before_sha256'] for row in rows]
    listed, seen = [], set()
    for number, first, stop in ranges:
        indices, photos, by_kind = stage_summary(rows, plan, binding, first, stop)
        entry = {'stage': number, 'first_update': first, 'updates': stop - first, 'last_update': stop - 1,
                 'max_updates': stop, 'pairs': len(indices), 'photos': len(photos),
                 'photo_bytes': sum(photo_objects[sha]['bytes'] for sha in photos),
                 'photos_not_in_an_earlier_stage': len(set(photos) - seen),
                 'smallest_update': min(len(plan.ids(u)) for u in range(first, stop)), 'kinds': by_kind}
        seen.update(photos)
        if number in wanted:
            name = 'stage-%02d.photos.json' % number
            (out / name).write_text(json.dumps({sha: photo_objects[sha] for sha in photos}))
            entry['photos_file'] = name
        listed.append(entry)
    summary = {'schema': SCHEMA, 'pairs': len(plan.members), 'manifest_rows': len(rows),
               'updates_in_the_pass': len(plan), 'groups': groups, 'shuffle_seed': shuffle_seed, 'no_repeat_photo': True,
               'stage_updates': stage_updates, 'visit_kinds': None if kinds is None else list(visits_module.parse_kinds(kinds)),
               'photo_repeats': rl.repeat_share(plan, photo_of), 'stages': listed,
               'run': 'rl_train --manifest <this manifest> --request-visits <this visit folder> --passes 1 '
                      '--shuffle-seed %s --no-repeat-photo 1 --groups %d --max-updates <the stage\'s max_updates> '
                      '[--resume]' % (shuffle_seed, groups),
               'inputs': {'manifest': str(manifest), 'manifest_sha256': file_sha256(manifest), 'visits': str(visit_dir),
                          'visits_config': json.loads(json.dumps(binding['config'], default=str))}}
    (out / 'STAGES.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary


def _stages(text):
    first, _, last = text.partition(':')
    return range(int(first), int(last or first) + 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan', help='the stages of the pass and their photos')
    p.add_argument('--manifest', type=Path, required=True, help='the pool manifest (rl_subset --whole-pool)')
    p.add_argument('--visits', type=Path, required=True, help='the complete RL visit folder (mix.json + rl-<n>.jsonl.gz)')
    p.add_argument('--shuffle-seed', type=int, required=True)
    p.add_argument('--groups', type=int, default=GROUPS)
    p.add_argument('--stage-updates', type=int, default=1000)
    p.add_argument('--stages', type=_stages, default=None, help='A:B (from 1): write only these stages\' photos files')
    p.add_argument('--visit-kinds', default=None)
    p.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    summary = write_plan(a.manifest, a.visits, a.out, shuffle_seed=a.shuffle_seed, groups=a.groups,
                         stage_updates=a.stage_updates, stages=a.stages, kinds=a.visit_kinds)
    print(json.dumps({k: summary[k] for k in ('pairs', 'updates_in_the_pass', 'groups', 'shuffle_seed', 'stage_updates',
                                              'photo_repeats')} |
                     {'stages': [{k: s[k] for k in ('stage', 'first_update', 'max_updates', 'pairs', 'photos',
                                                    'photo_bytes', 'smallest_update')} for s in summary['stages']]}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
