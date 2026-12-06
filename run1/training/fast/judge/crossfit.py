"""Cross-fitting over the connected components of both training pools (DESIGN_V3 section 3).

Why it exists. In RL the judge scores our render of an RL-pool photo. If that photo, or another edit of its family,
was in the judge's training set, the judge can reward resemblance to a human edit it remembers (leak L2 of DESIGN.md,
amendment A4). The rule is: a judge may score a pair only if no pair of that pair's component was in its training.

What this file does, on manifests only (pair ids, family ids and file hashes; no photo is read):
  * component: pairs joined by `family_id` or by `before_sha256`, across every manifest given, are one component;
  * fold: a component is put in one of K folds by a hash of its smallest member key and a fixed salt, so the
    assignment needs no stored table and never changes when a manifest is re-read;
  * judge j trains on every fold except j and is the only judge allowed to score the pairs of fold j.
The validation manifests are passed too: they must share no component with any training manifest (checked, not
assumed), and they are never given a fold.

    python3 -m training.fast.judge.crossfit --sft-train A.jsonl.gz --rl-train B.jsonl.gz \
        --sft-validation C.jsonl.gz --rl-validation D.jsonl.gz --folds 2 --out CROSSFIT.json [--assignments FOLDS.jsonl.gz]
    ... the same manifests, then: --select rl_train --fold 1 --min-edits 2 --per-photo 8 --target 20000 --pairs-out PAIRS.txt
        writes the pair ids of a training or test set (DESIGN_V3 section 9): whole photos, at most --per-photo edits
        of each, in a hashed order, until --target pairs are reached.

Standard-library Python 3.9. Numbers and text only.
"""
import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict

SALT = 'cjudge-v3-crossfit-20261112'      # DESIGN_V3 3.2: fixed before any v3 example is built
TRAIN_POOLS = ('sft_train', 'rl_train')


def read_manifest(path):
    """[(pair_id, family_id, before_sha256, final_sha256, schema)] of one pool manifest."""
    rows = []
    with gzip.open(path, 'rt') as handle:
        for line in handle:
            row = json.loads(line)
            rows.append((row['pair_id'], row['family_id'], row['before_sha256'], row.get('final_sha256'), row.get('schema')))
    return rows


# RL rows whose final JPEG carries no colour profile (labeling session, FINAL_SHEETS_RL_20261112.md section 8):
# their colours cannot be read as the original's are, so they are not shown to the judge as finals.
NO_PROFILE_SCHEMA = 'prelabel-renderer-derived-rl-source/1'


def select(rows, folds_of_rows=None, *, fold=None, min_edits=1, per_photo=8, target=None, restrict=None,
           exclude_schema=(NO_PROFILE_SCHEMA,), salt=SALT):
    """Pair ids for a training or test set, deterministic in the manifest and the salt.

    Rows of the given fold (all rows when fold is None), without the excluded schemas and, when restrict is given,
    only pair ids in it. Photos with fewer than min_edits such rows are left out. Each photo gives at most
    per_photo edits (hashed order). Photos are taken whole, in a hashed order, until target pairs are reached."""
    by_photo = defaultdict(list)
    for index, row in enumerate(rows):
        if folds_of_rows is not None and fold is not None and folds_of_rows[index] != fold:
            continue
        if (len(row) > 4 and row[4] in exclude_schema) or (restrict is not None and row[0] not in restrict):
            continue
        by_photo[row[2]].append(row[0])
    key = lambda *parts: hashlib.sha256('|'.join((salt, 'select') + parts).encode()).digest()
    chosen, photos = [], 0
    for photo in sorted((p for p, members in by_photo.items() if len(members) >= min_edits), key=lambda p: key('photo', p)):
        if target is not None and len(chosen) >= target:
            break
        chosen += sorted(by_photo[photo], key=lambda pair: key('pair', pair))[:per_photo]
        photos += 1
    return chosen, {'pairs': len(chosen), 'photos': photos, 'photos_available': sum(len(m) >= min_edits for m in by_photo.values()),
                    'pairs_available': sum(min(len(m), per_photo) for m in by_photo.values() if len(m) >= min_edits),
                    'list_sha256': hashlib.sha256('\n'.join(chosen).encode()).hexdigest()}


def load_assignments(path):
    """{pair_id: fold} from the --assignments file."""
    out = {}
    with gzip.open(path, 'rt') as handle:
        for line in handle:
            row = json.loads(line)
            out[row['pair_id']] = row['fold']
    return out


def check_training_pairs(pair_ids, assignment, judge):
    """DESIGN_V3 3.5: every pair a judge trains on must have a fold, and not the fold that judge scores.
    Returns the count per fold; raises ValueError naming the first offenders otherwise."""
    counts, unknown, own = Counter(), [], []
    for pair in pair_ids:
        fold = assignment.get(pair)
        if fold is None:
            unknown.append(pair)
        elif fold == scoring_judge(judge):
            own.append(pair)
        else:
            counts[fold] += 1
    if unknown or own:
        raise ValueError('judge %d may not train on this file: %d pairs are in the fold it scores (first: %s), '
                         '%d pairs have no fold (first: %s)' % (judge, len(own), own[:2], len(unknown), unknown[:2]))
    return dict(counts)


def components(pools):
    """pools: {name: [(pair_id, family_id, before_sha256, ...)]} -> {name: [component key per row]}.
    The key is the smallest of the family and photo keys the component holds, so it does not depend on row order."""
    parent = {}

    def find(x):
        root = x
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for rows in pools.values():
        for row in rows:
            a, b = find('f:' + row[1]), find('p:' + row[2])
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {name: [find('p:' + row[2]) for row in rows] for name, rows in pools.items()}


def fold_of(component_key, folds, salt=SALT):
    digest = hashlib.sha256((salt + '|' + component_key).encode()).digest()
    return int.from_bytes(digest[:8], 'big') % folds


def assign(pools, folds, salt=SALT):
    """{pool: [fold per row]} for the training pools, and the component keys of every pool."""
    keys = components(pools)
    return {name: [fold_of(k, folds, salt) for k in keys[name]] for name in pools if name in TRAIN_POOLS}, keys


def scoring_judge(fold):
    """The one judge allowed to score a pair of this fold: the judge that was trained without it."""
    return fold


def training_folds(judge, folds):
    return [f for f in range(folds) if f != judge]


def verify(pools, fold, keys):
    """Every rule of DESIGN_V3 3.1 as a count that must be zero."""
    by_component = defaultdict(set)
    for name in fold:
        for k, f in zip(keys[name], fold[name]):
            by_component[k].add(f)
    train_keys = set(by_component)
    validation_keys = set()
    for name in pools:
        if name not in TRAIN_POOLS:
            validation_keys.update(keys[name])
    photo_folds, family_folds = defaultdict(set), defaultdict(set)
    for name in fold:
        for row, f in zip(pools[name], fold[name]):
            family_folds[row[1]].add(f)
            photo_folds[row[2]].add(f)
    return {'components_in_two_folds': sum(len(v) > 1 for v in by_component.values()),
            'original_photos_in_two_folds': sum(len(v) > 1 for v in photo_folds.values()),
            'families_in_two_folds': sum(len(v) > 1 for v in family_folds.values()),
            'components_shared_by_training_and_validation': len(train_keys & validation_keys)}


def siblings(rows):
    """How many edits each original photo carries in one pool (distinct finals where the manifest has them)."""
    finals = defaultdict(set)
    count = Counter()
    for row in rows:
        count[row[2]] += 1
        finals[row[2]].add(row[3] if row[3] else row[0])
    edits = Counter(min(len(v), 6) for v in finals.values())
    multi = {photo for photo, v in finals.items() if len(v) > 1}
    return {'original_photos': len(finals),
            'photos_by_distinct_edits': {('6+' if n == 6 else str(n)): edits[n] for n in sorted(edits)},
            'photos_with_two_or_more_edits': len(multi),
            'rows_on_those_photos': sum(count[p] for p in multi),
            'ordered_pairs_of_edits_of_one_photo': sum(len(v) * (len(v) - 1) for v in finals.values())}


def plan(pools, folds, salt=SALT):
    fold, keys = assign(pools, folds, salt)
    sizes = Counter()
    for name in fold:
        sizes.update(keys[name])
    ordered = sorted(sizes.values(), reverse=True)
    out = {'salt': salt, 'folds': folds, 'checks': verify(pools, fold, keys),
           'components': {'training_components': len(sizes), 'largest': ordered[:5],
                          'holding_one_pair': sum(v == 1 for v in ordered),
                          'pairs_in_components_of_more_than_100': sum(v for v in ordered if v > 100)},
           'pools': {name: {'rows': len(rows), **siblings(rows)} for name, rows in pools.items()},
           'by_fold': [], 'judges': []}
    for f in range(folds):
        cell = {'fold': f}
        for name in fold:
            mine = [i for i, x in enumerate(fold[name]) if x == f]
            cell[name] = {'rows': len(mine), 'original_photos': len({pools[name][i][2] for i in mine}),
                          'components': len({keys[name][i] for i in mine})}
        out['by_fold'].append(cell)
    for judge in range(folds):
        train = training_folds(judge, folds)
        cell = {'judge': judge, 'trains_on_folds': train, 'scores_fold': judge}
        for name in fold:
            cell[name + '_training_rows'] = sum(x in train for x in fold[name])
            cell[name + '_rows_it_may_score'] = sum(x == judge for x in fold[name])
        out['judges'].append(cell)
    return out, fold


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ('sft-train', 'rl-train', 'sft-validation', 'rl-validation'):
        ap.add_argument('--' + name, required=name.endswith('train'))
    ap.add_argument('--folds', type=int, nargs='+', default=[2])
    ap.add_argument('--out', required=True)
    ap.add_argument('--assignments', help='write pair_id, pool, component, fold for the first --folds value')
    ap.add_argument('--select', help='pool to select pairs from (a training pool uses --fold of the first --folds value)')
    ap.add_argument('--fold', type=int, default=None)
    ap.add_argument('--min-edits', type=int, default=1)
    ap.add_argument('--per-photo', type=int, default=8)
    ap.add_argument('--target', type=int, default=None)
    ap.add_argument('--restrict', help='file of pair ids: select only among these')
    ap.add_argument('--pairs-out')
    a = ap.parse_args(argv)
    pools = {name.replace('-', '_'): read_manifest(path) for name, path in
             (('sft-train', a.sft_train), ('rl-train', a.rl_train), ('sft-validation', a.sft_validation),
              ('rl-validation', a.rl_validation)) if path}
    result = {}
    for k in a.folds:
        result[str(k)], fold = plan(pools, k)
        if a.assignments and k == a.folds[0]:
            keys = components(pools)
            with gzip.open(a.assignments, 'wt') as handle:
                for name in fold:
                    for row, key, f in zip(pools[name], keys[name], fold[name]):
                        handle.write(json.dumps({'pair_id': row[0], 'pool': name, 'component': key, 'fold': f}) + '\n')
    with open(a.out, 'w') as handle:
        json.dump(result, handle, indent=1)
    if a.select:
        fold, _ = assign(pools, a.folds[0])
        restrict = {line.strip() for line in open(a.restrict) if line.strip()} if a.restrict else None
        chosen, counts = select(pools[a.select], fold.get(a.select), fold=a.fold if a.select in fold else None,
                                min_edits=a.min_edits, per_photo=a.per_photo, target=a.target, restrict=restrict)
        if a.pairs_out:
            with open(a.pairs_out, 'w') as handle:
                handle.write('\n'.join(chosen) + '\n')
        print(json.dumps(dict(counts, pool=a.select, fold=a.fold, min_edits=a.min_edits, per_photo=a.per_photo, target=a.target)))
        return
    print(json.dumps({k: {'checks': v['checks'], 'by_fold': v['by_fold']} for k, v in result.items()}))


if __name__ == '__main__':
    main()
