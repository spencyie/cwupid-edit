"""The reward check of proposal section 4.2 on real files: measure every candidate, then report.

Register item ``reward.check_before_update`` (DECIDED, 25 Nov 2026). This tool
measures each candidate result of each pair the way the reward will (distances
to the Lightroom final; measured checks with the code the labels were measured
with, ``facts.py``), adds the judge grades and Cwupid scores it is given, writes
one reward-log line per candidate, and prints the table of ``reward_check.py``.
It renders nothing and runs no model.

    python -m training.fast.reward.check_files --root DIR [--settings s.json] [--overrides o.json]
        [--mode full|similarity_only] [--log DIR/check_log.jsonl.gz] [--json DIR/check_report.json]

The folder:

    DIR/pairs.jsonl[.gz]       one line per pair and request (labels.PAIR_ROW_FIELDS):
                               {"pair_id", "before_sha256", "final_sha256", "edit_facts": [...],
                                "notes": [...] (optional), "visit": {...}, "measured_whole": {...} (optional),
                                "results": "<folder name under results/>" (optional; default: the pair_id
                                with every ":" replaced by "__")}
    DIR/sources/<before_sha256>.jpg     the stored untouched photo
    DIR/finals/<final_sha256>.jpg       the stored Lightroom final
    DIR/results/<folder>/<candidate>.png    8-bit RGB, our renderer's output as rendered (its pixel values are
                                            in the source photo's encoding), normally 512 on the long edge;
                                            .jpg is read the same way (lossy: adds compression noise)
                         <candidate>.npy    or float32 height x width x 3, values 0..1, as rendered
                         <candidate>.invalid    an empty file: that edit was invalid or stopped (it scores 0)
                         scores.json        optional: {"<candidate>": {"judge_grade": 4.2,
                                            "quality": {"aesthetic_appeal": 0.31, "para_look": 0.12}},
                                            "untouched": {"quality": {...}}}

Candidates: do_nothing, own_edit, most_likely, draw_<k> for any k, own_quarter, own_half,
most_likely_quarter, most_likely_half, own_overdone. When do_nothing has no file the untouched photo is
used; when own_edit has no file the Lightroom final itself is used, measured exactly as on 12 Nov
(``measure_final_box.measure_files``). Every image is measured in its own colour space.

Blends. When own_quarter, own_half or own_overdone has no file, the tool makes it as a blend in CIELAB
from the untouched photo toward the person's edit (the supplied own_edit render, else the Lightroom
final) at 0.25, 0.5 and 1.5; when most_likely_quarter or most_likely_half has no file and most_likely
has one, a blend toward the most likely edit at 0.25 and 0.5. Both images are brought to sRGB by their
own profile at the untouched photo's working size (512 on the long edge), L, a and b are interpolated
(or extrapolated, then clipped to sRGB), and the blend is measured as an sRGB image. Each is marked
``blend`` in the log, counted as a blend in the report, and written to ``results/<folder>/blends/`` so
the judge and Cwupid can score it; their scores go in scores.json under the candidate's name like any
other. ``--no-blends`` turns them off.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from .facts import FactMeter, space_of
from .formula import FULL, MODES, score_parts
from .labels import checked_changes, label_from_pair_row
from .adapters import blend_lab
from .parts import (DO_NOTHING, DRAW, MOST_LIKELY, MOST_LIKELY_HALF, MOST_LIKELY_QUARTER, OWN_EDIT, OWN_HALF,
                    OWN_OVERDONE, OWN_QUARTER, RewardParts, log_record)
from .pool_reward import (build_metrics, file_profile, fit_to, load_settings, missing_packages, read_pixels,
                          requested_metrics, to_srgb)
from .reward_check import format_report, reward_check
from .settings import METRICS

NAMED = (DO_NOTHING, OWN_EDIT, MOST_LIKELY, OWN_QUARTER, OWN_HALF, MOST_LIKELY_QUARTER, MOST_LIKELY_HALF, OWN_OVERDONE)
# Candidates the tool makes when no render is supplied: (what the blend goes toward, how far). The reward check of
# proposal section 4.2 asks for a quarter and a half of the edits, and the coordinating session (26 Nov) for the
# person's edit at 1.5 times. A supplied render always wins.
BLENDS = {OWN_QUARTER: ('own', 0.25), OWN_HALF: ('own', 0.5), OWN_OVERDONE: ('own', 1.5),
          MOST_LIKELY_QUARTER: (MOST_LIKELY, 0.25), MOST_LIKELY_HALF: (MOST_LIKELY, 0.5)}
BLEND_SPACE = 'CIELAB (D65), each image first brought to sRGB by its own embedded profile; clipped to sRGB'
BLEND_FOLDER = 'blends'           # under each results folder: the blends as 8-bit sRGB PNGs, for model scoring
SUFFIXES = ('.png', '.jpg', '.npy', '.invalid')
UNTOUCHED = 'untouched'


def read_pairs(root: Path) -> Iterator[dict]:
    for name in ('pairs.jsonl.gz', 'pairs.jsonl'):
        path = root / name
        if path.exists():
            opener = gzip.open if name.endswith('.gz') else open
            with opener(path, 'rt', encoding='utf-8') as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)
            return
    raise FileNotFoundError('%s has no pairs.jsonl or pairs.jsonl.gz' % root)


def results_folder(root: Path, row: Mapping[str, Any]) -> Path:
    return root / 'results' / (row.get('results') or row['pair_id'].replace(':', '__'))


def candidate_files(folder: Path) -> dict:
    """{candidate name: path} for every candidate file in a results folder."""
    found = {}
    for path in sorted(folder.glob('*')) if folder.is_dir() else ():
        if path.suffix not in SUFFIXES:
            continue
        name = path.stem
        if name not in NAMED and not (name.startswith('draw_') and name[5:].isdigit()):
            raise ValueError('%s: unknown candidate %r (expected %s or draw_<k>)' % (folder, name, ', '.join(NAMED)))
        if name in found:
            raise ValueError('%s has two files for candidate %r' % (folder, name))
        found[name] = path
    return found


def _image(path: Path):
    import numpy as np
    if path.suffix == '.npy':
        return np.clip(np.asarray(np.load(path), np.float32), 0, 1)
    return read_pixels(path)[0]


class Measurer:
    """Measures candidates of one pair: distances to the final, measured checks, whole-picture change."""

    def __init__(self, settings, metrics=None):
        self.settings = settings
        self.requested = requested_metrics(settings)
        absent = missing_packages(self.requested)
        if absent:
            raise RuntimeError('the settings ask for %s, not installed here (%s); give them weight 0 in an overrides '
                               'file to check on CIEDE2000 alone' % (', '.join(sorted(absent)), absent))
        self.metrics = metrics if metrics is not None else build_metrics(self.requested)
        self.meter = FactMeter()

    def distances(self, image, reference) -> dict:
        return {metric: (float(self.metrics[metric](image, reference)) if metric in self.metrics else None)
                for metric in METRICS}

    def pair(self, root: Path, row: Mapping[str, Any]) -> dict:
        """What is fixed for the pair: both stored photos decoded, their profiles, the 12 Nov measurement."""
        source = root / 'sources' / (row['before_sha256'] + '.jpg')
        final = root / 'finals' / (row['final_sha256'] + '.jpg')
        for path in (source, final):
            if not path.exists():
                raise FileNotFoundError(path)
        record = self.meter.measure_files(source.read_bytes(), final.read_bytes())
        return {'source': read_pixels(source)[0], 'final': read_pixels(final)[0],
                'source_profile': file_profile(source), 'final_profile': file_profile(final), 'record': record}

    def candidate(self, pair: Mapping[str, Any], image, profile: Optional[str], label) -> dict:
        """The raw parts of one candidate image (pixel values in ``profile``'s encoding)."""
        shape = image.shape[:2]
        before = self.meter.shrink_to(pair['source'], shape)
        final = self.meter.shrink_to(pair['final'], shape)
        image_srgb = to_srgb(image, profile)
        final_srgb = to_srgb(final, pair['final_profile'])
        measurement = self.meter.measure(before, image, space_of(pair['source_profile']), space_of(profile))
        return {'distances': self.distances(image_srgb, final_srgb),
                'untouched_distances': self.distances(to_srgb(before, pair['source_profile']), final_srgb),
                'measurements': self.meter.values(measurement, checked_changes(label, self.settings)),
                'whole_change': self.meter.whole_change(measurement), 'shape': [int(v) for v in shape]}

    def own_final(self, pair: Mapping[str, Any], label) -> dict:
        """The Lightroom final as a candidate, measured exactly as the labels were (measure_files)."""
        record = pair['record']
        if not record.get('ok'):
            raise ValueError('the final could not be measured as on 12 Nov: %s' % (record.get('error')
                                                                                  or 'geometry changed'))
        main = record['main']
        shape = main['shape']
        before = self.meter.shrink_to(pair['source'], shape)
        final = self.meter.shrink_to(pair['final'], shape)
        final_srgb = to_srgb(final, pair['final_profile'])
        return {'distances': self.distances(final_srgb, final_srgb),
                'untouched_distances': self.distances(to_srgb(before, pair['source_profile']), final_srgb),
                'measurements': self.meter.values(main, checked_changes(label, self.settings)),
                'whole_change': self.meter.whole_change(main), 'shape': [int(v) for v in shape]}


def _quality(entry: Optional[Mapping[str, Any]]):
    return None if not entry else entry.get('quality')


def _write_png(path: Path, srgb) -> None:
    import numpy as np
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.round(np.asarray(srgb) * 255), 0, 255).astype(np.uint8)).save(path)


def blends(measurer: Measurer, pair: Mapping[str, Any], files: Mapping[str, Path], frame) -> dict:
    """{candidate: (sRGB image, description)} for every blend candidate that has no supplied file."""
    from .pool_reward import to_srgb
    shrink = measurer.meter.shrink_to
    start = to_srgb(shrink(pair['source'], frame), pair['source_profile'])
    targets = {}
    own_file = files.get(OWN_EDIT)
    if own_file is None:
        targets['own'] = (to_srgb(shrink(pair['final'], frame), pair['final_profile']), 'the Lightroom final')
    elif own_file.suffix != '.invalid':
        targets['own'] = (to_srgb(shrink(_image(own_file), frame), pair['source_profile']),
                          'the supplied own_edit render')
    likely = files.get(MOST_LIKELY)
    if likely is not None and likely.suffix != '.invalid':
        targets[MOST_LIKELY] = (to_srgb(shrink(_image(likely), frame), pair['source_profile']), 'the most likely edit')
    out = {}
    for name, (toward, factor) in BLENDS.items():
        if name in files or toward not in targets:
            continue
        end, described = targets[toward]
        out[name] = (blend_lab(start, end, factor), {'toward': described, 'factor': factor, 'space': BLEND_SPACE})
    return out


def measure_root(root: str | Path, settings, *, metrics=None, make_blends: bool = True) -> Iterator[RewardParts]:
    """The raw parts of every candidate under ``root``, one RewardParts each."""
    root = Path(root)
    measurer = Measurer(settings, metrics)
    for row in read_pairs(root):
        label = label_from_pair_row(row)
        folder = results_folder(root, row)
        files = candidate_files(folder)
        scores = json.loads((folder / 'scores.json').read_text()) if (folder / 'scores.json').exists() else {}
        pair = measurer.pair(root, row)
        untouched_quality = _quality(scores.get(UNTOUCHED))
        gap = None
        if row.get('measured_whole') and pair['record'].get('ok'):
            whole = pair['record']['main'].get('whole') or {}
            gaps = [abs(whole[k] - v) for k, v in row['measured_whole'].items() if whole.get(k) is not None and v is not None]
            gap = max(gaps) if gaps else None
        frame = pair['record']['main']['shape'] if pair['record'].get('ok') else pair['source'].shape[:2]
        made = blends(measurer, pair, files, frame) if make_blends else {}
        names = sorted(set(files) | {DO_NOTHING, OWN_EDIT} | set(made))
        # The person's own change per fact, for checks.unstated_cap_rule: the supplied own_edit render (a pair
        # with edit settings) or else the Lightroom final measured as on 12 Nov.
        own_values = {}
        own_file = files.get(OWN_EDIT)
        if own_file is not None and own_file.suffix != '.invalid':
            own_values = measurer.candidate(pair, _image(own_file), pair['source_profile'], label)['measurements']
        elif own_file is None and pair['record'].get('ok'):
            own_values = measurer.own_final(pair, label)['measurements']
        for name in names:
            kind = DRAW if name.startswith('draw_') else name
            extra = {'candidate_file': files[name].name if name in files else None, 'results_folder': folder.name,
                     'label_measurement_gap': gap}
            path = files.get(name)
            if path is not None and path.suffix == '.invalid':
                yield RewardParts(label=label, status='invalid', candidate=kind, extra=extra)
                continue
            if path is not None:
                measured = measurer.candidate(pair, _image(path), pair['source_profile'], label)
            elif name in made:
                image, extra['blend'] = made[name]
                written = folder / BLEND_FOLDER / (name + '.png')
                _write_png(written, image)
                measured = measurer.candidate(pair, image, 'sRGB', label)
                extra['candidate_file'] = 'blend toward %s at %s (%s)' % (extra['blend']['toward'],
                                                                         extra['blend']['factor'],
                                                                         '/'.join(written.parts[-2:]))
            elif name == DO_NOTHING:
                image = measurer.meter.shrink_to(pair['source'], frame)
                measured = measurer.candidate(pair, image, pair['source_profile'], label)
                extra['candidate_file'] = 'the untouched photo'
            else:
                measured = measurer.own_final(pair, label)
                extra['candidate_file'] = 'the Lightroom final'
            entry = scores.get(name) or {}
            extra['shape'] = measured.pop('shape')
            yield RewardParts(label=label, status='valid', candidate=kind, distances=measured['distances'],
                              untouched_distances=measured['untouched_distances'],
                              measurements=measured['measurements'], own_measurements=own_values,
                              whole_change=measured['whole_change'],
                              judge_grade=entry.get('judge_grade'), quality_result=_quality(entry),
                              quality_untouched=untouched_quality, extra=extra)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='The reward check of proposal section 4.2 on a folder of results.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--settings', type=Path, default=None)
    parser.add_argument('--overrides', type=Path, default=None, help='JSON of setting name -> value (measured scales)')
    parser.add_argument('--mode', choices=MODES, default=FULL)
    parser.add_argument('--log', type=Path, default=None, help='default: <root>/check_log.jsonl.gz')
    parser.add_argument('--json', type=Path, default=None, help='default: <root>/check_report.json')
    parser.add_argument('--no-blends', action='store_true',
                        help='do not make CIELAB blends for shrunken or overdone candidates that have no render')
    args = parser.parse_args(argv)
    settings = load_settings(args.settings, args.overrides)
    parts = list(measure_root(args.root, settings, make_blends=not args.no_blends))
    log = args.log or args.root / 'check_log.jsonl.gz'
    with gzip.open(log, 'wt', encoding='utf-8') as handle:
        for item in parts:
            handle.write(json.dumps(log_record(item, score_parts(item, settings, args.mode)), sort_keys=True,
                                    allow_nan=False) + '\n')
    report = reward_check(parts, settings, args.mode)
    gaps = [p.extra.get('label_measurement_gap') for p in parts if p.candidate == OWN_EDIT]
    gaps = [g for g in gaps if g is not None]
    report['label_measurement_gap'] = {'pairs': len(gaps), 'max': max(gaps) if gaps else None}
    unresolved = {}
    for item in parts:
        for name in score_parts(item, settings, args.mode).unresolved:
            key = name.split(':')[0]
            unresolved[key] = unresolved.get(key, 0) + 1
    report['unresolved_parts'] = unresolved
    sources: dict = {}
    for item in parts:
        if item.candidate == DRAW:
            continue
        origin = ('blend' if item.extra.get('blend') else 'invalid' if item.status != 'valid'
                  else 'supplied' if (item.extra.get('candidate_file') or '').endswith(('.png', '.jpg', '.npy'))
                  else 'default')
        counts = sources.setdefault(item.candidate, {})
        counts[origin] = counts.get(origin, 0) + 1
    report['candidate_sources'] = sources
    missing_scores: dict = {}
    for item in parts:
        result = score_parts(item, settings, args.mode)
        for name in result.unresolved:
            if name in ('judge', 'quality'):
                key = '%s/%s' % (item.candidate, name)
                missing_scores[key] = missing_scores.get(key, 0) + 1
    report['missing_scores_by_candidate'] = missing_scores
    (args.json or args.root / 'check_report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(format_report(report))
    if gaps:
        print('largest gap between the 12 Nov measurement on the label and this one: %.4f (%d pairs)' % (max(gaps), len(gaps)))
    if unresolved:
        print('parts that were not measured or not given, by kind (candidates): %s' % json.dumps(unresolved, sort_keys=True))
    print('candidates by origin (supplied render, CIELAB blend made here, default, invalid): %s'
          % json.dumps(sources, sort_keys=True))
    if missing_scores:
        print('judge grades or Cwupid scores missing, by candidate: %s (blends are written to results/<folder>/%s/ '
              'for scoring)' % (json.dumps(missing_scores, sort_keys=True), BLEND_FOLDER))
    print('log: %s' % log)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
