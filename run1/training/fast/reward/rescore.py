"""Re-score a reward log under a different settings file, without recomputing anything.

A reward log has one JSON line per result, written by ``RewardScorer.log_line``:
the raw parts (distances, measured checks, judge grade, Cwupid scores, the
label) and what one settings file made of them. This tool reads the raw parts
and scores them again. No image is opened and no model is run.

    python -m training.fast.reward.rescore --log results.jsonl --settings other_settings.json \
        --mode full --out rescored.jsonl

Log files may be plain or gzip (``.gz``).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from .formula import FULL, MODES, score_parts
from .parts import log_record, parts_from_record
from .settings import Settings


def _open(path: str | Path, mode: str):
    path = Path(path)
    return gzip.open(path, mode + 't', encoding='utf-8') if path.suffix == '.gz' else path.open(mode, encoding='utf-8')


def read_log(path: str | Path) -> Iterator[dict]:
    with _open(path, 'r') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_log(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with _open(path, 'w') as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
            count += 1
    return count


def rescore_records(records: Iterable[Mapping[str, Any]], settings: Settings, mode: str = FULL) -> Iterator[dict]:
    """Each log line scored again from its raw parts. The earlier score is kept under 'scored_before'."""
    for record in records:
        parts = parts_from_record(record)
        again = log_record(parts, score_parts(parts, settings, mode))
        again['scored_before'] = record.get('scored')
        yield again


def summary(records: Sequence[Mapping[str, Any]]) -> dict:
    """How the scores moved: counts and means before and after."""
    after = [record['scored']['U'] for record in records]
    paired = [(record['scored_before']['U'], record['scored']['U']) for record in records
              if record.get('scored_before')]
    changed = sum(1 for before, now in paired if not math.isclose(before, now))
    return {'results': len(records),
            'mean_U': math.fsum(after) / len(after) if after else None,
            'mean_U_before': math.fsum(before for before, _ in paired) / len(paired) if paired else None,
            'changed': changed,
            'unresolved_results': sum(1 for record in records if record['scored']['unresolved'])}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Re-score a reward log under a different settings file.')
    parser.add_argument('--log', required=True, help='reward log (JSON lines, optionally .gz)')
    parser.add_argument('--settings', default=None, help='settings file to score with (default: the package\'s own)')
    parser.add_argument('--mode', choices=MODES, default=FULL)
    parser.add_argument('--out', default=None, help='where to write the re-scored log (default: summary only)')
    args = parser.parse_args(argv)
    settings = Settings.load(args.settings)
    records = list(rescore_records(read_log(args.log), settings, args.mode))
    if args.out:
        write_log(args.out, records)
    report = dict(summary(records), settings=settings.source, settings_sha256=settings.sha256, mode=args.mode)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
