"""Bounded full-denominator parsed-original integer bridge audit; no images."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time
from action_units_v2 import digest
from .audit_support import file_sha
from .integer_transport import encode_integer_observations, restore_integer_observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, required=True)
    args = parser.parse_args()
    if args.max_seconds <= 0: raise ValueError('positive audit bound required')
    args.out.mkdir(exist_ok=False, parents=True)
    root = args.evidence/'inputs'
    contract = json.loads((root/'v9_tool_contract.json').read_bytes())
    schema = contract['model_tool']['input_schema']
    if (digest({k: v for k, v in contract.items() if k != 'contract_sha256'}) != contract['contract_sha256']
            or digest(schema) != contract['schema_sha256']):
        raise ValueError('frozen contract/schema hash differs')
    # OVERNIGHT_QUALIFICATION_HANDOFF_20261028 Exact data/runtime entry points.
    expected = {'sft_train': ('5a704bba671dbd745355d019b32e51f0417ceb552e113ee1ad16624311306819', 100019),
        'sft_validation': ('941df2ffcdbd23367ca8184192ebe9b9602663685a72b14d7bdc944977d1187c', 5138)}
    code = {name: file_sha(Path(__file__).with_name(name)) for name in
        ('audit_integer_transport.py', 'integer_transport.py', 'audit_support.py')}
    report = {'schema': 'original-integer-transport-audit/1', 'contract_sha256': contract['contract_sha256'],
        'implementation_sha256': code, 'populations': {}, 'image_access': False, 'training': False,
        'source_originals_changed': False, 'full_neural_grammar_qualified': False,
        'scope': 'Schema-derived parsed-tree integer projection plus exact source-hash/type/binary64 restoration; not raw JSON lexical reconstruction or training admission'}
    start = time.monotonic()
    with (args.out/'EXCEPTIONS.jsonl').open('x') as errors, (args.out/'AFFECTED_RECEIPTS.jsonl').open('x') as affected:
        for population, (expected_sha, expected_rows) in expected.items():
            path = root/(population+'.jsonl.gz'); before = file_sha(path)
            if before != expected_sha: raise ValueError('frozen manifest hash differs')
            counts = Counter(); paths = Counter(); tape = hashlib.sha256()
            with gzip.open(path, 'rt') as stream:
                for line in stream:
                    if time.monotonic()-start > args.max_seconds:
                        raise TimeoutError('audit bound reached; full-denominator receipt not published')
                    row = json.loads(line); counts['records'] += 1
                    original = row['original_program']['calls']; original_sha = digest(original)
                    try:
                        packet = encode_integer_observations(original, schema)
                        packet = json.loads(json.dumps(packet, allow_nan=False))
                        restored = restore_integer_observations(packet, schema, original_program_sha256=original_sha)
                        if digest(restored) != original_sha or digest(original) != original_sha:
                            raise ValueError('original/roundtrip mismatch')
                        counts['schema_projection_and_exact_restoration_passed'] += 1
                        entries = packet['integer_float_representations']
                        if entries:
                            counts['records_with_integer_float_sidecar'] += 1
                            counts['integer_float_values_restored'] += len(entries)
                            for entry in entries:
                                indices = entry['path']; call = original[indices[0]]
                                paths['call/'+call['op']+'/'+ '/'.join(str(k) if type(k) is str else '*' for k in indices[1:])] += 1
                            affected.write(json.dumps({'population': population, 'pair_id_sha256': digest(row['pair_id']),
                                'original_program_sha256': original_sha, 'transport_sha256': packet['transport_sha256'],
                                'sidecar_values': len(entries)})+'\n')
                        tape.update((packet['transport_sha256']+'\n').encode())
                    except Exception as error:
                        counts['exceptions'] += 1
                        errors.write(json.dumps({'population': population, 'pair_id_sha256': digest(row['pair_id']),
                            'error_type': type(error).__name__, 'error': str(error)[:400]})+'\n')
                    if counts['records'] % 10000 == 0: print(population, dict(counts), flush=True)
            after = file_sha(path)
            if after != before or counts['records'] != expected_rows:
                raise ValueError('frozen input changed or denominator differs')
            report['populations'][population] = {'manifest_sha256_before': before, 'manifest_sha256_after': after,
                'counts': dict(counts), 'sidecar_paths': dict(paths), 'ordered_transport_digest_sha256': tape.hexdigest()}
    if any(file_sha(Path(__file__).with_name(name)) != value for name, value in code.items()):
        raise ValueError('audit implementation changed during census')
    report['all_denominators_complete'] = True
    report['all_records_passed'] = all(p['counts'].get('exceptions', 0) == 0 for p in report['populations'].values())
    report['seconds'] = time.monotonic()-start
    (args.out/'INTEGER_TRANSPORT_REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'complete': True, 'all_passed': report['all_records_passed'],
        'populations': {k: v['counts'] for k, v in report['populations'].items()}, 'seconds': report['seconds']}), flush=True)
    if not report['all_records_passed']: raise SystemExit(1)


if __name__ == '__main__': main()
