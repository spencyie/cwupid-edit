"""Bounded read-only original mask-symbol census; no image/model calls."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time
from action_units_v2 import digest, canonical
from policy_probability_v1.audit_support import file_sha
from . import encode_mask_symbols, restore_mask_symbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, required=True)
    args = parser.parse_args()
    if args.max_seconds <= 0: raise ValueError('positive local audit bound required')
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = args.evidence/'inputs'
    contract = json.loads((inputs/'v9_tool_contract.json').read_text())
    schema = contract['model_tool']['input_schema']
    if (digest({k: v for k, v in contract.items() if k != 'contract_sha256'}) != contract['contract_sha256']
            or digest(schema) != contract['schema_sha256']): raise ValueError('frozen contract/schema differs')
    # OVERNIGHT_QUALIFICATION_HANDOFF_20261028 Exact data/runtime entry points.
    expected = {'sft_train': ('5a704bba671dbd745355d019b32e51f0417ceb552e113ee1ad16624311306819', 100019),
        'sft_validation': ('941df2ffcdbd23367ca8184192ebe9b9602663685a72b14d7bdc944977d1187c', 5138)}
    code = {name: file_sha(Path(__file__).with_name(name)) for name in ('__init__.py', 'binding.py', 'audit.py')}
    report = {'schema': 'original-mask-symbol-audit/1', 'contract_sha256': contract['contract_sha256'],
        'code_sha256': code, 'populations': {}, 'training': False, 'image_access': False,
        'source_originals_changed': False, 'full_neural_grammar_qualified': False,
        'scope': 'Original mask-name/target binding and exact parsed-source restoration; original byte/count/point limits checked before aliases; no photographic or training admission'}
    start = time.monotonic()
    with (args.out/'EXCEPTIONS.jsonl').open('x') as errors:
        for population, (expected_sha, expected_rows) in expected.items():
            path = inputs/(population+'.jsonl.gz'); before = file_sha(path)
            if before != expected_sha: raise ValueError('frozen manifest hash differs')
            counts = Counter(); mask_histogram = Counter(); byte_savings = Counter(); tape = hashlib.sha256()
            with gzip.open(path, 'rt') as stream:
                for line in stream:
                    if time.monotonic()-start > args.max_seconds:
                        raise TimeoutError('symbol audit bound reached; no complete denominator receipt')
                    row = json.loads(line); original = row['original_program']['calls']; counts['records'] += 1
                    before_program = canonical(original)
                    try:
                        packet = encode_mask_symbols(original, schema)
                        packet = json.loads(json.dumps(packet, allow_nan=False))
                        restored = restore_mask_symbols(packet, schema, original_program_sha256=digest(original))
                        if canonical(restored) != before_program or canonical(original) != before_program:
                            raise ValueError('exact parsed-source restoration differs')
                        masks = len(packet['original_names_by_slot']); mask_histogram[masks] += 1
                        counts['mask_binding_and_exact_restoration_passed'] += 1
                        counts['masks_bound'] += masks
                        counts['records_with_masks'] += int(masks > 0)
                        counts['local_target_references_bound'] += sum('target' in c['params'] for c in original if c['op'] != 'mask')
                        counts['non_ascii_names_preserved'] += sum(not name.isascii() for name in packet['original_names_by_slot'])
                        saved = len(before_program)-len(canonical(packet['bound_calls']))
                        if saved < 0: raise ValueError('alias representation enlarged source payload')
                        byte_savings[saved] += 1
                        tape.update((packet['binding_sha256']+'\n').encode())
                    except Exception as error:
                        counts['exceptions'] += 1
                        errors.write(json.dumps({'population': population, 'pair_id_sha256': digest(row['pair_id']),
                            'error_type': type(error).__name__, 'error': str(error)[:400]})+'\n')
                    if counts['records'] % 10000 == 0: print(population, dict(counts), flush=True)
            after = file_sha(path)
            if after != before or counts['records'] != expected_rows: raise ValueError('frozen input changed or denominator differs')
            report['populations'][population] = {'manifest_sha256_before': before, 'manifest_sha256_after': after,
                'counts': dict(counts), 'mask_count_histogram': dict(mask_histogram),
                'canonical_payload_bytes_saved_histogram': dict(byte_savings),
                'ordered_binding_digest_sha256': tape.hexdigest()}
    if any(file_sha(Path(__file__).with_name(name)) != value for name, value in code.items()):
        raise ValueError('audit implementation changed')
    report['all_denominators_complete'] = True
    report['all_records_passed'] = all(p['counts'].get('exceptions', 0) == 0 for p in report['populations'].values())
    report['seconds'] = time.monotonic()-start
    (args.out/'MASK_SYMBOL_REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'complete': True, 'all_passed': report['all_records_passed'],
        'populations': {k: v['counts'] for k, v in report['populations'].items()}, 'seconds': report['seconds']}), flush=True)
    if not report['all_records_passed']: raise SystemExit(1)


if __name__ == '__main__': main()
