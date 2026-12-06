"""Bounded read-only root-slot/field-set census of all frozen SFT originals.

Core §§3.1,18.2 and Round 13 §§2–3: no source mutation, observed-only support
restriction, synthetic supervision or corpus-photo access.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time
from action_units_v2 import digest
from policy_probability_v1.audit_support import file_sha
from . import SchemaLayout, encode_program_slots, restore_program_slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, required=True)
    args = parser.parse_args()
    if args.max_seconds <= 0: raise ValueError('positive local metadata audit bound required')
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.evidence/'inputs'; contract = json.loads((root/'v9_tool_contract.json').read_bytes())
    if (digest({k: v for k, v in contract.items() if k != 'contract_sha256'}) != contract['contract_sha256']
            or digest(contract['model_tool']['input_schema']) != contract['schema_sha256']):
        raise ValueError('frozen contract/schema identity differs')
    layout = SchemaLayout(contract['model_tool']['input_schema'])
    sources = {p.name: file_sha(p) for p in Path(__file__).parent.glob('*.py')}
    expected = {'sft_train': ('5a704bba671dbd745355d019b32e51f0417ceb552e113ee1ad16624311306819', 100019),
        'sft_validation': ('941df2ffcdbd23367ca8184192ebe9b9602663685a72b14d7bdc944977d1187c', 5138)}
    report = {'schema': 'original-root-slots-field-sets/1', 'contract_sha256': contract['contract_sha256'],
        'schema_sha256': layout.schema_sha256, 'layout_sha256': layout.sha256, 'layout': layout.packet,
        'implementation_sha256': sources, 'root_slots': len(layout.slots), 'populations': {},
        'flat_general_subset_head_costs_at_width_1024': {op: domain.flat_head_cost(1024) for op, domain in sorted(layout.subsets.items())},
        'scope': 'Read-only parsed source representation, full frozen denominators; no probabilities/quality or training admission',
        'complete_neural_grammar_qualified': False, 'source_originals_changed': False,
        'observed_sets_used_to_restrict_support': False, 'training': False, 'image_access': False}
    start = time.monotonic()
    with (args.out/'EXCEPTIONS.jsonl').open('x') as errors:
        for name, (expected_sha, expected_count) in expected.items():
            path = root/(name+'.jsonl.gz'); before = file_sha(path)
            if before != expected_sha: raise ValueError('frozen original SHA differs')
            counts = Counter(); slot_counts = Counter(); subset_counts = defaultdict(Counter)
            with gzip.open(path, 'rt') as stream:
                for line in stream:
                    if time.monotonic()-start > args.max_seconds:
                        raise TimeoutError('metadata audit bound reached; no full-denominator result published')
                    row = json.loads(line); counts['records'] += 1
                    try:
                        original = row['original_program']['calls']; original_sha = digest(original)
                        packet = encode_program_slots(original, layout)
                        restored = restore_program_slots(packet, layout, original_program_sha256=original_sha)
                        if digest(restored) != original_sha or digest(original) != original_sha:
                            raise RuntimeError('read-only root-slot restoration changed original')
                        counts['root_slot_and_exact_restoration_passed'] += 1
                        counts['active_calls'] += len(packet['slots']); counts['field_set_events'] += len(packet['field_sets'])
                        slot_counts.update(s['slot'] for s in packet['slots'])
                        for field_set in packet['field_sets']:
                            domain = layout.subsets[field_set['operation']]
                            if tuple(field_set['fields']) != domain.decode(field_set['category']):
                                raise RuntimeError('field-set event changed support')
                            subset_counts[field_set['operation']][field_set['category']] += 1
                    except Exception as error:
                        counts['exceptions'] += 1
                        errors.write(json.dumps({'population': name, 'pair_id_sha256': digest(row['pair_id']),
                            'error_type': type(error).__name__, 'error': str(error)[:350]})+'\n'); errors.flush()
                    if counts['records'] % 10000 == 0: print(name, dict(counts), 'seconds', time.monotonic()-start, flush=True)
            after = file_sha(path)
            if after != before or counts['records'] != expected_count: raise ValueError('source input or denominator changed')
            report['populations'][name] = {'manifest_sha256_before': before, 'manifest_sha256_after': after,
                'counts': dict(counts), 'active_slot_counts': dict(sorted(slot_counts.items())),
                'observed_field_set_categories': {op: dict(sorted(frequencies.items())) for op, frequencies in sorted(subset_counts.items())}}
    for name, sha in sources.items():
        if file_sha(Path(__file__).with_name(name)) != sha: raise ValueError('implementation changed during census')
    layout.verify(); report['seconds'] = time.monotonic()-start; report['all_denominators_complete'] = True
    report['all_records_passed'] = all(p['counts'].get('exceptions', 0) == 0 for p in report['populations'].values())
    (args.out/'ROOT_SLOT_REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'complete': True, 'all_records_passed': report['all_records_passed'],
        'populations': {k: v['counts'] for k, v in report['populations'].items()}, 'seconds': report['seconds']}), flush=True)
    if not report['all_records_passed']: raise SystemExit(1)


if __name__ == '__main__': main()
