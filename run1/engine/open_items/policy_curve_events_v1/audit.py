"""Read-only exact curve-event census, bound to the complete root-layout audit.

Core §§3.1,18.2 and Round 13 §3. The prior full schema proof is reused only for
the exact same frozen bytes; no source values are fitted, relabeled or inferred.
"""
import argparse
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import time
from action_units_v2 import digest
from policy_probability_v1.audit_support import file_sha
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from . import project_curve, restore_curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True); parser.add_argument('--root-report', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True); parser.add_argument('--max-seconds', type=int, required=True)
    args = parser.parse_args()
    if args.max_seconds <= 0: raise ValueError('positive local metadata audit bound required')
    args.out.mkdir(parents=True, exist_ok=False)
    parent = json.loads(args.root_report.read_bytes()); parent_sha = file_sha(args.root_report)
    root = args.evidence/'inputs'; contract = json.loads((root/'v9_tool_contract.json').read_bytes())
    if (digest({k: v for k, v in contract.items() if k != 'contract_sha256'}) != contract['contract_sha256']
            or contract['contract_sha256'] != parent['contract_sha256']
            or digest(contract['model_tool']['input_schema']) != parent['schema_sha256']
            or not parent['all_denominators_complete'] or not parent['all_records_passed']):
        raise ValueError('complete exact-source prior schema/slot proof required')
    schema = contract['model_tool']['input_schema']
    expected = {'sft_train': ('5a704bba671dbd745355d019b32e51f0417ceb552e113ee1ad16624311306819', 100019),
        'sft_validation': ('941df2ffcdbd23367ca8184192ebe9b9602663685a72b14d7bdc944977d1187c', 5138)}
    sources = {p.name: file_sha(p) for p in Path(__file__).parent.glob('*.py')}
    report = {'schema': 'original-curve-event-census/1', 'contract_sha256': contract['contract_sha256'],
        'root_schema_proof_sha256': parent_sha, 'root_schema_proof': str(args.root_report),
        'implementation_sha256': sources, 'populations': {}, 'training': False, 'image_access': False,
        'scope': 'Read-only literal curve event representation/restoration, not neural likelihood or spline admission',
        'evaluated_spline_safety_requalified': False, 'complete_neural_grammar_qualified': False}
    start = time.monotonic()
    with (args.out/'EXCEPTIONS.jsonl').open('x') as errors:
        for name, (expected_sha, expected_count) in expected.items():
            path = root/(name+'.jsonl.gz'); before = file_sha(path); prior = parent['populations'][name]
            if (before != expected_sha or prior['manifest_sha256_before'] != before or prior['manifest_sha256_after'] != before
                    or prior['counts']['root_slot_and_exact_restoration_passed'] != expected_count):
                raise ValueError('source differs from complete prior schema proof')
            counts = Counter(); channels = Counter()
            with gzip.open(path, 'rt') as stream:
                for line in stream:
                    if time.monotonic()-start > args.max_seconds: raise TimeoutError('metadata bound reached; no complete report published')
                    row = json.loads(line); counts['records'] += 1
                    try:
                        original = row['original_program']['calls']; original_sha = digest(original)
                        curve_calls = [c for c in original if c['op'] == 'curves' and c['params'].get('curves')]
                        if curve_calls:
                            counts['records_with_curve_channels'] += 1
                            has_float = any(type(v) is float for c in curve_calls for points in c['params']['curves'].values() for point in points for v in point)
                            bridge = encode_integer_observations(original, schema) if has_float else None
                            semantic = copy.deepcopy(bridge['semantic_calls'] if bridge else original)
                            if bridge: counts['records_using_integer_float_sidecar'] += 1
                            for call in semantic:
                                if call['op'] != 'curves': continue
                                for channel, points in call['params'].get('curves', {}).items():
                                    packet = project_curve(points); rebuilt = restore_curve(packet, points_sha256=digest(points))
                                    if digest(rebuilt) != digest(points): raise RuntimeError('curve event restoration differs')
                                    call['params']['curves'][channel] = rebuilt
                                    counts['curve_channels_restored'] += 1; counts['curve_points_restored'] += len(points); channels[channel] += 1
                            if bridge:
                                bridge['semantic_calls'] = semantic
                                restored = restore_integer_observations(bridge, schema, original_program_sha256=original_sha)
                            else: restored = semantic
                            if digest(restored) != original_sha: raise RuntimeError('full original program changed after curve event reconstruction')
                        if digest(original) != original_sha: raise RuntimeError('original changed during read-only curve census')
                        counts['read_only_exact_restoration_passed'] += 1
                    except Exception as error:
                        counts['exceptions'] += 1
                        errors.write(json.dumps({'population': name, 'pair_id_sha256': digest(row['pair_id']),
                            'error_type': type(error).__name__, 'error': str(error)[:350]})+'\n'); errors.flush()
                    if counts['records'] % 10000 == 0: print(name, dict(counts), 'seconds', time.monotonic()-start, flush=True)
            after = file_sha(path)
            if before != after or counts['records'] != expected_count: raise ValueError('input or denominator changed')
            report['populations'][name] = {'manifest_sha256_before': before, 'manifest_sha256_after': after,
                'counts': dict(counts), 'channels': dict(channels)}
    if file_sha(args.root_report) != parent_sha: raise ValueError('prior schema report changed')
    for name, value in sources.items():
        if file_sha(Path(__file__).with_name(name)) != value: raise ValueError('curve implementation changed during audit')
    report['seconds'] = time.monotonic()-start; report['all_denominators_complete'] = True
    report['all_records_passed'] = all(p['counts'].get('exceptions', 0) == 0 for p in report['populations'].values())
    (args.out/'CURVE_EVENT_REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'complete': True, 'all_records_passed': report['all_records_passed'],
        'populations': {k: v['counts'] for k, v in report['populations'].items()}, 'seconds': report['seconds']}), flush=True)
    if not report['all_records_passed']: raise SystemExit(1)


if __name__ == '__main__': main()
