"""Read-only original metadata check against a frozen public schema.

Adopted gate2/3 and core §18.2: preserve original controls/types. This audits
literal primitive support, not neural probabilities, image parity or admission.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time
from action_units_v2 import canonical, digest
from policy_tools_v4.validation import validate, SchemaError


def resolve(value, schema, root):
    while '$ref' in schema:
        ref = schema['$ref']
        if not ref.startswith('#/'): raise ValueError('local schema references only')
        schema = root
        for key in ref[2:].split('/'): schema = schema[key.replace('~1', '/').replace('~0', '~')]
    if 'oneOf' in schema:
        options = schema['oneOf']
        if type(value) is dict and 'op' in value:
            options = [s for s in options if s.get('properties', {}).get('op', {}).get('const') == value['op']]
        matched = []
        for option in options:
            try: validate(value, option, root)
            except SchemaError: pass
            else: matched.append(option)
        if len(matched) != 1: raise ValueError('original has no unique frozen-schema alternative')
        return resolve(value, matched[0], root)
    return schema


def audit_program(calls, schema):
    before = canonical(calls); kinds = Counter(); integer_types = Counter(); numeric = Counter()
    mismatches = Counter()
    def walk(value, definition, path):
        definition = resolve(value, definition, schema)
        kind = definition.get('type')
        if 'const' in definition:
            kinds['fixed_schema_literal'] += 1
        elif 'enum' in definition:
            kinds['enumerated_literal'] += 1
        elif kind in ('number', 'integer'):
            kinds[kind] += 1; numeric[path] += 1
            if kind == 'integer':
                integer_types[(path, type(value).__name__)] += 1
                if type(value) is not int:
                    mismatches[path] += 1
            elif type(value) not in (int, float): raise ValueError('non-numeric source observation')
        elif kind == 'boolean': kinds['boolean'] += 1
        elif kind == 'string': kinds['symbolic_string_needs_reversible_map'] += 1
        elif kind == 'array':
            prefix = definition.get('prefixItems', [])
            for i, child in enumerate(value):
                # Distinguish curve x/y coordinates without recording private
                # source IDs or turning fixed vector indices into learned counts.
                token = str(i) if len(value) == 2 and definition.get('minItems') == 2 and definition.get('maxItems') == 2 else '*'
                walk(child, prefix[i] if i < len(prefix) else definition['items'], path+'/'+token)
        elif kind == 'object' or type(value) is dict:
            properties = definition.get('properties', {})
            if any(key not in properties for key in value): raise ValueError('unmapped original field')
            for key, child in value.items(): walk(child, properties[key], path+'/'+key)
        else: raise ValueError('unsupported frozen-schema leaf; no dropping unknown fields')
    validate({'calls': calls}, schema)
    for call in calls:
        walk(call, schema['$defs']['call'], 'call/'+call['op'])
    if canonical(calls) != before: raise RuntimeError('read-only audit changed an original program')
    return {'leaf_kinds': kinds, 'integer_types': integer_types, 'numeric_paths': numeric,
        'direct_integer_primitive_type_mismatches': mismatches}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=False)
    if args.max_seconds <= 0: raise ValueError('positive local metadata audit bound required')
    root = args.evidence/'inputs'; contract = json.loads((root/'v9_tool_contract.json').read_bytes())
    body = {k: v for k, v in contract.items() if k != 'contract_sha256'}
    if digest(body) != contract['contract_sha256'] or digest(contract['model_tool']['input_schema']) != contract['schema_sha256']:
        raise ValueError('frozen schema/contract content hash differs')
    # OVERNIGHT_QUALIFICATION_HANDOFF_20261028 Exact data/runtime entry points.
    expected = {'sft_train': ('5a704bba671dbd745355d019b32e51f0417ceb552e113ee1ad16624311306819', 100019),
        'sft_validation': ('941df2ffcdbd23367ca8184192ebe9b9602663685a72b14d7bdc944977d1187c', 5138)}
    report = {'schema': 'original-literal-primitive-support/1', 'contract_sha256': contract['contract_sha256'],
        'scope': 'Read-only metadata/types against the frozen v9 schema; no model, image or training admission',
        'populations': {}, 'full_neural_grammar_qualified': False,
        'source_originals_changed': False, 'image_access': False, 'training': False}
    start = time.monotonic()
    with (args.out/'EXCEPTIONS.jsonl').open('x') as errors:
        for population, (expected_sha, expected_count) in expected.items():
            path = root/(population+'.jsonl.gz'); before = file_sha(path)
            if before != expected_sha: raise ValueError('frozen original manifest SHA differs')
            totals = Counter(); kinds = Counter(); types = Counter(); paths = Counter(); mismatches = Counter()
            exception_ids = []
            with gzip.open(path, 'rt') as stream:
                for line in stream:
                    if time.monotonic()-start > args.max_seconds:
                        raise TimeoutError('metadata audit bound reached; no full-denominator result published')
                    row = json.loads(line); totals['records'] += 1
                    try:
                        found = audit_program(row['original_program']['calls'], contract['model_tool']['input_schema'])
                        kinds.update(found['leaf_kinds']); types.update(found['integer_types']); paths.update(found['numeric_paths'])
                        mismatches.update(found['direct_integer_primitive_type_mismatches'])
                        totals['schema_and_read_only_passed'] += 1
                        if found['direct_integer_primitive_type_mismatches']:
                            totals['records_needing_integer_transport'] += 1
                    except Exception as error:
                        totals['audit_exceptions'] += 1
                        errors.write(json.dumps({'population': population, 'pair_id_sha256': digest(row['pair_id']),
                            'error_type': type(error).__name__, 'error': str(error)[:400]})+'\n')
                    if totals['records'] % 10000 == 0: print(population, dict(totals), flush=True)
            after = file_sha(path)
            if after != before or totals['records'] != expected_count: raise ValueError('frozen input changed or denominator differs')
            report['populations'][population] = {'manifest_sha256_before': before, 'manifest_sha256_after': after,
                'counts': dict(totals), 'leaf_kinds': dict(kinds), 'numeric_paths': dict(paths),
                'integer_literal_types': [{'path': p, 'type': t, 'count': c} for (p, t), c in sorted(types.items())],
                'direct_integer_primitive_type_mismatches': dict(mismatches)}
    report['seconds'] = time.monotonic()-start
    report['all_denominators_complete'] = True
    (args.out/'ORIGINAL_SUPPORT_REPORT.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'complete': True, 'populations': {k: v['counts'] for k, v in report['populations'].items()},
        'seconds': report['seconds']}), flush=True)


if __name__ == '__main__': main()
