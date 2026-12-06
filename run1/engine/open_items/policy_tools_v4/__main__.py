"""Export a selected real tool contract or check JSON syntax/schema offline."""
import argparse
import json
from pathlib import Path
from action_units_v2 import digest
from .schema import write_contract, validate_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['export', 'validate'])
    parser.add_argument('--backend', choices=['v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9'], default='v8')
    parser.add_argument('--cfg'); parser.add_argument('--models')
    parser.add_argument('--source-registry'); parser.add_argument('--out')
    parser.add_argument('--contract'); parser.add_argument('--arguments')
    args = parser.parse_args()
    if args.mode == 'export':
        if not args.cfg or not args.models or not args.out: parser.error('export requires --cfg --models --out')
        import jpath_fast
        from policy_renderer_v3 import PolicyRenderer
        factory = PolicyRenderer
        if args.backend == 'v4':
            from policy_detail_v4.runtime import DetailPolicyRenderer
            factory = DetailPolicyRenderer
        elif args.backend == 'v5':
            from policy_geometry_v5.runtime import GeometryPolicyRenderer
            factory = GeometryPolicyRenderer
        elif args.backend == 'v6':
            from policy_native_v6.runtime import NativePolicyRenderer
            factory = NativePolicyRenderer
        elif args.backend == 'v7':
            from policy_native_v7.runtime import DirectNativeRenderer
            factory = DirectNativeRenderer
        elif args.backend == 'v8':
            from policy_guarded_v8 import GuardedNativeRenderer
            factory = GuardedNativeRenderer
        elif args.backend == 'v9':
            from policy_colour_v9 import ColourNativeRenderer
            factory = ColourNativeRenderer
        registry_sha = None if args.source_registry is None else digest(json.loads(Path(args.source_registry).read_text()))
        result = write_contract(factory(jpath_fast.Fast(args.cfg, args.models),
                                source_admission_registry_sha256=registry_sha), args.out)
        print(json.dumps({k: result[k] for k in ['policy_contract', 'schema_sha256', 'contract_sha256', 'schema_canonical_utf8_bytes']}))
    else:
        if not args.contract or not args.arguments: parser.error('validate requires --contract --arguments')
        contract = json.loads(Path(args.contract).read_text())
        calls = validate_payload(contract, json.loads(Path(args.arguments).read_text()))
        print(json.dumps({'schema_valid_calls': len(calls), 'runtime_validation': 'still required; schema validation does not execute/admit'}))


if __name__ == '__main__': main()
