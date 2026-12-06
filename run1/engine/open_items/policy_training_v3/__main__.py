"""Build/verify bounded policy witnesses; released execution is explicit."""
import argparse
import json
from pathlib import Path

import jpath_fast
from action_units_v2 import digest
from policy_renderer_v3 import PolicyRenderer
from .adapter import SourceSet, read, build_candidate, build_original_candidate, load_candidate, load, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['build-original', 'build', 'verify', 'load-training', 'execute'])
    parser.add_argument('--selection', required=True)
    parser.add_argument('--selection-sha256', required=True)
    parser.add_argument('--scope-index', required=True)
    parser.add_argument('--scope-index-sha256', required=True)
    parser.add_argument('--scope-audit', required=True)
    parser.add_argument('--pair-id', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--backend', choices=['v3', 'details-v4', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9'], default='v8')
    parser.add_argument('--calls')
    parser.add_argument('--fit-record')
    parser.add_argument('--episode')
    parser.add_argument('--training-registry')
    parser.add_argument('--release')
    parser.add_argument('--export', action='store_true')
    parser.add_argument('--output-npy')
    args = parser.parse_args()
    registry = None if args.training_registry is None else read(args.training_registry)
    source_set = SourceSet(args.selection, args.selection_sha256, scope_seal={
        'index_path': args.scope_index, 'index_sha256': args.scope_index_sha256,
        'audit_path': args.scope_audit}, training_registry=registry)
    factory = PolicyRenderer
    if args.backend in ['details-v4', 'v4']:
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
    renderer = factory(jpath_fast.Fast(args.cfg, args.models),
                       source_admission_registry_sha256=digest(source_set.registry))
    positional = (source_set, args.pair_id, renderer)
    if args.mode == 'build-original':
        if args.calls or args.fit_record or args.episode:
            parser.error('build-original reads the verified original edits; no replacement calls, fit or invented episode')
        result = build_original_candidate(*positional, args.destination)
    elif args.mode == 'build':
        if not args.calls or not args.fit_record: parser.error('build requires --calls and --fit-record')
        result = build_candidate(*positional, read(args.calls), args.destination,
                                 fit_record=read(args.fit_record),
                                 episode=None if args.episode is None else read(args.episode))
    elif args.mode == 'verify':
        result = load_candidate(*positional, args.destination)['candidate']
    else:
        if not args.release or registry is None: parser.error('training use requires --release and --training-registry')
        if args.mode == 'load-training':
            result = load(*positional, args.destination, release=read(args.release), training_registry=registry)['candidate']
        else:
            if not args.output_npy: parser.error('execute requires --output-npy')
            import numpy as np
            output, receipt = execute(*positional, args.destination, release=read(args.release),
                                      training_registry=registry, export=args.export)
            path = Path(args.output_npy)
            if path.exists(): parser.error('output already exists')
            np.save(path, output, allow_pickle=False)
            result = {'output_sha256': receipt['output_sha256'], 'program_sha256': receipt['program_sha256']}
    print(json.dumps({k: v for k, v in result.items() if k in [
        'status', 'candidate_sha256', 'program_sha256', 'executor_identity_sha256',
        'metrics', 'training_admission', 'output_sha256']}, sort_keys=True))


if __name__ == '__main__':
    main()
