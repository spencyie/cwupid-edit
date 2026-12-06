"""Opt-in common policy execution, with the legacy-v2 conversion CLI preserved.

Legacy: calibrate STAGE OUT / verify STAGE OUT --cfg CFG --models MODELS.
Policy: policy-schema, policy-candidate-build, policy-verify, policy-load-training.
Use load_policy_session() once per live RL episode; its retained ToolsSession
owns the original native source and horizon. No mode launches training or APIs.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import jpath_fast
from action_units_v2 import canonical, digest
from training_renderer import TrainingRenderer, DEFAULT_RECONSTRUCTION
from training_relabel import read_json, write_json, calibration_sha256, calibrate, load_verified

VERSION = 'shared-training-executor/20261029-v9-original-sft'
LEGACY_BACKEND = 'legacy-v2'
POLICY_BACKENDS = ('v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9')
CONTRACT_FILE = 'execution_contract.json'
BINDING_FILE = 'execution_binding.json'
_CONSTRUCT = object()


def integration_identity():
    return {'version': VERSION, 'file_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'policy_backends': list(POLICY_BACKENDS), 'legacy_backend': LEGACY_BACKEND,
            'dispatch': 'one retained policy_tools_v4.ToolsSession per admitted source/episode',
            'context_tokens': 'pending actual tokenizer/full prompt measurement; 24576 is a planning reference'}


def policy_renderer(backend, F, source_registry, *, reconstruction=DEFAULT_RECONSTRUCTION):
    """Fixed actual classes only; model/sidecar class names are never imported."""
    from policy_renderer_v3 import PolicyRenderer
    if backend == 'v3':
        factory = PolicyRenderer
    elif backend == 'v4':
        from policy_detail_v4.runtime import DetailPolicyRenderer
        factory = DetailPolicyRenderer
    elif backend == 'v5':
        from policy_geometry_v5.runtime import GeometryPolicyRenderer
        factory = GeometryPolicyRenderer
    elif backend == 'v6':
        from policy_native_v6.runtime import NativePolicyRenderer
        factory = NativePolicyRenderer
    elif backend == 'v7':
        from policy_native_v7.runtime import DirectNativeRenderer
        factory = DirectNativeRenderer
    elif backend == 'v8':
        from policy_guarded_v8 import GuardedNativeRenderer
        factory = GuardedNativeRenderer
    elif backend == 'v9':
        from policy_colour_v9 import ColourNativeRenderer
        factory = ColourNativeRenderer
    else:
        raise ValueError('unsupported policy backend; explicit registered backend required')
    if not isinstance(source_registry, dict):
        raise ValueError('actual source registry required')
    return factory(F, source_admission_registry_sha256=digest(source_registry), reconstruction=reconstruction)


def _backend(renderer):
    from policy_training_v3.adapter import runtime_factory
    runtime_factory(renderer)
    # runtime_factory is itself an explicit exact-class whitelist.
    # v9 returns a partial binding its exact archived numeric directory.
    return _backend_from_contract({'policy_contract': renderer.identity['policy_contract']})


def _contract(renderer, contract):
    from policy_tools_v4 import export_contract
    actual = export_contract(renderer)
    if not isinstance(contract, dict) or canonical(contract) != canonical(actual):
        raise ValueError('complete supplied tool contract differs from the current selected executor')
    return actual


def _write_new(path, value):
    with Path(path).open('xb') as handle:
        handle.write(canonical(value) + b'\n')


def _binding(candidate, contract):
    result = {'schema': 'shared-policy-execution-binding/1', 'integration_identity': integration_identity(),
              'backend': _backend_from_contract(contract), 'candidate_sha256': candidate['candidate_sha256'],
              'program_sha256': candidate['program_sha256'], 'episode_sha256': candidate['episode_sha256'],
              'source_binding_sha256': digest(candidate['source']),
              'source_registry_sha256': candidate['source']['registry_sha256'],
              'tool_contract_sha256': contract['contract_sha256'], 'schema_sha256': contract['schema_sha256'],
              'executor_identity_sha256': contract['executor_identity_sha256'],
              'contract_file_sha256': hashlib.sha256(canonical(contract) + b'\n').hexdigest(),
              'training_admission': 'pending caller release of this binding plus independent adapter gates'}
    result['binding_sha256'] = digest(result)
    return result


def _backend_from_contract(contract):
    from policy_renderer_v3 import CONTRACT as V3
    from policy_detail_v4.runtime import CONTRACT as V4
    from policy_geometry_v5.runtime import CONTRACT as V5
    from policy_native_v6.runtime import CONTRACT as V6
    from policy_native_v7.runtime import CONTRACT as V7
    from policy_guarded_v8 import CONTRACT as V8
    from policy_colour_v9 import CONTRACT as V9
    try:
        return {V3: 'v3', V4: 'v4', V5: 'v5', V6: 'v6', V7: 'v7', V8: 'v8', V9: 'v9'}[contract['policy_contract']]
    except (KeyError, TypeError) as error:
        raise ValueError('unsupported actual policy contract') from error


def _check_binding(renderer, destination, supplied_contract):
    from policy_training_v3 import adapter
    contract = _contract(renderer, supplied_contract)
    destination = Path(destination)
    expected = _binding(adapter.read(destination/'candidate.json'), contract)
    if (destination/CONTRACT_FILE).read_bytes() != canonical(contract) + b'\n':
        raise ValueError('saved complete tool contract bytes differ')
    if adapter.read(destination/BINDING_FILE) != expected:
        raise ValueError('shared executor/source/program/contract binding differs')
    return expected, contract


def _native_original(context):
    # GeometryContext.frame is the ACTIVE transformed source after replay.
    # Its immutable original, not that frame or the 512 model observation,
    # must initialize a separate diagnostic replay. No source pixels accepted
    # from a model or candidate preview enter this route.
    return context.original if hasattr(context, 'original') else context.frame.source_rgb


def _tools_replay(context, calls, episode, *, expected=None, native=False):
    import numpy as np
    from policy_tools_v4 import ToolsSession, payload
    source_id = context.source_id if hasattr(context, 'source_id') else context.frame.source_id
    session = ToolsSession.diagnostic(context.renderer, _native_original(context), source_id=source_id)
    full, _ = session.sft(payload(calls), export=native)
    result = None
    for index, transaction in enumerate(episode):
        result, _ = session.step(payload(transaction['calls']), phase=transaction['role'],
                                 export=native and index == len(episode)-1)
    if session.snapshot()['calls'] != calls or not np.array_equal(full, result):
        raise ValueError('bounded ToolsSession episode differs from full public SFT replay')
    if expected is not None and not np.array_equal(full, expected):
        raise ValueError('ToolsSession output differs from verified adapter replay')
    return session.snapshot()


def build_policy_candidate(source_set, pair_id, renderer, arguments, destination, *, contract, fit_record, episode=None):
    """Execute a fitted diagnostic witness; it cannot supply SFT actions."""
    from policy_tools_v4 import validate_payload
    from policy_training_v3 import adapter
    actual = _contract(renderer, contract)
    if (not isinstance(fit_record, dict) or fit_record.get('status') != 'fitted'
            or not isinstance(fit_record.get('protocol'), dict) or not fit_record['protocol']
            or fit_record.get('label_semantics') != 'independent_public_policy_fit'
            or fit_record.get('conversion_status') != 'complete'):
        raise adapter.AdmissionError('pending conversion needs an actual caller fitted-program record')
    calls = validate_payload(actual, arguments)
    normalized = renderer.normalize(calls)
    transactions = adapter._episode(renderer, normalized, episode)
    # Real source verifier/decoder first; diagnostic execution stays explicit.
    _, _, context, _ = adapter._context(source_set, pair_id, renderer)
    _tools_replay(context, normalized, transactions)
    candidate = adapter.build_candidate(source_set, pair_id, renderer, calls, destination,
                                        fit_record=fit_record, episode=transactions)
    binding = _binding(candidate, actual)
    _write_new(Path(destination)/CONTRACT_FILE, actual)
    _write_new(Path(destination)/BINDING_FILE, binding)
    return {'candidate': candidate, 'binding': binding, 'training_admission': 'diagnostic fit; never an SFT target'}


def build_original_policy_candidate(source_set, pair_id, renderer, destination, *, contract):
    """Serialize and replay verified original edits, without fitting or teacher calls."""
    from policy_training_v3 import adapter
    actual = _contract(renderer, contract)
    candidate = adapter.build_original_candidate(source_set, pair_id, renderer, destination)
    # Verify the same public model-facing handler used by SFT/RL.
    _, _, context, _ = adapter._context(source_set, pair_id, renderer)
    _tools_replay(context, candidate['calls'], candidate['episode'])
    binding = _binding(candidate, actual)
    _write_new(Path(destination)/CONTRACT_FILE, actual)
    _write_new(Path(destination)/BINDING_FILE, binding)
    return {'candidate': candidate, 'binding': binding, 'training_admission': 'pending explicit caller release'}


def verify_policy_candidate(source_set, pair_id, renderer, destination, *, contract):
    """Diagnostic full byte/replay verification, including the model-facing handler."""
    from policy_training_v3 import adapter
    binding, actual = _check_binding(renderer, destination, contract)
    loaded = adapter.load_candidate(source_set, pair_id, renderer, destination)
    candidate = loaded['candidate']
    from policy_tools_v4 import validate_payload, payload
    validate_payload(actual, payload(loaded['model_target']))
    canonical_state = _tools_replay(loaded['context'], loaded['model_target'], candidate['episode'], expected=loaded['output'])
    native_state = _tools_replay(loaded['context'], loaded['model_target'], candidate['episode'],
                                 expected=loaded['native_output'], native=True)
    return {'schema': 'shared-policy-verification/1', 'status': 'diagnostic verified; no training admission',
            'binding': binding, 'candidate_sha256': candidate['candidate_sha256'],
            'canonical_input_sha256': candidate['canonical_input_sha256'],
            'canonical_output_sha256': candidate['canonical_output_sha256'],
            'native_output_sha256': candidate['native_output_sha256'],
            'tools_canonical_episode': canonical_state, 'tools_native_episode': native_state}


class PolicyExecution:
    """One admitted native source and one real SFT/RL ToolsSession.

    Create with load_policy_session(), once per episode. sft() is a complete
    absolute program; step() updates this same episode. The trusted caller owns
    phase selection. Failed calls do not advance state/counters.
    """
    def __init__(self, session, binding, *, _construct=None):
        if _construct is not _CONSTRUCT:
            raise ValueError('use load_policy_session with an explicit caller release')
        self._session = session
        self._binding = copy.deepcopy(binding)

    @property
    def contract(self):
        return copy.deepcopy(self._session.contract)

    def _receipt(self, receipt):
        return {**receipt, 'shared_executor_binding_sha256': self._binding['binding_sha256'],
                'backend': self._binding['backend'], 'shared_executor_identity': integration_identity()}

    def _current(self):
        if integration_identity() != self._binding['integration_identity']:
            raise ValueError('shared executor code identity changed after admission')

    def sft(self, arguments, *, export=False, output_shape=None):
        self._current()
        image, receipt = self._session.sft(arguments, export=export, output_shape=output_shape)
        return image, self._receipt(receipt)

    def step(self, arguments, *, phase='ordinary', export=False, output_shape=None):
        self._current()
        image, receipt = self._session.step(arguments, phase=phase, export=export, output_shape=output_shape)
        return image, self._receipt(receipt)

    def snapshot(self):
        return {**self._session.snapshot(), 'execution_binding': copy.deepcopy(self._binding)}

    def training_example(self):
        self._current()
        return {**self._session.training_example(), 'execution_binding': copy.deepcopy(self._binding),
                'tool_contract_sha256': self._session.contract['contract_sha256']}

    def transaction_outcome(self):
        self._current()
        return self._session.transaction_outcome()


def load_policy_session(source_set, pair_id, renderer, destination, *, contract, release, training_registry):
    """Admit/replay once, retain native context, then share one SFT/RL vocabulary."""
    from policy_tools_v4 import ToolsSession
    binding, _ = _check_binding(renderer, destination, contract)
    if (not isinstance(release, dict) or release.get('shared_executor_binding_sha256') != binding['binding_sha256']
            or release.get('tool_contract_sha256') != binding['tool_contract_sha256']):
        raise ValueError('explicit caller release must bind the complete shared tool contract and execution binding')
    # from_admitted checks the real SourceSet, exclusions, caller gate evidence,
    # current completeness authority and exact adapter canonical/native replay.
    # It retains that verified native context; never prepare from input_rgb.
    session = ToolsSession.from_admitted(source_set, pair_id, renderer, destination,
                                         release=release, training_registry=training_registry)
    if session.contract != contract:
        raise ValueError('admitted session complete tool contract differs')
    return PolicyExecution(session, binding, _construct=_CONSTRUCT)


def guarded_learning_advantages(advantages, terminal_assessments):
    """Mandatory veto AFTER reward/group normalization, bound to native output."""
    from policy_safety_v1 import constrain_advantages
    quality = []; hashes = []; rejected = []
    for assessment in terminal_assessments:
        if (not isinstance(assessment, dict)
                or assessment.get('status') != 'actual_current_program_native_assessed'
                or not assessment.get('state_unchanged')
                or assessment.get('program_sha256') != digest(assessment.get('literal_calls'))):
            raise ValueError('actual current-program terminal native assessment required')
        quality.append(assessment.get('artifact_guard'))
        hashes.append(assessment['native']['output_sha256_float32'])
        outcome = assessment.get('last_transaction_outcome', {})
        if outcome.get('status') not in {'accepted', 'not_attempted', 'rejected'}:
            raise ValueError('known policy transaction outcome required; pending infrastructure is not a score')
        if outcome['status'] == 'accepted' and outcome.get('program_sha256') != assessment['program_sha256']:
            raise ValueError('last accepted transaction program differs from terminal state')
        rejected.append(outcome['status'] == 'rejected')
    result = constrain_advantages(advantages, quality, output_sha256=hashes)
    for i, failed in enumerate(rejected):
        if failed: result[i] = min(result[i], 0.)
    return result


class _ExecutorParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        argv = list(sys.argv[1:] if args is None else args)
        # The original flat v2 parser also accepted its renderer flags before
        # the positional mode. Retain that exact legacy spelling, too.
        if argv and argv[0].split('=', 1)[0] in {'--cfg', '--models', '--reconstruction'}:
            old = argparse.ArgumentParser(description='Explicit legacy-v2 calibration/verification')
            old.add_argument('mode', choices=['calibrate', 'verify'])
            old.add_argument('stage', type=Path); old.add_argument('output', type=Path)
            old.add_argument('--cfg', type=Path, required=True); old.add_argument('--models', type=Path, required=True)
            old.add_argument('--reconstruction', choices=['residual', 'projected_headroom_aligned'], default=DEFAULT_RECONSTRUCTION)
            old.set_defaults(backend=LEGACY_BACKEND)
            return old.parse_args(argv, namespace)
        return super().parse_args(argv, namespace)


def build_parser():
    parser = _ExecutorParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    def renderer_args(sub):
        sub.add_argument('--cfg', type=Path, required=True)
        sub.add_argument('--models', type=Path, required=True)
        sub.add_argument('--reconstruction', choices=['residual', 'projected_headroom_aligned'], default=DEFAULT_RECONSTRUCTION)
    for name in ['calibrate', 'verify']:
        sub = modes.add_parser(name, help='explicit legacy-v2 native conversion '+name)
        sub.add_argument('stage', type=Path); sub.add_argument('output', type=Path)
        renderer_args(sub)
        sub.set_defaults(backend=LEGACY_BACKEND)
    sub = modes.add_parser('policy-schema', help='export the actual selected source-registry-bound public tool contract')
    renderer_args(sub); sub.add_argument('--backend', choices=POLICY_BACKENDS, required=True)
    sub.add_argument('--source-registry', type=Path, required=True); sub.add_argument('--out', type=Path, required=True)
    for name in ['policy-original-build', 'policy-candidate-build', 'policy-verify', 'policy-load-training']:
        sub = modes.add_parser(name); renderer_args(sub)
        sub.add_argument('--backend', choices=POLICY_BACKENDS, required=True)
        sub.add_argument('--selection', type=Path, required=True); sub.add_argument('--selection-sha256', required=True)
        sub.add_argument('--scope-index', type=Path, required=True); sub.add_argument('--scope-index-sha256', required=True)
        sub.add_argument('--scope-audit', type=Path, required=True); sub.add_argument('--pair-id', required=True)
        sub.add_argument('--training-registry', type=Path, required=name == 'policy-load-training')
        sub.add_argument('--contract', type=Path, required=True); sub.add_argument('--candidate', type=Path, required=True)
        if name == 'policy-candidate-build':
            sub.add_argument('--arguments', type=Path, required=True); sub.add_argument('--fit-record', type=Path, required=True)
            sub.add_argument('--episode', type=Path)
        if name == 'policy-load-training':
            sub.add_argument('--release', type=Path, required=True)
            sub.add_argument('--example-dir', type=Path, help='optional fresh local SFT sample directory; no training is launched')
        sub.add_argument('--report', type=Path, help='optional new JSON receipt; existing files are refused')
    return parser


def _legacy(args):
    registry = read_json(args.stage/'admission_registry.json')
    renderer = TrainingRenderer(jpath_fast.Fast(args.cfg, args.models), calibration_sha256(), args.reconstruction, digest(registry))
    results = []
    for pair in read_json(args.stage/'staging_summary.json')['pairs']:
        root = args.stage/pair['family_id']; destination = args.output/pair['family_id']
        if args.mode == 'calibrate':
            result = calibrate(root, destination, renderer, registry)
        else:
            loaded = load_verified(root, destination, renderer, registry)
            result = {'family_id': pair['family_id'], 'verified_replay': True, 'model_target': loaded['model_target']}
        results.append(result); print(json.dumps(result, sort_keys=True), flush=True)
    if args.mode == 'calibrate':
        write_json(args.output/'report.json', {'schema': 'training-executor-pilot/1', 'backend': LEGACY_BACKEND,
                   'calibration_sha256': calibration_sha256(), 'executor_identity': renderer.identity,
                   'pairs': results, 'training_launched': False,
                   'full_training_admission': 'pending corpus dedup/split, prompt, and outcome quality gates'})
    else:
        print('All staged conversions verified against current source bytes, executor, model calls, and replay artifacts.', flush=True)
    return {'backend': LEGACY_BACKEND, 'executor_identity': renderer.identity, 'pairs': results}


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.mode in {'calibrate', 'verify'}:
        return _legacy(args)
    from policy_training_v3 import SourceSet
    from policy_tools_v4 import write_contract
    if args.mode == 'policy-schema':
        renderer = policy_renderer(args.backend, jpath_fast.Fast(args.cfg, args.models), read_json(args.source_registry), reconstruction=args.reconstruction)
        contract = write_contract(renderer, args.out)
        result = {key: contract[key] for key in ['policy_contract', 'schema_sha256', 'contract_sha256', 'schema_canonical_utf8_bytes']}
        result.update(backend=args.backend, shared_executor_identity=integration_identity(), training_admission='not established by schema export')
    else:
        registry = None if args.training_registry is None else read_json(args.training_registry)
        source_set = SourceSet(args.selection, args.selection_sha256, scope_seal={
            'index_path': str(args.scope_index), 'index_sha256': args.scope_index_sha256, 'audit_path': str(args.scope_audit)}, training_registry=registry)
        renderer = policy_renderer(args.backend, jpath_fast.Fast(args.cfg, args.models), source_set.registry, reconstruction=args.reconstruction)
        contract = read_json(args.contract)
        if args.mode == 'policy-candidate-build':
            built = build_policy_candidate(source_set, args.pair_id, renderer, read_json(args.arguments), args.candidate,
                        contract=contract, fit_record=read_json(args.fit_record), episode=None if args.episode is None else read_json(args.episode))
            result = {'binding': built['binding'], 'training_admission': built['training_admission']}
        elif args.mode == 'policy-original-build':
            built = build_original_policy_candidate(source_set, args.pair_id, renderer, args.candidate, contract=contract)
            result = {'binding': built['binding'], 'training_admission': built['training_admission']}
        elif args.mode == 'policy-verify':
            result = verify_policy_candidate(source_set, args.pair_id, renderer, args.candidate, contract=contract)
        else:
            session = load_policy_session(source_set, args.pair_id, renderer, args.candidate, contract=contract,
                                          release=read_json(args.release), training_registry=registry)
            example = session.training_example(); pixels = example.pop('input_rgb')
            result = {'schema': 'shared-policy-training-load/1', 'training_example': example, 'input_shape': list(pixels.shape),
                      'input_role': 'model observation only; admitted session retains full native original', 'state': session.snapshot(),
                      'training_launched': False}
            if args.example_dir is not None:
                import numpy as np
                args.example_dir.mkdir(parents=True, exist_ok=False)
                with (args.example_dir/'input.npz').open('xb') as handle: np.savez_compressed(handle, input_rgb=pixels)
                result['input_artifact'] = {'path': 'input.npz', 'sha256': hashlib.sha256((args.example_dir/'input.npz').read_bytes()).hexdigest()}
                _write_new(args.example_dir/'example.json', result)
        if args.report is not None: _write_new(args.report, result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == '__main__':
    main()
