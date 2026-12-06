"""Replay one existing real fitted witness; never converts it to SFT admission.

Run with the original frozen study runtime first in PYTHONPATH and this owned
package installed in a separate later path. No study source/code is modified.
"""
import argparse
from pathlib import Path
import numpy as np
import cv2
import jpath_fast
from action_units_v2 import digest
from policy_renderer_v3 import PolicyRenderer
from policy_training_v3 import adapter as a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['selection', 'selection-sha256', 'source-root', 'study-result', 'cfg', 'models', 'out']:
        p.add_argument('--'+name, required=True)
    args = p.parse_args(); source_root = Path(args.source_root); study = Path(args.study_result)
    cv2.setNumThreads(1)
    source_set = a.SourceSet(args.selection, args.selection_sha256, scope_seal={
        'index_path': str(source_root/'source_archive_index.json'),
        'index_sha256': 'ac9d4b8d4a99a8f4bf21404ba20b8bd151600e05a60512a86fa733821b22b943',
        'audit_path': str(source_root/'source_audit.json')})
    calls = a.read(study/'witness_calls.json'); prior_receipt = a.read(study/'witness_receipt.json')
    registry = a.read(study.parent/'study_source_registry.json')
    if registry != source_set.registry: raise ValueError('original fitted source registry differs')
    renderer = PolicyRenderer(jpath_fast.Fast(args.cfg, args.models),
                              source_admission_registry_sha256=digest(registry))
    if digest(renderer.identity) != prior_receipt['executor_identity_sha256']:
        raise ValueError('demo must run the exact original frozen fit executor identity')
    pair = a.read(study/'source_binding.json')['selection_source']['pair_id']
    protocol_path = study/'joint/protocol.json'
    if not protocol_path.exists(): raise ValueError('complete joint-fit protocol required')
    fit = {'status': 'fitted', 'label_semantics': 'independent_public_policy_fit', 'conversion_status': 'complete',
           'protocol': a.read(protocol_path), 'original_fit_executor_identity_sha256': digest(renderer.identity),
           'original_fit_artifacts': {name: {'path': str(study/name), 'sha256': a.sources.sha_file(study/name)}
               for name in ['witness_calls.json', 'witness_receipt.json', 'result.json', 'joint/protocol.json']},
           'scope': 'existing engineering witness; prior quality metrics are provenance, not admission'}
    destination = Path(args.out)
    candidate = a.build_candidate(source_set, pair, renderer, calls, destination, fit_record=fit)
    loaded = a.load_candidate(source_set, pair, renderer, destination)
    with np.load(study/'witness_pixels.npz', allow_pickle=False) as arrays:
        original_canonical_exact = np.array_equal(arrays['output'], loaded['output'])
    prior_native = a.read(study/'native_export_receipt.json')
    original_native_hash_exact = prior_native['output_sha256'] == candidate['native_output_sha256']
    if not original_canonical_exact or not original_native_hash_exact:
        raise ValueError('new sidecar did not reproduce original fitted canonical/native pixels')
    try:
        a.admit(source_set, pair, renderer, destination, release={}, training_registry={})
    except a.AdmissionError as error:
        admission = str(error)
    else: raise ValueError('engineering source was unexpectedly admitted')
    report = {'status': 'verified_diagnostic_only', 'pair_id': pair,
              'executor_identity_sha256': digest(renderer.identity), 'candidate_sha256': candidate['candidate_sha256'],
              'program_sha256': candidate['program_sha256'], 'model_calls': len(candidate['calls']),
              'model_json_bytes': len(a.canonical(candidate['calls'])), 'metrics': candidate['metrics'],
              'original_fitted_canonical_exact': original_canonical_exact,
              'original_fitted_native_hash_exact': original_native_hash_exact,
              'all_retained_native_xml_count': len(candidate['source']['all_native_xml_sha256']),
              'training_admission_refusal': admission, 'source_seal_index_sha256': candidate['source']['scope_seal_index_sha256'],
              'adapter_identity': a.adapter_identity(), 'training_launched': False}
    a.write(destination/'demo_report.json', report)
    print(a.canonical(report).decode(), flush=True)


if __name__ == '__main__': main()
