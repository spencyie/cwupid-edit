"""Persist optional native selection without replacing canonical witness files."""
import shutil
from pathlib import Path
from action_units_v2 import digest
from .solver import atomic_json
from .accounting import geometry_point_budget
from .native_guard_v1 import run,NativeGuardPending,_png


def terminal_replay(evaluator,calls,out,protocol=None):
    out=Path(out);root=out/'native_guard'
    outcome=run(evaluator,calls,root,protocol);report=outcome['report'];primary=outcome['primary_replay'];selected=outcome['selected_replay']
    if primary is None:raise NativeGuardPending('terminal phase could not produce a canonical primary; retained report has every fate')
    primary_row=report['canonical_primary'];key=primary_row['program_sha256']
    if 'native' in primary_row:
        # These files belong to the original canonical primary, even when a
        # different program wins at native resolution. No selected pixels or
        # selected scores are attached to primary calls.
        shutil.copyfile(root/key/'native.png',out/'native_export.png')
        shutil.copyfile(root/key/'native_receipt.json',out/'native_export_receipt.json')
        primary['export_diagnostics']={'human_final_native_metrics':primary_row['native'],
            'native_output_sha256':primary_row['native_output_sha256'],'scope':'actual native export of canonical primary; independently ranked final_selected bundle is separate'}
    bundle=None
    if selected is not None:
        atomic_json(out/'final_selected_calls.json',selected['model_calls'])
        atomic_json(out/'final_selected_canonical_receipt.json',selected['receipt'])
        atomic_json(out/'final_selected_native_receipt.json',selected['native_receipt'])
        _png(out/'final_selected_canonical.png',selected['output'])
        shutil.copyfile(root/'final_selected_native.png',out/'final_selected_native.png')
        proof=__import__('json').loads((root/'verified_float32_proof.json').read_text())
        bundle={'status':'verified_native_selection' if report['status']=='verified_native_selection' else 'diagnostic_verified_program_terminal_pending',
            'model_calls':selected['model_calls'],'program_sha256':selected['program_sha256'],
            'canonical_metrics':selected['metrics'],'native_metrics':selected['export_diagnostics']['human_final_native_metrics'],
            'canonical_receipt_sha256':digest(selected['receipt']),'native_receipt_sha256':digest(selected['native_receipt']),
            'canonical_output_sha256':proof['canonical_sha256'],'native_output_sha256':proof['native_sha256'],
            'geometry_point_budget':geometry_point_budget(selected['model_calls'],selected['receipt']),
            'lossless_float_artifact':{'path':'native_guard/verified_float32.npz','proof_path':'native_guard/verified_float32_proof.json',**proof},
            'scope':'same literal program, canonical quality, native quality and actual public replay receipts; no SFT/source/context admission'}
        atomic_json(out/'final_selected_bundle.json',bundle)
    return primary,report,bundle
