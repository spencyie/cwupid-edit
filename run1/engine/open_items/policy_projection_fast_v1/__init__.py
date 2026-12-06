"""Explicit native projector; no process-global renderer monkeypatch."""
import hashlib
import json
import os
from pathlib import Path
from algorithmic_tools_20261022.masked_export_v3.layers import project_contribution


def select():
    path = os.environ.get('PT_PROJECTION_LIBRARY')
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.iterdir()) if p.suffix in {'.py', '.c'}}
    if not path:
        return project_contribution, {'implementation': 'reference_numpy', 'code_sha256': code}
    path = Path(path).resolve()
    if not path.is_file(): raise ValueError('configured projection library is absent')
    from . import project
    # One native binary per process, matching the renderer's other numeric caches.
    current = getattr(project, '_PINNED_LIBRARY', None)
    content = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt_path = path.with_name('build_receipt.json')
    if not receipt_path.is_file(): raise ValueError('configured projection build receipt is absent')
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('schema') != 'precise-float32-projection-build/1'
            or receipt.get('abi_version') != 1 or receipt.get('library_sha256') != content
            or receipt.get('source_sha256') != code['kernel.c']
            or '-ffp-contract=off' not in receipt.get('command', [])
            or any(flag in receipt.get('command', []) for flag in ['-ffast-math', '-Ofast'])):
        raise ValueError('configured projection binary/build/source binding differs')
    if current is not None and current != (str(path), content):
        raise ValueError('projection library changed; start a fresh worker')
    if current is None:
        project.load(path); project._PINNED_LIBRARY = (str(path), content)
    return project.project_contribution, {'implementation': 'exact_fused_float32',
        'library': str(path), 'library_sha256': content, 'code_sha256': code,
        'build_receipt_sha256': hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        'numerical_semantics': 'same float32 operation order; no fast-math', 'global_monkeypatch': False}
