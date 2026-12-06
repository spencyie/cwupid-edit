"""What the editor needs that is not in this repository, and a plain message when it is missing.

The editor's weights, the compliance judge and the training data will be released after the paper. The renderer's
fitted tables and models will be released with the weights. Until then this code cannot edit a photo. The file
names below are the ones the code expects, so the loader is ready on the day. See docs/weights.md.
"""
from __future__ import annotations

from pathlib import Path

from . import paths

NOT_RELEASED = ('The editor\'s weights are not released yet; they will follow the paper. '
                'See docs/weights.md.')

# What run 1 saved for each checkpoint (stage-08 is the final editor, update 7,845).
EDITOR_FILES = ('backbone.pt', 'decoder.pt', 'META.pkl')
# The renderer's fitted operators, in the layout configs/run1/ points to (docs/renderer.md).
RENDERER_DIRS = ('xtools', 'jpath/models_final', 'jpath/ops_v2', 'numeric/models', 'tone_nets', 'looks/tables_v1',
                 'colour')
# Qwen3.5-4B at the revision run 1 pinned (configs/run1/CONTEXT_CONFIG.json), and its processor folder (configs/run1/pin/).
BASE_MODEL_FILES = ('config.json',)
PIN_FILES = ('pin_receipt.json', 'model_metadata_at_pin.json', 'tokenizer.json', 'preprocessor_config.json')


def missing_editor(weights: Path = paths.WEIGHTS) -> list[str]:
    return [str(weights / name) for name in EDITOR_FILES if not (weights / name).exists()]


def missing_renderer(root: Path = paths.RENDERER_ASSETS) -> list[str]:
    return [str(root / name) for name in RENDERER_DIRS if not (root / name).exists()]


def missing_base_model(root: Path = paths.BASE_MODEL) -> list[str]:
    missing = [str(root / name) for name in BASE_MODEL_FILES if not (root / name).exists()]
    return missing + [str(paths.PIN / name) for name in PIN_FILES if not (paths.PIN / name).exists()]


def require_all() -> None:
    """Stop with one clear message if anything the editor needs is absent."""
    lines = []
    if missing_editor():
        lines.append('No weights found in %s. %s' % (paths.WEIGHTS, NOT_RELEASED))
    if missing_renderer():
        lines.append('No renderer tables found in %s. They will be released with the weights.' % paths.RENDERER_ASSETS)
    if missing_base_model():
        lines.append('No Qwen3.5-4B files found in %s. Run `uv run editor fetch-base-model`.' % paths.BASE_MODEL)
    if lines:
        raise SystemExit('\n'.join(lines))
