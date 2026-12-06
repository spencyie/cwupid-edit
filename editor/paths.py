"""Where everything is. Run 1's code lives in run1/ exactly as it ran; this module puts it on the import path.

run1/training/            the trainers, the reward and the scorers (imported as ``training.fast``)
run1/engine/              the renderer's translation layer (translate.py, xmp_edit.py, ...)
run1/engine/open_items/   the decoder, the action grammar and the renderer (imported as top-level modules)
configs/run1/             run 1's settings, with every path relative to the file
assets/                   what you download: renderer tables, base model files, weights (not in Git)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUN1 = REPO / 'run1'
ENGINE = RUN1 / 'engine'
OPEN_ITEMS = ENGINE / 'open_items'
CONFIGS = REPO / 'configs' / 'run1'
ASSETS = Path(os.environ.get('EDITOR_ASSETS', REPO / 'assets')).expanduser().resolve()
WEIGHTS = Path(os.environ.get('EDITOR_WEIGHTS', ASSETS / 'weights')).expanduser().resolve()
RENDERER_ASSETS = Path(os.environ.get('EDITOR_RENDERER_ASSETS', ASSETS / 'renderer')).expanduser().resolve()
BASE_MODEL = Path(os.environ.get('EDITOR_BASE_MODEL', ASSETS / 'qwen3.5-4b')).expanduser().resolve()
# The processor and tokenizer files only, as real files, with run 1's receipt (configs/run1/pin/): run 1's code refuses
# any other file in this folder and checks every byte against the receipt.
PIN = Path(os.environ.get('EDITOR_PIN', ASSETS / 'qwen3.5-4b-pin')).expanduser().resolve()
FLA_PATH = os.environ.get('EDITOR_FLA_PATH', '')


def setup() -> None:
    """Make run 1's modules importable the way its training box did (PYTHONPATH=code, then open_items first)."""
    for path in (str(ENGINE), str(RUN1), str(OPEN_ITEMS)):
        if path not in sys.path:
            sys.path.insert(0, path)
    if FLA_PATH and FLA_PATH not in sys.path:
        sys.path.append(FLA_PATH)


def subprocess_env(extra: dict | None = None) -> dict:
    """The environment for running one of run 1's modules with ``python -m``."""
    env = dict(os.environ)
    parts = [str(RUN1), str(ENGINE)] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
    env['PYTHONPATH'] = os.pathsep.join(parts)
    env.setdefault('HF_HUB_OFFLINE', '1')
    env.setdefault('TRANSFORMERS_OFFLINE', '1')
    env.update(extra or {})
    return env


RUNTIME_CONFIG = RENDERER_ASSETS / 'run1_SFT.json'


def write_renderer_config() -> Path:
    """Write run 1's runtime configs into assets/renderer/ with absolute paths, and return the main one
    (assets/renderer/run1_SFT.json, what --config and the editor read).

    Every path is written out in full the same way, because run 1's code compares some of them as text: the look
    tables' folder named by the renderer's config (FULL_TOOLBOX_CFG.json) must equal, character for character, the one
    named by RESOURCE_CONTROLS.json, or the editor refuses to start. The templates are in configs/run1/."""
    import json

    def full(value, base):
        path = Path(value)
        return str(path if path.is_absolute() else (base / path).resolve())

    toolbox = json.loads((CONFIGS / 'FULL_TOOLBOX_CFG.template.json').read_text())
    toolbox_path = RENDERER_ASSETS / 'FULL_TOOLBOX_CFG.json'
    toolbox_path.write_text(json.dumps({k: str(RENDERER_ASSETS / v) for k, v in toolbox.items()}, indent=1) + '\n')
    controls = json.loads((CONFIGS / 'RESOURCE_CONTROLS.json').read_text())
    controls['look_directory'] = str(RENDERER_ASSETS / 'looks/tables_v1')
    controls['census_paths'] = [str(RENDERER_ASSETS / 'looks' / Path(p).name) for p in controls['census_paths']]
    controls_path = RENDERER_ASSETS / 'RESOURCE_CONTROLS.json'
    controls_path.write_text(json.dumps(controls, indent=1) + '\n')
    config = json.loads((CONFIGS / 'SFT.json').read_text())
    for key in ('context_config', 'tool_contract'):
        config[key] = full(config[key], CONFIGS)
    config.update(native_config=str(toolbox_path), resource_controls=str(controls_path),
                  native_models=str(RENDERER_ASSETS / 'numeric/models'), native_colour_models=str(RENDERER_ASSETS / 'colour'),
                  model_dir=str(BASE_MODEL), pin_dir=str(PIN))
    RUNTIME_CONFIG.write_text(json.dumps(config, indent=1) + '\n')
    return RUNTIME_CONFIG
