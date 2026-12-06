# Guide for coding agents

This repository is the code of run 1 of a text-driven photo editor: Qwen3.5-4B plus a 185M decoder that predicts slider
values for 24 tools, trained by SFT and then RL, and a renderer that applies them. Read README.md first.

## Project structure

- `editor/`: the small command-line surface. `cli.py` (the `editor` command), `edit.py` (one photo, one request),
  `paths.py` (where everything is; puts run 1's code on the import path), `weights.py` (what must be downloaded).
- `run1/training/fast/`: run 1's trainers and model code, imported as `training.fast`. `train.py` is SFT,
  `rl_train.py` is RL, `decoder.py`/`batch.py`/`laws.py`/`sampler.py` are the batched decoder and its probability laws,
  `backbone.py` binds the FLA kernels, `pool.py` is the render pool, `reward/` is the reward (`formula.py` holds the
  arithmetic, `settings.json` every weight), `scorers/` loads the judge and the quality model for RL, `judge/` trains
  the compliance judge.
- `run1/engine/`: the renderer's translation layer (`translate.py`). `run1/engine/open_items/` holds the decoder
  (`policy_decoder_v1`), the action grammar and probability laws (`policy_probability_v1`, `action_units_v2`, ...), and
  the renderer (`recipe_renderer.py`, `jpath_fast.py`). These are imported as top-level modules.
- `configs/run1/`: run 1's settings and the exact commands it ran (`sft.sh`, `rl.sh`, `judge.sh`).
- `eval/`: the benchmark scoring scripts (`score_images.py`, `compare.py`).
- `docs/`: weights, renderer, reproducing run 1.
- `assets/`: downloads (weights, renderer tables, Qwen3.5-4B). Git ignores it.

**`run1/` is run 1's code as it ran.** Many modules hash their own source files and check those hashes, and some of
the renderer's pickled operators name module paths, so editing, renaming or moving a file under `run1/` can make it
refuse to run or stop matching run 1. Only change it with the tests passing before and after, and prefer adding new
code under `editor/`.

## Commands

- `uv sync`: install (Python 3.12, pinned by `uv.lock`).
- `uv run pytest -q`: the CPU tests. Tests that need the renderer's tables or a GPU skip when those are absent.
- `uv run editor --help`, `uv run editor status`.
- `uv run editor sft|rl|judge-train|judge-score|rescore|reward-check|capture|rl-capture ARGS`: run 1's modules; the
  arguments pass through unchanged. `--help` on each lists them.
- `uv run ruff check editor tests`: lint the new code (run 1's code is not linted).

## Downloads and settings

- Weights: `assets/weights/` or `EDITOR_WEIGHTS` (`backbone.pt`, `decoder.pt`, `META.pkl`). Not released yet.
- Renderer tables: `assets/renderer/` or `EDITOR_RENDERER_ASSETS`, in the layout in docs/renderer.md. Not released yet.
- Qwen3.5-4B: `assets/qwen3.5-4b/` (or `EDITOR_BASE_MODEL`) and its processor files in `assets/qwen3.5-4b-pin/` (or
  `EDITOR_PIN`); `uv run editor fetch-base-model` makes both. The pin folder must hold only the files in
  `configs/run1/pin/pin_receipt.json` plus the two receipts, as real files: run 1's code checks every byte.
- FLA kernels (optional, faster on GPU): `EDITOR_FLA_PATH`, or install `flash-linear-attention==0.6.0`.
- When something is missing, the code stops with a message saying what and where. Do not work around it with
  stand-in files: the editor would run but not be run 1's editor.

## Style and tests

- New code: Python 3.12, `from __future__ import annotations`, type hints, 4-space indent, ruff (line length 120).
- CPU tests must run without weights, renderer tables or a GPU; skip (not fail) when an optional resource is absent.
- Run 1's tests are `unittest` modules next to its code (`run1/training/fast/test_*.py`); pytest collects them.
- The judge's tests run in their own process (`tests/test_judge_suite.py`): the judge and the reward carry two vendored
  copies of the same measuring code under the same module names, and the reward refuses the wrong one. Keep it that way.

## Reproducing run 1

- Same commands, same settings: `configs/run1/`. The quality model differs (README, "What differs from run 1").
- GPU runs are not bit-reproducible: the same seed gave different edits on the same card in run 1.
- docs/reproduce_run1.md lists the data each step reads.

## Commits and pull requests

Short imperative subjects that name the area (`editor`, `run1`, `configs`, `docs`). Say which commands you ran.
