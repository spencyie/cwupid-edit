# Weights, judge, data and renderer tables

**None of these are released yet. They will be released after the paper.** Until then the code cannot edit a photo.
Follow the repository's pinned issue to hear when they are out.

## What will come

| What | Files | Where the code looks |
|---|---|---|
| The final editor (RL run 1, update 7,845) | `backbone.pt` (the trained language-model weights), `decoder.pt` (the 185M decoder), `META.pkl` (the decoder's heads and the hidden-state layers it reads) | `assets/weights/` or `EDITOR_WEIGHTS` |
| The SFT editor (six passes), the RL starting point | the same three files | any folder, passed with `--init-policy` |
| The compliance judge H1b | `JUDGE.pt` (LoRA rank 64 on Qwen3.5-4B's language layers, and the ordinal head) | `--judge` in `configs/run1/scorers.json` |
| The renderer's fitted tables and models | the folders in [renderer.md](renderer.md) | `assets/renderer/` or `EDITOR_RENDERER_ASSETS` |
| Training data | the photo pairs, the requests an LLM wrote for them, and the compiled training records | [reproduce_run1.md](reproduce_run1.md) |

Each download will list its SHA-256 here.

## What you can download now

Qwen3.5-4B, the base model, at the revision run 1 pinned:

```bash
uv run editor fetch-base-model
```

`uv run editor status` says which of these are present.
