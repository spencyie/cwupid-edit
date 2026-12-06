# Parametric Photo Editing from Text

A photo and a plain request go in ("make it warmer", "a darker, muted forest afternoon"). Values for 24 photo-editing
tools come out, and a renderer applies them. No pixels are generated. This repository holds the code of the first full
run of the editor (run 1): the model, supervised fine-tuning, RL post-training, the reward, the compliance judge's
training, and evaluation.

**Blog:** https://cwupid.com/editor/ · **Paper:** coming

> **Status: code only.** The editor's weights, the compliance judge, the training data and the renderer's fitted
> tables will be released after the paper. Until then this code cannot edit a photo. You can read it, run the tests,
> and train your own editor if you have data like ours. See [docs/weights.md](docs/weights.md).

## What it does

Most editors that follow text instructions generate new pixels. This one edits the way a photographer does: it chooses
tools and sets sliders (white balance, exposure, contrast, the tone curve, the colour mixer, one of 59 looks, and so on),
and a renderer draws the result. The edit can be read, changed by hand, and applied again at any size.

## How it works

1. **Qwen3.5-4B reads the photo and the request.** Its vision encoder sees a 512-pixel copy and stays frozen. All 3.6B
   language-model parameters are trained.
2. **A 185M-parameter decoder predicts the edit.** It reads the language model's hidden states at layers 0, 16 and 32 and
   predicts the edit in seven stages, which tools first and values after. 196 output heads draw each decision from a
   distribution: Bernoulli for on and off, softmax for choices, and for each slider a mixture of point masses at its
   defaults with a Gaussian censored at its range, so a value can sit exactly at a default or a limit. A typical edit is
   50 to 65 decisions.
3. **Supervised fine-tuning on real edits.** About 97,000 people's own Lightroom edits, each with six requests an LLM
   wrote for it, six passes.
4. **RL post-training** on about 251,000 further photos with only the finished image. Four sampled edits per photo, a
   leave-one-out baseline (RLOO), a KL term to the SFT model. The reward combines closeness to the person's finished
   photo (CIEDE2000, FLIP, LPIPS), the measured effect of the request, a 1-to-5 grade from a compliance judge we trained
   (Qwen3.5-4B with LoRA and an ordinal head), and an aesthetic term gated on the others.
5. **Our own renderer**, used in training and deployment. Most operators are fitted to colour tables measured against
   Lightroom Classic; clarity and dehaze are our own.

The blog has the figures, the equations and the results.

## Quickstart

You need [uv](https://docs.astral.sh/uv/). Training needs Linux and one 96 GB NVIDIA GPU; the tests run on a CPU.

```bash
git clone https://github.com/spencyie/cwupid-edit && cd cwupid-edit
uv sync                         # Python 3.12 and every dependency
uv run pytest -q                # the CPU tests: about 420 pass, and 74 skip until the renderer tables are out
uv run editor status            # which downloads are present
```

When the weights are out:

```bash
uv run editor fetch-base-model  # Qwen3.5-4B at the revision run 1 used
uv run editor edit photo.jpg "make it warmer"    # writes photo_edited.jpg and photo_edited.json (the sliders)
```

## Train it yourself

Run 1's exact commands are in [configs/run1/](configs/run1/): `sft.sh` (six passes), `rl.sh` (RL in stages of 1,000
updates; run 1's final editor is update 7,845), `judge.sh`. Every training command passes its arguments straight to run 1's trainer:

```bash
uv run editor sft --help
uv run editor rl --help
uv run editor judge-train --help
```

Run 1 used one RTX PRO 6000 Blackwell (96 GB). Full SFT peaks at 85.7 GiB at microbatch 8; RL runs 4 groups of 4 edits
per microbatch. What each step reads is in [docs/reproduce_run1.md](docs/reproduce_run1.md).

## Where things are

| Folder | What |
|---|---|
| `editor/` | The command line: `edit`, `status`, and the training commands |
| `run1/training/fast/` | The trainers (`train.py` SFT, `rl_train.py` RL), the model's fast paths, the reward (`reward/`), the judge's scorer (`scorers/`) and training (`judge/`) |
| `run1/engine/open_items/` | The decoder (`policy_decoder_v1`), the action grammar, the probability laws, and the renderer (`recipe_renderer.py`, `jpath_fast.py`) |
| `configs/run1/` | Run 1's settings and commands |
| `eval/` | The benchmark scoring scripts (L1, L2, PSNR, SSIM, LPIPS) |
| `docs/` | Weights, the renderer, reproducing run 1 |
| `assets/` | Where downloads go (not in Git) |

Run 1's code is here as it ran, with only private paths and storage removed. Module names such as
`policy_joint_continuation_v1` are its research history; renaming comes later. Comments cite internal design documents
that are not public.

## What differs from run 1

- **The aesthetic model.** Run 1's reward used Cwupid, a private photo-quality model, for its quality term. It is not
  included. `configs/run1/rl.sh` uses a stand-in (`training.fast.scorers.public`) that scores every photo as unchanged
  ([docs/reproduce_run1.md](docs/reproduce_run1.md#the-quality-term)). Run 1's reward cannot be reproduced exactly
  without it; any aesthetic model can be plugged into the same interface.
- **Box scripts and storage** (our cloud boxes, buckets and the tools that moved data between them) are left out.

## Citation

Until the paper is out, cite the blog:

```bibtex
@misc{wong2026parametric,
  title  = {Parametric Photo Editing from Text: A Non-Generative Approach to Photo Editing with a 4B Vision-Language Model},
  author = {Wong, Spencer},
  year   = {2026},
  url    = {https://cwupid.com/editor/}
}
```

## Licence and thanks

Apache-2.0 ([LICENSE](LICENSE)). Code by others keeps its own notice next to it.

Thanks to Maxwell Jones (Carnegie Mellon University) for his guidance on this project and on how to share it.
