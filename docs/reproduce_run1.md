# Reproducing run 1

Run 1 is the editor described on the blog: six passes of SFT, then RL until update 7,845. This page says what each
step reads and which command ran it. The data is not released yet ([weights.md](weights.md)), so today this page
mainly says what you would need to train an editor on data of your own.

All commands run from the repository root through `uv run editor ...`, which runs run 1's own modules unchanged.

## 1. Training records (CPU)

The trainers never read photos and edit settings directly. A CPU step first compiles each photo pair into a record:
the photo prepared for Qwen3.5-4B, and every decision of the person's edit as the decoder would make it, stage by stage
(`run1/training/fast/cpu_capture.py`; `uv run editor capture --help`). Each record is checked by re-scoring the
original engine's own outputs at compile time.

- SFT: 96,841 training pairs and 4,929 validation pairs, each with six requests an LLM wrote for it. The requests for each
  pass are fixed in advance in "visit" files (`run1/training/fast/visits.py`): pass `k` of pair `p` uses one known
  request.
- RL: 251,032 photos with only the person's finished image (no edit settings), compiled without a program
  (`run1/training/fast/rl_capture.py`; `uv run editor rl-capture --help`), with the finished images ("finals") and
  the request labels the reward reads (`run1/training/fast/rl_labels.py`, `rl_finals.py`).

## 2. SFT

[configs/run1/sft.sh](../configs/run1/sft.sh): a 500-update decoder warm-up with the language model frozen, then six
passes of full fine-tuning (language model and decoder; the vision encoder stays frozen), gradient clip 1.0, a
200-update ramp and a linear decay to 10%. One 96 GB card, about 4 s per 64-photo update.

The loss is the negative log-likelihood of the person's recorded decisions, each stage group weighted equally.

## 3. Narrowing the start of RL

RL starts from a narrowed copy of the six-pass SFT editor, which is also the KL term's frozen reference
(`run1/training/fast/narrow.py`). Only the decoder's output layers change: each numeric value's sigma is multiplied by
a width, and each choice's logits are divided by one, so the policy samples closer to its most likely edit. Run 1's
widths came from a measurement before the run (`--amounts`, `--choices`, `--curve`).

## 4. RL

[configs/run1/rl.sh](../configs/run1/rl.sh), one stage of 1,000 updates at a time. Each update draws four edits for
each of 32 photos, renders them in a pool of 20 CPU workers, scores them, and takes a REINFORCE step with a
leave-one-out baseline. A KL term to the narrowed SFT editor (strength 0.25, scaled by each head's width) was on for
the first 2,000 updates and off after. A fixed "replay" set of people's own edits keeps a pull (0.25) toward them
throughout. Stops are automatic when the probes in `configs/run1/limits-full-run.json` drift too far.

### The reward

`run1/training/fast/reward/`. `formula.py` holds the arithmetic and `settings.json` every weight and threshold, each
with its status in our plan when run 1 ran (decided or placeholder). `configs/run1/overrides-full-run.json` holds the
values run 1 changed for the full run.

- **Closeness to the person's finished photo**, from CIEDE2000, FLIP and LPIPS, in units of the SFT editor's typical
  distance.
- **The measured effect**: the share of the request's measurable changes that the edit makes, measured on pixels with
  the same code that wrote the request labels (`reward/vendor/`).
- **The compliance judge's grade** (1 to 5), from H1b ([configs/run1/judge.sh](../configs/run1/judge.sh)).
- **The quality term**, gated by the other three.

### The quality term

Run 1 scored quality with Cwupid 1.2, a private photo-quality model, through `training.fast.scorers.trainer:load`.
Neither the model nor that loader is included. `configs/run1/rl.sh` uses `training.fast.scorers.public:load`
instead: the same judge, and a stand-in that gives every image the same quality scores. Every edit's quality gain is
then 0, so Q is 0.5 (`quality.unchanged_value`), and the paid quality term is 0.5 times the two gates: it still rewards
doing what was asked and staying near the person's edit, but no longer rewards a better-looking photo. For prompts that
ask for nothing in particular, which run 1 rewarded on quality alone, this changes training the most.

To use your own aesthetic model, give `UnchangedQuality` in `run1/training/fast/scorers/public.py` a `parts_for` that
returns, per image, one value for each name in `quality.part_weight` (higher is better).

## 5. The compliance judge

[configs/run1/judge.sh](../configs/run1/judge.sh). Qwen3.5-4B with LoRA rank 64 on its language layers, images at
256 pixels, a two-layer head on the last token's final hidden state giving one score z, four ordered cut points, an
ordinal loss plus a pairwise ranking loss with equal weights. Trained on 49,729 photo pairs, each with four plausible
requests and five deliberately wrong ones, starting from an earlier judge trained on requests graded by code.

## What is not reproducible

- **GPU runs are not bit-reproducible.** In run 1 the same seed gave different edits on the same card (bf16 and the
  FLA kernels' reduction order).
- **The quality model** (above).
- **The data**, until it is released.
