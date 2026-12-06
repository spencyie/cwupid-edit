#!/usr/bin/env bash
# The compliance judge run 1 kept, H1b (14-15 Nov 2026): Qwen3.5-4B with LoRA rank 64 on its language layers and a
# two-layer head on the last token's final hidden state, trained with an ordinal loss plus a pairwise ranking loss on
# photo pairs with requests written to be right or deliberately wrong. Images at 256 pixels.
#
#   H1   started from D2, an earlier judge trained the same way on requests graded by code, and ran toward the planned
#        23,759 updates; it collapsed after update 16,580, so its update-14,000 judge was kept.
#   H1b  continued H1 from update 14,000 with a gradient-norm clip of 1.0 and a learning rate falling linearly to 10%.
#
# The examples, the D2 starting judge and the folds are not released yet (docs/reproduce_run1.md).
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA=${DATA:?folder with EXAMPLES_train_H1.jsonl, PAIRS_D2.txt, FOLDS.jsonl.gz and the example images}
QWEN=${EDITOR_BASE_MODEL:-assets/qwen3.5-4b}
PIN=${EDITOR_PIN:-assets/qwen3.5-4b-pin}
OUT=${OUT:-runs/judge}
FLA=()
[[ -n "${EDITOR_FLA_PATH:-}" ]] && FLA=(--fla-path "$EDITOR_FLA_PATH")
TRAIN=(--examples "$DATA" --model-dir "$QWEN" --pin-dir "$PIN" --open-items run1/engine/open_items "${FLA[@]}"
       --image-edge 256 --micro-examples 24 --accumulate 2 --predict-heldout 0 --train-file EXAMPLES_train_H1.jsonl
       --crossfit "$DATA/FOLDS.jsonl.gz" --judge 0 --pairs-file "$DATA/PAIRS_D2.txt" --no-aux --seed cjudge-h1-20261115
       --save --save-every 500 --keep-every 2000)
# H1, from D2: one pass. --keep-every 2000 keeps JUDGE_u014000.pt, the judge H1b starts from. (Run 1's H1 collapsed
# after update 16,580 and was stopped at 20,000.)
uv run editor judge-train "${TRAIN[@]}" --init "$DATA/D2/JUDGE.pt" --out "$OUT/H1"
# H1b, the same pass continued from H1's update-14,000 judge
uv run editor judge-train "${TRAIN[@]}" --clip 1.0 --decay-to 0.1 --init "$OUT/H1/JUDGE_u014000.pt" --start-update 14000 \
    --out "$OUT/H1b"
