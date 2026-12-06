#!/usr/bin/env bash
# Run 1's six-pass SFT, as it ran on one 96 GB card (24-25 Nov 2026, code at commit 1c813622 of the private repository;
# the trainer in this repository is the later RL-run version, which keeps every option used here).
# DATA holds the compiled training records and the request visits (docs/reproduce_run1.md). Not released yet.
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA=${DATA:?folder with records-train, records-val, visits-train, visits-val}
OUT=${OUT:-runs/sft}
QWEN=${EDITOR_BASE_MODEL:-assets/qwen3.5-4b}
PIN=${EDITOR_PIN:-assets/qwen3.5-4b-pin}
OI=run1/engine/open_items
FLA=${EDITOR_FLA_PATH:+--fla-path $EDITOR_FLA_PATH}
COMMON="--records $DATA/records-train --request-visits $DATA/visits-train --model-dir $QWEN --pin-dir $PIN
        --open-items $OI $FLA --workers ${WORKERS:-6} --device cuda:0"
SETTINGS="--clip 1.0 --ramp-updates 200 --decay-to 0.1 --shuffle-seed 20261124"
EVAL="--eval-records $DATA/records-val --eval-visits $DATA/visits-val --eval-every 1514"
mkdir -p "$OUT"
# 1. Decoder warm-up: 500 updates with the language model frozen.
uv run editor sft $COMMON --stage warmup --passes 6 --max-updates 500 --shuffle-seed 20261123 \
    --save-decoder "$OUT/warm.pt" --out "$OUT/warm"
# 2. The action stage: six passes over the 96,841 training pairs, full fine-tuning of the language model and the decoder.
uv run editor sft $COMMON $SETTINGS $EVAL --stage action --passes 6 --init-decoder "$OUT/warm.pt" \
    --save-pass-ends "$OUT/pass-ends" --checkpoint-dir "$OUT/ckpt" --checkpoint-every 500 --resume --out "$OUT/action"
