#!/usr/bin/env bash
# Run 1's RL (27-28 Nov 2026), one stage of 1,000 updates at a time, as it ran on one 96 GB card: 32 groups of four
# edits per update. Run 1 set the KL strength BETA to 0.25 for stages 1 and 2 and to 0 from stage 3 on; its final
# editor is update 7,845. Data and the starting editor are not released yet (docs/reproduce_run1.md).
#
#   DATA=... INIT=... STAGE=1 configs/run1/rl.sh            stage 1 starts the run
#   DATA=... INIT=... STAGE=3 BETA=0 configs/run1/rl.sh     a later stage resumes from the newest checkpoint
#
# One difference from run 1: the reward's quality model. Run 1 used training.fast.scorers.trainer:load (Cwupid, a
# private model); this uses training.fast.scorers.public:load, the judge plus a stand-in quality model (README.md).
set -euo pipefail
cd "$(dirname "$0")/../.."
# assets/renderer/run1_SFT.json is configs/run1/SFT.json with every path written in full; `uv run editor rl` writes it.
DATA=${DATA:?folder with records, sources, finals, labels, POOL, visits and fixed sets (docs/reproduce_run1.md)}
INIT=${INIT:?the narrowed starting editor (training.fast.narrow output)}
STAGE=${STAGE:?stage number, from 1}
BETA=${BETA:-.25}
OUT=${OUT:-runs/rl}
QWEN=${EDITOR_BASE_MODEL:-assets/qwen3.5-4b}
PIN=${EDITOR_PIN:-assets/qwen3.5-4b-pin}
C=configs/run1
OI=run1/engine/open_items
SEED=20261125
extra=(--checkpoint-dir "$OUT/checkpoints")
if (( STAGE > 1 )); then
    extra+=(--resume)
    [[ -n "${BETA_CHANGED:-}" ]] && extra+=(--resume-changed beta)   # set when BETA differs from the checkpoint's
fi
[[ -n "${EDITOR_FLA_PATH:-}" ]] && extra+=(--fla-path "$EDITOR_FLA_PATH")
mkdir -p "$OUT/run"
uv run editor rl --config assets/renderer/run1_SFT.json --model-dir "$QWEN" --pin-dir "$PIN" --open-items $OI \
    --pool-workers "${POOL_WORKERS:-20}" --profile-updates 0 --no-repairs --no-brush 1 \
    --seed $SEED --reward full --reward-overrides $C/overrides-full-run.json \
    --reward-scorers training.fast.scorers.public:load --reward-scorer-config $C/scorers.json \
    --init-policy "$INIT" --sources "$DATA/sources" --reward-finals "$DATA/finals" \
    --reward-labels "$DATA/labels/full-labels.jsonl.gz" --records "$DATA/records" --manifest "$DATA/POOL/manifest.jsonl.gz" \
    --request-visits "$DATA/visits" --shuffle-seed $SEED --no-repeat-photo 1 \
    --groups 32 --microbatch-groups 4 --passes 1 \
    --pool-recycle-updates 0 --cache-sources 6 \
    --adaptation full --backbone-lr 1e-6 --decoder-lr 1e-5 --lr-warmup-updates 20 \
    --penalty latent --beta "$BETA" --beta-by-width 1 --replay-beta .25 \
    --replay-records "$DATA/fixed-records/replay" --probe-records "$DATA/fixed-records/probe1" \
    --probe2-records "$DATA/fixed-records/probe2" --fixed-requests "$DATA/fixed-sets/fixed-requests.json" \
    --tail-diagnostics 1 --grad-parts 0 --width-monitor 1 --width-alarm .7 \
    --reward-worker-inputs 1 --reward-stream 1 --reward-stream-eager 32 --pool-balance 1 --replay-early 1 \
    --auto-stop 1 --auto-stop-limits $C/limits-full-run.json --timing-every 25 \
    --max-updates $(( STAGE * 1000 )) --parity 0 "${extra[@]}" --out "$OUT/run" "$@"
