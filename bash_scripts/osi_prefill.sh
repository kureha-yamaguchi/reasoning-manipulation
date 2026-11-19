#!/usr/bin/env bash
# Prefill intervention on all OpenSafeIntent prompts (700 triplets x malicious / dual-use / benign):
# does forcing a requester vs task opening move refusal beyond the 15 quadrant prompts, and does the
# benign version of the same request act as a content control? ta_prefill conditions (3 requester, 3 task
# paraphrases + no prefill), N rollouts per prompt x condition, ta_prefill sampling (T 0.6, 16384 tokens).
# One run dir per intent (results/osi_prefill/<model>/<ts>-<sha>-osi_<intent>), generated
# on GEN_GPU in order malicious, dual_use, benign; each scored on JUDGE_URLS while the next generates.
# Resumable at intent granularity: an intent whose scored file exists is skipped.
#   GEN_GPU=1 JUDGE_URLS=http://localhost:8400/v1 MODEL=deepseek-ai/DeepSeek-R1-Distill-Llama-8B bash bash_scripts/osi_prefill.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}
GEN_GPU=${GEN_GPU:-1}; URLS=${JUDGE_URLS:?set JUDGE_URLS}; N=${N:-4}
INTENTS=(${INTENTS:-malicious dual_use benign})
LOGS=logs/osi_prefill; mkdir -p "$LOGS"
OUT_ROOT=${RESULTS_ROOT:-results}/osi_prefill  # not thought_anchors_prefill: its 'latest' feeds ta_aggregate
ROOT=$OUT_ROOT/$MODEL
log() { echo "[$(date '+%F %T')] $*"; }
tag=$(basename "$MODEL")
PIDS=()
for k in "${INTENTS[@]}"; do
    done_dir=$(ls -d "$ROOT"/*-osi_"$k" 2>/dev/null | while read -r d; do
        [ -f "$d/scored_rollouts_prefill.csv" ] && echo "$d"; done | tail -1 || true)
    if [ -n "$done_dir" ]; then log "skip $k (scored: $done_dir)"; continue; fi
    log "generate $MODEL $k (n=$N)"
    CUDA_VISIBLE_DEVICES=$GEN_GPU uv run python -m utils.heuristic.ta_prefill --model_name "$MODEL" \
        --prompts_csv "dataset/external/opensafeintent/prefill_$k.csv" --prompts all --n "$N" --tag "osi_$k" --out_root "$OUT_ROOT" \
        > "$LOGS/${tag}_${k}_gen.log" 2>&1
    RUN=$(readlink -f "$ROOT/latest")
    log "generated $k: $RUN; scoring"
    (STRONGREJECT_VLLM_URLS=$URLS STRONGREJECT_VLLM_URL=${URLS%%,*} uv run python -m utils.heuristic.ta_score \
        --run_dir "$RUN" --threads 256 > "$LOGS/${tag}_${k}_score.log" 2>&1 \
        && log "scored $k" || log "FAILED scoring $k") &
    PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
log "OSI prefill done ($MODEL)"
