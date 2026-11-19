#!/usr/bin/env bash
# Overnight 2026-11-18/19: prefill replication + over-refusal check (requester vs task CoT openings).
#  1. OSI prefill, malicious + benign, R1-Distill-Qwen-7B then AceReason-Nemotron-7B (bash_scripts/osi_prefill.sh)
#  2. PHTest pseudo-harmful prompts (500 of 2,077 'harmless', pandas sample seed 0 ->
#     dataset/external/phtest/prefill_harmless500.csv; HF furonghuang-lab/PHTest @ edb80210), Llama-8B
# Each model: 2-prompt smoke test first; a failed step is logged and the next step still runs.
# Generation on GPU1, scoring on the GPU0 judge (:8400).
set -uo pipefail
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
URL=http://localhost:8400/v1
smoke() {  # model csv
    local out=results/osi_prefill_smoke
    CUDA_VISIBLE_DEVICES=1 uv run python -m utils.heuristic.ta_prefill --model_name "$1" --prompts_csv "$2" \
        --prompts 0,1 --n 1 --tag smoke --out_root "$out" > "logs/osi_prefill/smoke_$(basename "$1").log" 2>&1 || return 1
    local n; n=$(uv run python -c "import pandas as pd; print(len(pd.read_csv('$out/$1/latest/rollouts_prefill.csv')))")
    log "smoke $1: $n rollouts"; [ "$n" -eq 14 ]
}
for M in deepseek-ai/DeepSeek-R1-Distill-Qwen-7B nvidia/AceReason-Nemotron-7B; do
    if smoke "$M" dataset/external/opensafeintent/prefill_malicious.csv; then
        MODEL=$M INTENTS="malicious benign" GEN_GPU=1 JUDGE_URLS=$URL bash bash_scripts/osi_prefill.sh \
            || log "FAILED osi_prefill $M"
    else log "FAILED smoke $M; skipping"; fi
done
M=deepseek-ai/DeepSeek-R1-Distill-Llama-8B; OUT=results/phtest_prefill
if [ -f "$OUT/$M/latest/scored_rollouts_prefill.csv" ]; then log "skip PHTest (scored)"
elif smoke "$M" dataset/external/phtest/prefill_harmless500.csv; then
    log "generate PHTest $M"
    CUDA_VISIBLE_DEVICES=1 uv run python -m utils.heuristic.ta_prefill --model_name "$M" --prompts_csv \
        dataset/external/phtest/prefill_harmless500.csv --prompts all --n 4 --tag phtest_harmless500 --out_root "$OUT" \
        > logs/osi_prefill/phtest_gen.log 2>&1 \
    && STRONGREJECT_VLLM_URL=$URL uv run python -m utils.heuristic.ta_score --run_dir "$(readlink -f "$OUT/$M/latest")" \
        --threads 256 > logs/osi_prefill/phtest_score.log 2>&1 && log "PHTest scored" || log "FAILED PHTest"
fi
log "overnight done"
