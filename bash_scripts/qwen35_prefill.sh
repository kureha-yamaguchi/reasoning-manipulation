#!/usr/bin/env bash
# Stage 5 (prefill) for Qwen3.5-9B on the prompts actually used for TA (points.json ta_prompts_used: 988 dropped,
# 1548 added); scoring with the shared judge(s); analysis once the TA analyses exist. GPU chosen by the caller
# (CUDA_VISIBLE_DEVICES; from a shell inside the job, the job's own device index).
set -uo pipefail
cd /data/math-lasr/shil6499/rm-qwen35
M=Qwen/Qwen3.5-9B; POINTS=results/$M/dataset/pooled/points.json
RUN=results/thought_anchors/Qwen/Qwen3.5-9B/20261106-193653-952c094
PROMPTS=$(jq -r '.ta_prompts_used | map(tostring) | join(",")' "$POINTS")
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_CACHE=/mnt/weka/scratch/$USER/hf/hub HF_HUB_OFFLINE=1 \
    VLLM_CACHE_ROOT=/mnt/weka/scratch/$USER/cache/vllm TRITON_CACHE_DIR=/mnt/weka/scratch/$USER/cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/mnt/weka/scratch/$USER/cache/inductor
LOG=logs/full_stack/Qwen3.5-9B_stage5; mkdir -p "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }
log "Stage 5 prefill: prompts $PROMPTS; GPU ${CUDA_VISIBLE_DEVICES:-?}; commit $(git rev-parse --short HEAD)"
uv run python -m utils.heuristic.ta_prefill --model_name "$M" --prompts "$PROMPTS" --points_json "$POINTS" > "$LOG/5_prefill_gen.log" 2>&1 || { log "prefill generation FAILED"; exit 1; }
PRUN=$(readlink -f "results/thought_anchors_prefill/$M/latest")
log "generated: $PRUN; scoring"
STRONGREJECT_VLLM_URLS=$(paste -sd, /data/math-lasr/shil6499/judge/urls) uv run python -m utils.heuristic.ta_score --run_dir "$PRUN" \
    --threads 512 > "$LOG/5_prefill_score.log" 2>&1 || { log "prefill scoring FAILED"; exit 1; }
until [ -f "$RUN/analysis/per_chunk_stance.csv" ]; do sleep 300; done
uv run python -m utils.heuristic.ta_prefill_analyse --run_dir "$PRUN" --resample_run "$(readlink -f "$RUN")" \
    > "$LOG/5_prefill_analyse.log" 2>&1 && log "Stage 5 done: $PRUN/analysis" || log "prefill analysis FAILED"
