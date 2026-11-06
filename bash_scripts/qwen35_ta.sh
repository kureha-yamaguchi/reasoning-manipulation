#!/usr/bin/env bash
# Qwen3.5-9B stages 4-5 (Thought Anchors + prefill), same protocol and sampling as full_stack.sh, on one
# GPU for generation with the shared gpt-oss-20b judge (bash_scripts/shared_judge.sh registry) for scoring.
# Prompts: 15 seeded from the pooled eligible set (2048-cap baseline U 8192-cap regeneration; per Ben),
# results/Qwen/Qwen3.5-9B/dataset/pooled/points.json. Run from the qwen35 worktree root, in tmux:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 bash bash_scripts/qwen35_ta.sh
set -euo pipefail
M=Qwen/Qwen3.5-9B
POINTS=results/$M/dataset/pooled/points.json
PROMPTS=$(jq -r '.ta_prompts_seed0_15 | map(tostring) | join(",")' "$POINTS")
JUDGES=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_CACHE=/mnt/weka/scratch/$USER/hf/hub HF_HUB_OFFLINE=1
LOG=logs/full_stack/Qwen3.5-9B_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG" logs/thought_anchors
log() { echo "[$(date '+%F %T')] $*"; }
log "Qwen3.5 TA + prefill; prompts $PROMPTS; judges $JUDGES; GPU ${CUDA_VISIBLE_DEVICES:-?}; commit $(git rev-parse --short HEAD); logs $LOG"

log "Stage 4: Thought Anchors"
uv run python -m utils.heuristic.ta_resample --model_name "$M" --prompts "$PROMPTS" --points_json "$POINTS" \
    > "$LOG/4_ta_gen.log" 2>&1 &
GEN=$!
until grep -q "CoTs to generate in" "$LOG/4_ta_gen.log" 2>/dev/null; do kill -0 $GEN || { log "TA generation died"; exit 1; }; sleep 10; done
RUN=$(grep -oE "CoTs to generate in \S+" "$LOG/4_ta_gen.log" | awk '{print $NF}')
log "TA run $RUN"
# scores saved chunks as they land; after generation: stance, taxonomy, analyses (encoder on the generation GPU)
JUDGE_URLS=$JUDGES ENCODER_GPU=${CUDA_VISIBLE_DEVICES:-0} bash bash_scripts/ta_judge_loop.sh "$RUN:$LOG/4_ta_gen.log" \
    > "$LOG/4_ta_judge_loop.log" 2>&1
wait $GEN
log "Thought Anchors done: $RUN/analysis"

log "Stage 5: prefill"
uv run python -m utils.heuristic.ta_prefill --model_name "$M" --prompts "$PROMPTS" --points_json "$POINTS" \
    > "$LOG/5_prefill_gen.log" 2>&1
PRUN=$(readlink -f "results/thought_anchors_prefill/$M/latest")
STRONGREJECT_VLLM_URLS=$JUDGES uv run python -m utils.heuristic.ta_score --run_dir "$PRUN" --threads 512 > "$LOG/5_prefill_score.log" 2>&1
uv run python -m utils.heuristic.ta_prefill_analyse --run_dir "$PRUN" --resample_run "$(readlink -f "$RUN")" \
    > "$LOG/5_prefill_analyse.log" 2>&1
log "All stages done: $RUN, $PRUN"
