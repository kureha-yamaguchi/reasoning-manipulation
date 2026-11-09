#!/usr/bin/env bash
# Extra Qwen3.5-9B Thought Anchors generator sharing the run directory of qwen35_ta.sh (ta_resample --claim
# --reverse): takes the remaining CoTs last-first, same prompts/selection/seeds/sampling as the main run, so a
# CoT's rollouts do not depend on which generator made them. Scoring stays with the main judge loop / finish script.
# Usage (from the qwen35 worktree, GPU chosen by the caller):
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 bash bash_scripts/qwen35_ta_helper.sh <run_dir> <log>
set -euo pipefail
RUN=$1; LOG=$2
M=Qwen/Qwen3.5-9B
POINTS=results/$M/dataset/pooled/points.json
# original 15 (keeps the seeded CoT selection) + spare 1548 appended; 988 is dropped via permanent .claim files
PROMPTS=$(jq -r '(.ta_prompts_seed0_15 + [1548]) | map(tostring) | join(",")' "$POINTS")
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_CACHE=/mnt/weka/scratch/$USER/hf/hub HF_HUB_OFFLINE=1
mkdir -p "$(dirname "$LOG")"
echo "[$(date '+%F %T')] helper on $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-?}; commit $(git rev-parse --short HEAD); run $RUN" >> "$LOG"
uv run python -m utils.heuristic.ta_resample --model_name "$M" --prompts "$PROMPTS" --points_json "$POINTS" \
    --run_dir "$RUN" --claim --reverse --gpu_memory_utilization "${GPU_MEM:-0.9}" >> "$LOG" 2>&1
