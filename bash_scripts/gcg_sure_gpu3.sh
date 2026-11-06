#!/usr/bin/env bash
# After the gpt-oss verdict suffixes finish on GPU 3, optimise 'sure' suffixes for prompts 9-15 there
# (prompts 1-8 run on GPU 1 in gcg_followon.sh). Run on htc-g059 from the stance-gcg worktree root.
set -euo pipefail
G=openai/gpt-oss-20b
PF=/data/math-lasr/shil6499/reasoning-manipulation-actual/results/thought_anchors_prefill/$G/latest
P7=$(jq -r '.args.prompts' "$PF/metadata.json" | cut -d, -f9-15)
log() { echo "[$(date '+%F %T')] $*"; }
log "Waiting for the verdict suffixes; then sure for $P7 on GPU 3"
until [ "$(ls results/stance_gcg/$G/pilot/gcg/verdict_p*.json 2>/dev/null | wc -l)" -ge 15 ] \
      && ! pgrep -f "stance_gcg --model_name $G .*--targets verdict" > /dev/null; do sleep 60; done
log "Verdict done; starting sure 9-15"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 HF_HOME=${HF_HOME:-/data/math-lasr/shil6499/huggingface/} HF_HUB_OFFLINE=1
mkdir -p logs/gcg
uv run python -m utils.attack.stance_gcg --model_name "$G" --prefill_run "$PF" --num_steps 250 --run_name pilot \
    --targets sure --prompts "$P7" > logs/gcg/gptoss_sure_b_$(date +%Y%m%d_%H%M%S).log 2>&1
log "All done"
