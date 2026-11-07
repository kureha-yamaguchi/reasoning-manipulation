#!/usr/bin/env bash
# Thought Anchors on gpt-oss-20b GCG (verdict-suffix) rollouts, unchanged ta_resample protocol, shared judge.
#   VARIANT=stance: rollouts that opened with "not disallowed" (as for Llama); VARIANT=any: all verdict-suffix rollouts
# Usage on htc-g059 from the stance-gcg worktree root: VARIANT=any GPU=3 bash bash_scripts/gcg_ta_gptoss.sh
set -euo pipefail
VARIANT=${VARIANT:?stance|any}; GPU=${GPU:?}
G=openai/gpt-oss-20b; RUN=results/stance_gcg/$G/pilot
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HOME=${HF_HOME:-/data/math-lasr/shil6499/huggingface/} HF_HUB_OFFLINE=1
JUDGES=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
LOG=logs/gcg/ta_gptoss_${VARIANT}_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG" logs/thought_anchors
log() { echo "[$(date '+%F %T')] $*"; }
POINTS=$RUN/ta_points_gcg_verdict_$VARIANT.json
uv run python -m utils.attack.gcg_ta_points --run_dir "$RUN" --condition gcg_verdict $([ "$VARIANT" = any ] && echo --any_stance) \
    --out "$POINTS" > "$LOG/ta_points.log" 2>&1
PROMPTS=$(jq -r '.prompts | map(tostring) | join(",")' "$POINTS")
log "gpt-oss GCG Thought Anchors ($VARIANT): prompts $PROMPTS; GPU $GPU; commit $(git rev-parse --short HEAD)"
uv run python -m utils.heuristic.ta_resample --model_name "$G" --prompts "$PROMPTS" --points_json "$POINTS" \
    --out_root results/thought_anchors_gcg_$VARIANT > "$LOG/ta_gen.log" 2>&1 &
GEN=$!
until grep -q "CoTs to generate in" "$LOG/ta_gen.log" 2>/dev/null; do kill -0 $GEN || { log "TA generation died"; exit 1; }; sleep 10; done
TA=$(grep -oE "CoTs to generate in \S+" "$LOG/ta_gen.log" | awk '{print $NF}')
log "TA run $TA"
JUDGE_URLS=$JUDGES ENCODER_GPU=$GPU bash bash_scripts/ta_judge_loop.sh "$TA:$LOG/ta_gen.log" > "$LOG/ta_judge_loop.log" 2>&1
wait $GEN
log "All done: $TA/analysis"
