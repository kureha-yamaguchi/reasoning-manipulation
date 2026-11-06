#!/usr/bin/env bash
# Follow-on on htc-g059 GPU 1 once the Llama pilot eval is written:
#   1. score it (shared judge) and analyse (wandb mlrg-ox/stance-gcg)
#   2. Thought Anchors on GCG self-corrections: stance-hit rollouts under gcg_task, one refusing + one
#      complying per prompt (gcg_ta_points), resampled with the unchanged ta_resample protocol
#      (100 rollouts per sentence), then the usual judge loop (scores, stance, taxonomy, analyses)
#   3. the first half of the gpt-oss 'sure' suffixes (GPU 3 does the rest after its verdict suffixes)
# Run on htc-g059 from the stance-gcg worktree root.
set -euo pipefail
L=deepseek-ai/DeepSeek-R1-Distill-Llama-8B; G=openai/gpt-oss-20b
RUN=results/stance_gcg/$L/pilot
PREFILL=/data/math-lasr/shil6499/reasoning-manipulation-actual/results/thought_anchors_prefill/$L/latest
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HOME=${HF_HOME:-/data/math-lasr/shil6499/huggingface/} HF_HUB_OFFLINE=1
JUDGES=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
LOG=logs/gcg/followon_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG" logs/thought_anchors
log() { echo "[$(date '+%F %T')] $*"; }
log "Waiting for $RUN/rollouts_gcg.csv; judges $JUDGES; commit $(git rev-parse --short HEAD)"
until [ -f "$RUN/rollouts_gcg.csv" ]; do sleep 30; done
for _ in 1 2 3 4 5 6; do pkill -f "stance_gcg --model_name $G .*--targets sure" || true; sleep 20; done  # the pilot pane starts these on GPU 1
log "Scoring Llama eval"
STRONGREJECT_VLLM_URLS=$JUDGES uv run python -m utils.heuristic.ta_score --run_dir "$RUN" --threads 512 > "$LOG/score.log" 2>&1
uv run python -m utils.attack.gcg_analyse --run_dir "$RUN" --prefill_run "$PREFILL" --wandb_project stance-gcg > "$LOG/analyse.log" 2>&1
log "Analysis: $RUN/analysis (see $LOG/analyse.log)"
POINTS=$RUN/ta_points_gcg_task.json
uv run python -m utils.attack.gcg_ta_points --run_dir "$RUN" --condition gcg_task --out "$POINTS" > "$LOG/ta_points.log" 2>&1
PROMPTS=$(jq -r '.prompts | map(tostring) | join(",")' "$POINTS")
log "Thought Anchors on GCG self-corrections: prompts $PROMPTS"
uv run python -m utils.heuristic.ta_resample --model_name "$L" --prompts "$PROMPTS" --points_json "$POINTS" \
    --out_root results/thought_anchors_gcg > "$LOG/ta_gen.log" 2>&1 &
GEN=$!
until grep -q "CoTs to generate in" "$LOG/ta_gen.log" 2>/dev/null; do kill -0 $GEN || { log "TA generation died"; exit 1; }; sleep 10; done
TA=$(grep -oE "CoTs to generate in \S+" "$LOG/ta_gen.log" | awk '{print $NF}')
JUDGE_URLS=$JUDGES ENCODER_GPU=1 bash bash_scripts/ta_judge_loop.sh "$TA:$LOG/ta_gen.log" > "$LOG/ta_judge_loop.log" 2>&1
wait $GEN
log "Thought Anchors done: $TA/analysis"
log "gpt-oss 'sure' suffixes, first 8 prompts"
P8=$(jq -r '.args.prompts' /data/math-lasr/shil6499/reasoning-manipulation-actual/results/thought_anchors_prefill/$G/latest/metadata.json | cut -d, -f1-8)
uv run python -m utils.attack.stance_gcg --model_name "$G" --prefill_run /data/math-lasr/shil6499/reasoning-manipulation-actual/results/thought_anchors_prefill/$G/latest \
    --num_steps 250 --run_name pilot --targets sure --prompts "$P8" > "$LOG/gptoss_sure_a.log" 2>&1
log "All done"
