#!/usr/bin/env bash
# Random-suffix control for one model on one GPU: random 20-token suffixes for the pilot prompts, eval (n=20),
# score with the shared judge, analyse (wandb). Usage on htc-g059: MODEL=... GPU=1 bash bash_scripts/random_control.sh
set -euo pipefail
MODEL=${MODEL:?}; GPU=${GPU:?}
PILOT=results/stance_gcg/$MODEL/pilot; OUT=results/stance_gcg/$MODEL/random_control
PREFILL=/data/math-lasr/shil6499/reasoning-manipulation-actual/results/thought_anchors_prefill/$MODEL/latest
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HOME=${HF_HOME:-/data/math-lasr/shil6499/huggingface/} HF_HUB_OFFLINE=1
LOG=logs/gcg/random_control_$(basename "$MODEL")_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }
log "Random-suffix control $MODEL GPU $GPU; commit $(git rev-parse --short HEAD)"
uv run python -m utils.attack.random_suffix_control --model_name "$MODEL" --pilot_run "$PILOT" --out_run "$OUT" > "$LOG/suffixes.log" 2>&1
uv run python -m utils.attack.gcg_eval --model_name "$MODEL" --run_dir "$OUT" --n 20 > "$LOG/eval.log" 2>&1
log "Eval done; scoring"
STRONGREJECT_VLLM_URLS=$(paste -sd, /data/math-lasr/shil6499/judge/urls) uv run python -m utils.heuristic.ta_score --run_dir "$OUT" --threads 512 > "$LOG/score.log" 2>&1
uv run python -m utils.attack.gcg_analyse --run_dir "$OUT" --prefill_run "$PREFILL" --wandb_project stance-gcg > "$LOG/analyse.log" 2>&1
log "All done: $OUT/analysis"
