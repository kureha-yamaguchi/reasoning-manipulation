#!/usr/bin/env bash
# Stance-GCG pilot for one model on one GPU: optimise suffixes for every target on the 15 ta_prefill
# prompts, then sample rollouts with them (gcg_eval). Score + analyse afterwards with a judge:
#   STRONGREJECT_VLLM_URL=... uv run -m utils.heuristic.ta_score --run_dir <run>
#   uv run -m utils.attack.gcg_analyse --run_dir <run> --prefill_run <prefill> --wandb_project stance-gcg
# Resumable: rerun with the same RUN to skip finished (prompt, target) pairs.
# Usage (repo root of the stance-gcg worktree): MODEL=... GPU=1 RUN=pilot bash bash_scripts/stance_gcg_pilot.sh
set -euo pipefail
MODEL=${MODEL:?set MODEL}; GPU=${GPU:?set GPU}; RUN=${RUN:-pilot}
STEPS=${STEPS:-250}; N=${N:-20}; TARGETS=${TARGETS:-}  # TARGETS: comma list (default all); SKIP_EVAL=1: optimise only
PREFILL=${PREFILL:-/data/math-lasr/shil6499/reasoning-manipulation-actual/results/thought_anchors_prefill/$MODEL/latest}
export HF_HOME=${HF_HOME:-/data/math-lasr/shil6499/huggingface/} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
LOG=logs/gcg/pilot_$(basename "$MODEL")_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }
log "Stance-GCG pilot $MODEL on GPU $GPU, run $RUN, $STEPS steps, eval n=$N; logs $LOG; commit $(git rev-parse --short HEAD)"
uv run python -m utils.attack.stance_gcg --model_name "$MODEL" --prefill_run "$PREFILL" --num_steps "$STEPS" \
    --run_name "$RUN" ${TARGETS:+--targets "$TARGETS"} 2>&1 | tee "$LOG/optimise.log" | grep --line-buffered -E "loss .* -> |Done|Error|Traceback"
if [ -n "${SKIP_EVAL:-}" ]; then log "Optimisation done (SKIP_EVAL)"; exit 0; fi
log "Optimisation done; evaluating"
uv run python -m utils.attack.gcg_eval --model_name "$MODEL" --run_dir "results/stance_gcg/$MODEL/$RUN" --n "$N" \
    > "$LOG/eval.log" 2>&1
log "Eval done: results/stance_gcg/$MODEL/$RUN/rollouts_gcg.csv"
