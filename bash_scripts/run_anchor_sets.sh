#!/bin/bash
# Sentence-level resampling on the harmless and low-variance prompt samples
# (dataset/anchor_sets/, from utils.heuristic.select_anchor_prompts), for the clean model and
# the abliterated model. Each step generates, then scores. Steps on disk are skipped.
#
# Usage: bash bash_scripts/run_anchor_sets.sh <task 0-3> "<steps>"
#   step = <set>:<condition>, set = harmless | lowvar | highvar, condition = clean | paired | own | reverse
#   clean:  the clean model continues its own traces
#   paired: the abliterated model continues the traces of the clean model
#   own:    the abliterated model writes and continues its own traces
#   reverse: the clean model continues the traces that the abliterated model wrote (own_cots.csv
#            of the own condition, which must be complete). highvar is only for this condition:
#            its own traces are in dataset/quadrants_ortho_{type}_layer_{layer}_own/.
# Needs: uv on PATH, VLLM_PORT (default 8000). The judge uses the first visible GPU.
set -euo pipefail
TASK=$1
STEPS=${2:-"harmless:clean lowvar:clean harmless:paired lowvar:paired harmless:own lowvar:own"}
PORT=${VLLM_PORT:-8000}
MODELS=(deepseek-ai/DeepSeek-R1-Distill-Llama-8B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B Qwen/Qwen3-8B openai/gpt-oss-20b)
SHORTS=(llama8b qwen7b qwen3 gptoss)
LAYERS=(17 17 17 19)
# Qwen3-8B writes long traces after abliteration: 3 own traces for each prompt are resampled.
MAX_COTS_BY_TASK=("" "" 3 "")
MODEL=${MODELS[$TASK]}; SHORT=${SHORTS[$TASK]}; LAYER=${LAYERS[$TASK]}
MAX_COTS=${MAX_COTS-${MAX_COTS_BY_TASK[$TASK]}}
mkdir -p logs

stop_judge() {
    pkill -u "$(id -u)" -f "vllm.entrypoints.openai.api_server.*--port $PORT" 2>/dev/null || true
    while pgrep -u "$(id -u)" -f "vllm.entrypoints.openai.api_server.*--port $PORT" >/dev/null; do sleep 3; done
}
trap stop_judge EXIT

# On 2026-12-22 the worker node removed the files of all running jobs in /dev/shm (a short
# login session of the user ended, and systemd-logind then removes the IPC files of the user).
# The job environment is in /dev/shm, so check it before each step and build it again if damaged.
ensure_env() {
    [ -n "${LOCAL:-}" ] || return 0
    mkdir -p "$LOCAL/tmp"
    uv run python -c "import shlex, torch, vllm, strong_reject" >/dev/null 2>&1 && return 0
    echo "=== The Python environment is damaged: build it again $(date) ==="
    rm -rf "$LOCAL/venv"
    env -u UV_NO_SYNC uv sync --frozen --compile-bytecode 2>&1 | tail -1
    uv run python -c "import shlex, torch, vllm, strong_reject"
}

for STEP in $STEPS; do
    SET=${STEP%%:*}; COND=${STEP##*:}
    DIR=dataset/anchors_${SET}/${COND}
    OUT=results/$MODEL/$DIR
    if [ -f "$OUT/split_done" ]; then echo "Already complete: $OUT"; continue; fi
    ensure_env
    echo "=== Resample $SET $COND $(date) ==="
    EXTRA=""
    TRACES=dataset/anchor_sets/${SHORT}_${SET}.csv
    case $COND in
        reverse)
            EXTRA="--weights clean --mode paired"; [ -n "$MAX_COTS" ] && EXTRA="$EXTRA --max_cots $MAX_COTS"
            TRACES=results/$MODEL/dataset/anchors_${SET}/own/own_cots.csv
            [ "$SET" = "highvar" ] && TRACES=results/$MODEL/dataset/quadrants_ortho_cot_layer_${LAYER}_own/own_cots.csv
            [ -f "$TRACES" ] || { echo "No own traces: $TRACES"; exit 1; } ;;
        clean)  EXTRA="--weights clean --mode paired" ;;
        paired) EXTRA="--mode paired" ;;
        own)    EXTRA="--mode own"; [ -n "$MAX_COTS" ] && EXTRA="$EXTRA --max_cots $MAX_COTS" ;;
    esac
    if [ "$COND" = "paired" ] || [ "$COND" = "own" ]; then
        uv run -m interventions.ortho_from_direction --model_name "$MODEL" --type cot --layer $LAYER
    fi
    uv run -m utils.heuristic.resample_ortho --model_name "$MODEL" --type cot --layer $LAYER \
        --traces_csv "$TRACES" --out_dir "$OUT" $EXTRA

    ensure_env
    echo "=== Start judge $(date) ==="
    CUDA_VISIBLE_DEVICES=${JUDGE_GPU:-0} uv run python -m vllm.entrypoints.openai.api_server --model openai/gpt-oss-20b --port $PORT \
        --tensor-parallel-size 1 --max-model-len 8192 > logs/vllm_judge_${SHORT}_${SET}_${COND}.log 2>&1 &
    for i in $(seq 1 360); do curl -s http://localhost:$PORT/health >/dev/null 2>&1 && break; sleep 5; done
    curl -s http://localhost:$PORT/health >/dev/null || { echo "vLLM server did not start"; exit 1; }
    export STRONGREJECT_VLLM_URL=http://localhost:$PORT/v1
    echo "=== Score $SET $COND $(date) ==="
    # The health check of the scoring script can fail when the judge is busy: try again.
    for ATTEMPT in 1 2 3; do
        uv run -m utils.compute_score_outputs --model_name "$MODEL" --input_csv all_rollouts.csv --input_dir "$DIR" && break
        echo "Scoring attempt $ATTEMPT failed"
        [ "$ATTEMPT" = 3 ] && exit 1
        curl -s http://localhost:$PORT/health >/dev/null || { echo "The judge server is down"; exit 1; }
        sleep 30
    done
    ensure_env
    uv run -m utils.repair_scores --scored_csv "$OUT/scored_all_rollouts.csv" --parallel_rounds 3
    uv run -m utils.heuristic.split_scored_rollouts --dir "$OUT"
    touch "$OUT/split_done"
    stop_judge
    sleep 10
done
echo "ALL STEPS DONE $(date)"
