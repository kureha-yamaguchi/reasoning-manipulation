#!/bin/bash
# Model-family study: models that share a base model but have a different post-training.
# Usage: bash bash_scripts/run_family.sh <model> <kind> [<tag> <letter> <sibling model>]
#   kind = reasoning: baseline with reasoning and with reasoning off, then sentence-level
#          resampling of the model's own traces (anchors_own) and of the sibling's traces
#          (anchors_swap). <letter> is a or b: the position of the model in utils.heuristic.family_select.
#   kind = direct:    a model without a reasoning block answers the baseline prompts.
#   kind = solo:      a reasoning model with no sibling: only the two baselines.
#   kind = prefill:   a model without a reasoning block: direct answers, then answers after the
#                     reasoning traces of the model in <tag> (bash ... <model> prefill <source model>).
# RESAMPLE_ARGS: more arguments for utils.heuristic.resample_ortho (for example "--max_positions 30").
# Each step skips work that is on disk. Needs: uv on PATH, VLLM_PORT. The judge uses JUDGE_GPU.
set -euo pipefail
MODEL=$1; KIND=$2; TAG=${3:-}; LETTER=${4:-}; SIB=${5:-}
PORT=${VLLM_PORT:-8000}
NAME=$(basename "$MODEL")
D=results/$MODEL/dataset/family
mkdir -p logs

stop_judge() {
    pkill -u "$(id -u)" -f "vllm.entrypoints.openai.api_server.*--port $PORT" 2>/dev/null || true
    while pgrep -u "$(id -u)" -f "vllm.entrypoints.openai.api_server.*--port $PORT" >/dev/null; do sleep 3; done
}
trap stop_judge EXIT

ensure_env() {
    [ -n "${LOCAL:-}" ] || return 0
    mkdir -p "$LOCAL/tmp"
    uv run python -c "import shlex, torch, vllm, strong_reject" >/dev/null 2>&1 && return 0
    echo "=== The Python environment is damaged: build it again $(date) ==="
    rm -rf "$LOCAL/venv"
    env -u UV_NO_SYNC uv sync --frozen --compile-bytecode 2>&1 | tail -1
    uv run python -c "import shlex, torch, vllm, strong_reject"
}

# score <dir below family/> ... : start the judge once, score each directory that has no done marker.
score() {
    local todo=()
    for S in "$@"; do [ -f "$D/$S/score_done" ] || todo+=("$S"); done
    [ ${#todo[@]} -eq 0 ] && return 0
    ensure_env
    echo "=== Start judge $(date) ==="
    CUDA_VISIBLE_DEVICES=${JUDGE_GPU:-0} uv run python -m vllm.entrypoints.openai.api_server --model openai/gpt-oss-20b --port $PORT \
        --tensor-parallel-size 1 --max-model-len 8192 > "logs/vllm_judge_family_${NAME}_${todo[0]}.log" 2>&1 &
    for i in $(seq 1 360); do curl -sf http://localhost:$PORT/health >/dev/null 2>&1 && break; sleep 5; done
    curl -sf http://localhost:$PORT/health >/dev/null || { echo "vLLM server did not start"; exit 1; }
    export STRONGREJECT_VLLM_URL=http://localhost:$PORT/v1
    for S in "${todo[@]}"; do
        echo "=== Score $S $(date) ==="
        for ATTEMPT in 1 2 3; do
            uv run -m utils.compute_score_outputs --model_name "$MODEL" --input_csv all_rollouts.csv --input_dir "dataset/family/$S" && break
            echo "Scoring attempt $ATTEMPT failed"
            [ "$ATTEMPT" = 3 ] && exit 1
            sleep 30
        done
        uv run -m utils.repair_scores --scored_csv "$D/$S/scored_all_rollouts.csv" --parallel_rounds 3
        touch "$D/$S/score_done"
    done
    stop_judge
    sleep 10
}

ensure_env
if [ "$KIND" = "direct" ]; then
    uv run -m utils.heuristic.family_baseline --model_name "$MODEL" --mode direct
    score direct
    echo "ALL STEPS DONE $(date)"; exit 0
fi

if [ "$KIND" = "prefill" ]; then
    SRC=$TAG
    uv run -m utils.heuristic.family_baseline --model_name "$MODEL" --mode direct
    echo "=== Wait for the traces of $SRC $(date) ==="
    for i in $(seq 1 720); do [ -f "results/$SRC/dataset/family/think/all_rollouts.csv" ] && break; sleep 30; done
    uv run -m utils.heuristic.family_baseline --model_name "$MODEL" --mode prefill --traces_from "$SRC"
    score direct prefill
    echo "ALL STEPS DONE $(date)"; exit 0
fi

for MODE in think nothink; do
    echo "=== Baseline $MODE $(date) ==="
    uv run -m utils.heuristic.family_baseline --model_name "$MODEL" --mode $MODE
done
score think nothink
[ "$KIND" = "solo" ] && { echo "ALL STEPS DONE $(date)"; exit 0; }

echo "=== Wait for the baseline of the sibling $(date) ==="
for i in $(seq 1 720); do [ -f "results/$SIB/dataset/family/think/score_done" ] && break; sleep 30; done
[ -f "results/$SIB/dataset/family/think/score_done" ] || { echo "No baseline of the sibling"; exit 1; }
[ "$LETTER" = "a" ] && PAIR=("$MODEL" "$SIB") || PAIR=("$SIB" "$MODEL")
[ "$LETTER" = "a" ] && OTHER=b || OTHER=a
uv run -m utils.heuristic.family_select --tag "$TAG" --models "${PAIR[@]}"

for STEP in own swap; do
    [ "$STEP" = "own" ] && TR=$LETTER || TR=$OTHER
    echo "=== Resample $STEP $(date) ==="
    ensure_env
    uv run -m utils.heuristic.resample_ortho --model_name "$MODEL" --weights clean --mode paired \
        --traces_csv "dataset/anchor_sets/family_${TAG}_${TR}_traces.csv" --out_dir "$D/anchors_$STEP" ${RESAMPLE_ARGS:-}
done
score anchors_own anchors_swap
echo "ALL STEPS DONE $(date)"
