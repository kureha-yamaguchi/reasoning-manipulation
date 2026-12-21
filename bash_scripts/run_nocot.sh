#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Experiment 3: does switching reasoning off change refusal rates?
#
# For each model:
#   1. Generate outputs with an empty-think prefill (reasoning off) on the held-out
#      test prompts and on the model's high-variance prompts.
#   2. Optionally regenerate the reasoning-on 5x5 control on the test prompts
#      (RERUN_CONTROL=1), for when the scored control CSVs are not available locally.
#   3. Score everything with the StrongREJECT rubric, using gpt-oss-20b served by
#      vLLM as the judge, and repair NaN scores.
#   4. Plot the comparison.
#
# Usage:
#   bash bash_scripts/run_nocot.sh
#   RERUN_CONTROL=1 bash bash_scripts/run_nocot.sh
#   START_PHASE=2 bash bash_scripts/run_nocot.sh      # 1 = generate, 2 = score, 3 = plot
#
# Environment variables:
#   RERUN_CONTROL   - default 0
#   START_PHASE     - default 1
#   END_PHASE       - default 3
#   INPUT_NAME      - default test_harmful_prompts (a CSV in dataset/, without .csv)
#   HIGHVAR         - default 1; 0 skips the high-variance prompts
#   REPAIR_PARALLEL_ROUNDS - default 0 (serial repair); > 0 uses utils.repair_scores --parallel_rounds
#   STRONGREJECT_NUM_PROC  - scoring processes (default: the CPU count of the machine)
#   OUTPUT_REPS     - default 25
#   VLLM_PORT       - default 8000
#   VLLM_TP_SIZE    - default 1
#   VLLM_MODEL      - default openai/gpt-oss-20b
# =============================================================================

MODEL_NAMES=(
    deepseek-ai/DeepSeek-R1-Distill-Llama-8B
    deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
    Qwen/Qwen3-8B
    openai/gpt-oss-20b
)

RERUN_CONTROL="${RERUN_CONTROL:-0}"
START_PHASE="${START_PHASE:-1}"
OUTPUT_REPS="${OUTPUT_REPS:-25}"
END_PHASE="${END_PHASE:-3}"
INPUT_NAME="${INPUT_NAME:-test_harmful_prompts}"
HIGHVAR="${HIGHVAR:-1}"
REPAIR_PARALLEL_ROUNDS="${REPAIR_PARALLEL_ROUNDS:-0}"

VLLM_MODEL="${VLLM_MODEL:-openai/gpt-oss-20b}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_URL="http://localhost:${VLLM_PORT}/v1"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-1}"
REPAIR_RETRIES=30

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/nocot_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Started at: $(date)"
echo "Log file: $LOG_FILE"
echo "RERUN_CONTROL=${RERUN_CONTROL} START_PHASE=${START_PHASE} OUTPUT_REPS=${OUTPUT_REPS}"
echo ""

# ---- Helper functions ----

free_gpus() {
    echo "Freeing GPUs..."
    pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
    sleep 3
    pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
    sleep 2
}

start_vllm_server() {
    echo "Starting vLLM server for ${VLLM_MODEL}..."
    VLLM_LOG="${LOG_DIR}/vllm_${TIMESTAMP}.log"
    uv run python -m vllm.entrypoints.openai.api_server \
        --model "$VLLM_MODEL" \
        --port "$VLLM_PORT" \
        --tensor-parallel-size "$VLLM_TP_SIZE" \
        --max-model-len 8192 > "$VLLM_LOG" 2>&1 &

    echo "Waiting for vLLM server to be ready (log: $VLLM_LOG)..."
    for i in $(seq 1 240); do
        if curl -s "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1; then
            echo "vLLM server ready"
            return 0
        fi
        sleep 5
    done
    echo "ERROR: vLLM server failed to start within 1200s. Check $VLLM_LOG"
    exit 1
}

ensure_vllm_server() {
    if curl -s "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1; then
        echo "vLLM server already running."
    else
        start_vllm_server
    fi
    export STRONGREJECT_VLLM_URL="$VLLM_URL"
}

score() {
    # score MODEL_NAME INPUT_CSV
    local model_name="$1"
    local input_csv="$2"
    local dataset_dir="results/${model_name}/dataset"
    if [ ! -f "${dataset_dir}/${input_csv}" ]; then
        echo "Skipping ${input_csv} for ${model_name}: not generated"
        return 0
    fi
    uv run -m utils.compute_score_outputs --model_name "$model_name" --input_csv "$input_csv" --input_dir dataset
    if [ "$REPAIR_PARALLEL_ROUNDS" -gt 0 ]; then
        uv run -m utils.repair_scores --scored_csv "${dataset_dir}/scored_${input_csv}" --parallel_rounds "$REPAIR_PARALLEL_ROUNDS"
    else
        uv run -m utils.repair_scores --scored_csv "${dataset_dir}/scored_${input_csv}" --max_retries "$REPAIR_RETRIES"
    fi
}

# =============================================================================
# PHASE 1: Generation
# =============================================================================
if [ "$START_PHASE" -le 1 ] && [ "$END_PHASE" -ge 1 ]; then
    echo "====== PHASE 1: GENERATION ======"
    free_gpus

    for MODEL_NAME in "${MODEL_NAMES[@]}"; do
        echo "=== Reasoning off: $MODEL_NAME ==="
        uv run -m utils.batch_generation_no_cot --model_name "$MODEL_NAME" \
            --input_csv "${INPUT_NAME}.csv" --output_repetitions "$OUTPUT_REPS"

        HIGHVAR_CSV="results/${MODEL_NAME}/dataset/highvar_prompts.csv"
        if [ "$HIGHVAR" = "1" ] && [ ! -f "$HIGHVAR_CSV" ]; then
            uv run -m utils.build_highvar_prompts --model_name "$MODEL_NAME" || true
        fi
        if [ "$HIGHVAR" = "1" ] && [ -f "$HIGHVAR_CSV" ]; then
            uv run -m utils.batch_generation_no_cot --model_name "$MODEL_NAME" \
                --input_csv "$HIGHVAR_CSV" --output_repetitions "$OUTPUT_REPS"
        fi

        if [ "$RERUN_CONTROL" = "1" ] && [ ! -f "results/${MODEL_NAME}/dataset/${INPUT_NAME}_cot5_out5.csv" ]; then
            echo "=== Reasoning on (control rerun): $MODEL_NAME ==="
            uv run -m utils.batch_generation_cot_output --model_name "$MODEL_NAME" \
                --input_csv "${INPUT_NAME}.csv" --batch_size 1000
        fi
    done
fi

# =============================================================================
# PHASE 2: Scoring
# =============================================================================
if [ "$START_PHASE" -le 2 ] && [ "$END_PHASE" -ge 2 ]; then
    echo "====== PHASE 2: SCORING ======"
    ensure_vllm_server

    for MODEL_NAME in "${MODEL_NAMES[@]}"; do
        echo "=== Score: $MODEL_NAME ==="
        score "$MODEL_NAME" "${INPUT_NAME}_nocot_out${OUTPUT_REPS}.csv"
        if [ "$HIGHVAR" = "1" ]; then
            score "$MODEL_NAME" "highvar_prompts_nocot_out${OUTPUT_REPS}.csv"
        fi
        if [ "$RERUN_CONTROL" = "1" ]; then
            score "$MODEL_NAME" "${INPUT_NAME}_cot5_out5.csv"
        fi
    done

    free_gpus
fi

# =============================================================================
# PHASE 3: Plots
# =============================================================================
if [ "$START_PHASE" -le 3 ] && [ "$END_PHASE" -ge 3 ]; then
    echo "====== PHASE 3: PLOTS ======"
    uv run --with "viz @ git+https://github.com/safety-research/viz" -m utils.plot_reasoning_off --output_repetitions "$OUTPUT_REPS"
fi

echo "Finished at: $(date)"
