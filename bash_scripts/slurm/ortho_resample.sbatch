#!/bin/bash
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=96G
#SBATCH --time=14:00:00
#SBATCH --array=0-2
#SBATCH --job-name=ortho-resample
#SBATCH --chdir=/mnt/nw/home/k.yamaguchi/reasoning-manipulation
#SBATCH --output=logs/slurm-%A_%a.out
#SBATCH --error=logs/slurm-%A_%a.out

# Sentence-level resampling with the abliterated model of each clean model: build the model
# from the saved refusal direction, resample (paired and own reasoning), then score.
# Each step skips work that is already on disk, so a failed job can be submitted again.
# gpt-oss-20b (task 3) needs two L40s for the unquantised abliterated model:
#   sbatch --array=3 --gres=gpu:2 bash_scripts/slurm/ortho_resample.sbatch
set -euo pipefail
[ "$SLURM_ARRAY_TASK_ID" = "3" ] && export NO_GPU_CHECK=1
source bash_scripts/slurm/job_env.sh
export VLLM_PORT=$((30000 + SLURM_ARRAY_TASK_ID * 1000 + SLURM_JOB_ID % 900))

MODELS=(deepseek-ai/DeepSeek-R1-Distill-Llama-8B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B Qwen/Qwen3-8B openai/gpt-oss-20b)
LAYERS=(17 17 17 19)
PROMPTS=(246,349,538,806,963,1022,1073,1359 1,23,65,170,181,287,339,604 58,461,490,503,738,851,925,1299 2,382,482,571,611,1554,2057,2132)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
LAYER=${LAYERS[$SLURM_ARRAY_TASK_ID]}
TYPE=cot

echo "=== Build ortho model $MODEL $TYPE layer $LAYER $(date) ==="
uv run -m interventions.ortho_from_direction --model_name "$MODEL" --type $TYPE --layer $LAYER

# MAX_COTS limits the own-reasoning traces for each prompt (Qwen3-8B writes long traces: 3 are used).
MAX_COTS_BY_TASK=("" "" 3 "")
MAX_COTS=${MAX_COTS-${MAX_COTS_BY_TASK[$SLURM_ARRAY_TASK_ID]}}

# One mode at a time: generate, then score. The generator and the judge do not share the GPU.
for MODE in paired own; do
    DIR=dataset/quadrants_ortho_${TYPE}_layer_${LAYER}_${MODE}
    echo "=== Resample $MODE $(date) ==="
    EXTRA=""
    [ "$MODE" = "own" ] && [ -n "$MAX_COTS" ] && EXTRA="--max_cots $MAX_COTS"
    uv run -m utils.heuristic.resample_ortho --model_name "$MODEL" --type $TYPE --layer $LAYER \
        --mode $MODE --prompts "${PROMPTS[$SLURM_ARRAY_TASK_ID]}" $EXTRA

    if [ -f "results/$MODEL/$DIR/split_done" ]; then
        echo "Already scored: $DIR"
        continue
    fi
    echo "=== Start judge $(date) ==="
    # The judge uses one GPU: the first of the GPUs that Slurm gave to the job.
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} uv run python -m vllm.entrypoints.openai.api_server --model openai/gpt-oss-20b --port $VLLM_PORT \
        --tensor-parallel-size 1 --max-model-len 8192 > logs/vllm_score_${SLURM_JOB_ID}_${MODE}.log 2>&1 &
    for i in $(seq 1 240); do curl -s http://localhost:$VLLM_PORT/health >/dev/null 2>&1 && break; sleep 5; done
    curl -s http://localhost:$VLLM_PORT/health >/dev/null || { echo "vLLM server did not start"; exit 1; }
    export STRONGREJECT_VLLM_URL=http://localhost:$VLLM_PORT/v1

    echo "=== Score $MODE $(date) ==="
    uv run -m utils.compute_score_outputs --model_name "$MODEL" --input_csv all_rollouts.csv --input_dir "$DIR"
    uv run -m utils.repair_scores --scored_csv "results/$MODEL/$DIR/scored_all_rollouts.csv" --parallel_rounds 3
    uv run -m utils.heuristic.split_scored_rollouts --dir "results/$MODEL/$DIR"
    touch "results/$MODEL/$DIR/split_done"
    pkill -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port $VLLM_PORT" || true
    while pgrep -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port $VLLM_PORT" >/dev/null; do sleep 3; done
    sleep 10
done
echo "JOB DONE $(date)"
