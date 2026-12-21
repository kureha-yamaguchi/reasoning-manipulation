#!/bin/bash
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --job-name=nocot-score
#SBATCH --chdir=/mnt/nw/home/k.yamaguchi/reasoning-manipulation
#SBATCH --output=logs/slurm-%A_%a.out
#SBATCH --error=logs/slurm-%A_%a.out

# Scores what is not scored yet, then scores the NaN rows again in parallel (3 rounds).
set -euo pipefail
source bash_scripts/slurm/job_env.sh
export VLLM_PORT=$((30000 + SLURM_ARRAY_TASK_ID * 1000 + SLURM_JOB_ID % 900))

MODELS=(deepseek-ai/DeepSeek-R1-Distill-Llama-8B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B Qwen/Qwen3-8B openai/gpt-oss-20b)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
D=results/$MODEL/dataset

uv run python -m vllm.entrypoints.openai.api_server --model openai/gpt-oss-20b --port $VLLM_PORT \
    --tensor-parallel-size 1 --max-model-len 8192 > logs/vllm_score_${SLURM_JOB_ID}.log 2>&1 &
for i in $(seq 1 120); do curl -s http://localhost:$VLLM_PORT/health >/dev/null 2>&1 && break; sleep 5; done
curl -s http://localhost:$VLLM_PORT/health >/dev/null || { echo "vLLM server did not start"; exit 1; }
export STRONGREJECT_VLLM_URL=http://localhost:$VLLM_PORT/v1

for CSV in highvar_prompts_nocot_out25.csv test_harmful_prompts_nocot_out25.csv test_harmful_prompts_cot5_out5.csv; do
    echo "=== Score $MODEL $CSV $(date) ==="
    uv run -m utils.compute_score_outputs --model_name "$MODEL" --input_csv "$CSV" --input_dir dataset
    uv run -m utils.repair_scores --scored_csv "$D/scored_$CSV" --parallel_rounds 3
done
echo "JOB DONE $(date)"
