#!/bin/bash
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --job-name=nocot-full
#SBATCH --chdir=/mnt/nw/home/k.yamaguchi/reasoning-manipulation
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.out

set -euo pipefail
source bash_scripts/slurm/job_env.sh

RERUN_CONTROL="${RERUN_CONTROL:-1}" START_PHASE="${START_PHASE:-1}" bash bash_scripts/run_nocot.sh

# The control was regenerated: keep it apart from the paper's files, then plot again
for M in deepseek-ai/DeepSeek-R1-Distill-Llama-8B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B Qwen/Qwen3-8B openai/gpt-oss-20b; do
    D=results/$M/dataset
    for F in test_harmful_prompts_cot5_out5 scored_test_harmful_prompts_cot5_out5; do
        [ -f "$D/$F.csv" ] && mv "$D/$F.csv" "$D/${F}_rerun.csv"
    done
done
uv run --with "viz @ git+https://github.com/safety-research/viz" -m utils.plot_reasoning_off --output_repetitions 25
echo "JOB DONE $(date)"
