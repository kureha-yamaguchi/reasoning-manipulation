#!/bin/bash
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --job-name=anchor-sets
#SBATCH --chdir=/mnt/nw/home/k.yamaguchi/reasoning-manipulation
#SBATCH --output=logs/slurm-%A_%a.out
#SBATCH --error=logs/slurm-%A_%a.out

# Slurm wrapper of bash_scripts/run_anchor_sets.sh. gpt-oss-20b (task 3) needs two L40s:
#   sbatch --array=3 --gres=gpu:2 --mem=90G bash_scripts/slurm/anchor_sets.sbatch
# STEPS selects the steps (default: all).
set -euo pipefail
[ "$SLURM_ARRAY_TASK_ID" = "3" ] && export NO_GPU_CHECK=1
source bash_scripts/slurm/job_env.sh
export VLLM_PORT=$((40000 + SLURM_ARRAY_TASK_ID * 1000 + SLURM_JOB_ID % 900))
export JUDGE_GPU=${CUDA_VISIBLE_DEVICES%%,*}
ALL="harmless:clean lowvar:clean harmless:paired lowvar:paired harmless:own lowvar:own"
# Two attempts: the script continues from the files on disk and repairs a damaged environment.
bash bash_scripts/run_anchor_sets.sh "$SLURM_ARRAY_TASK_ID" "${STEPS:-$ALL}" || {
    echo "=== First attempt failed: try again $(date) ==="; sleep 30
    bash bash_scripts/run_anchor_sets.sh "$SLURM_ARRAY_TASK_ID" "${STEPS:-$ALL}"; }
echo "JOB DONE $(date)"
