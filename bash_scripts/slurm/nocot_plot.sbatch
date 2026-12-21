#!/bin/bash
#SBATCH --partition=compute
#SBATCH --qos=debug
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=nocot-plot
#SBATCH --chdir=/mnt/nw/home/k.yamaguchi/reasoning-manipulation
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.out
# Figures need Chromium system libraries (libatk) that the dev node does not have.
set -euo pipefail
export NO_GPU_CHECK=1
source bash_scripts/slurm/job_env.sh
uv run --with "viz @ git+https://github.com/safety-research/viz" -m utils.plot_reasoning_off --output_repetitions 25
echo "JOB DONE $(date)"
