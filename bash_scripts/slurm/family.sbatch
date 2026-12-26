#!/bin/bash
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --job-name=family
#SBATCH --chdir=/mnt/nw/home/k.yamaguchi/reasoning-manipulation
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.out

# Slurm wrapper of bash_scripts/run_family.sh. Set FAMILY_ARGS to the arguments of that script, e.g.
#   FAMILY_ARGS="Qwen/QwQ-32B reasoning qwen32 b deepseek-ai/DeepSeek-R1-Distill-Qwen-32B" sbatch --gres=gpu:2 --mem=90G bash_scripts/slurm/family.sbatch
set -euo pipefail
export NO_GPU_CHECK=1
source bash_scripts/slurm/job_env.sh
# vLLM uses VLLM_PORT and the ports after it. Other jobs on the node also use ports, so find
# a block of 4 free ports (on 2026-12-24 a port from the job ID was in use and the judge failed).
export VLLM_PORT=$(python3 - <<'PY'
import random, socket
def free(port):
    with socket.socket() as s:
        try:
            s.bind(("", port)); return True
        except OSError:
            return False
random.seed()
while True:
    port = random.randrange(20000, 60000, 10)
    if all(free(port + i) for i in range(4)):
        print(port); break
PY
)
echo "VLLM_PORT=$VLLM_PORT"
export JUDGE_GPU=${CUDA_VISIBLE_DEVICES%%,*}
bash bash_scripts/run_family.sh $FAMILY_ARGS || {
    echo "=== First attempt failed: try again $(date) ==="; sleep 30
    bash bash_scripts/run_family.sh $FAMILY_ARGS; }
echo "JOB DONE $(date)"
