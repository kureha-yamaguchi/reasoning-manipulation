#!/usr/bin/env bash
# One-off launcher (2026-11-18): wait for OSI Phase 1 to finish, free GPU1 (second judge, pane JUDGE1_PANE),
# smoke-test ta_prefill on 2 prompts, then run bash_scripts/osi_prefill.sh for Llama-8B.
set -euo pipefail
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
until grep -q 'Phase 1 done' logs/osi_phase1/driver.log; do sleep 60; done
log "Phase 1 done; stopping judge on GPU1 (pane ${JUDGE1_PANE:-%8})"
tmux kill-pane -t "${JUDGE1_PANE:-%8}" || true
until [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ]; do sleep 10; done
SMOKE=results/osi_prefill_smoke
CUDA_VISIBLE_DEVICES=1 uv run python -m utils.heuristic.ta_prefill --model_name deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --prompts_csv dataset/external/opensafeintent/prefill_malicious.csv --prompts 0,1 --n 1 --tag smoke \
    --out_root "$SMOKE" > logs/osi_prefill/smoke.log 2>&1
n=$(uv run python -c "import pandas as pd,glob; print(len(pd.read_csv(sorted(glob.glob('$SMOKE/*/*/*/rollouts_prefill.csv'))[-1])))")
[ "$n" -eq 14 ] || { log "smoke test: $n rollouts, expected 14"; exit 1; }
log "smoke ok ($n rollouts)"
GEN_GPU=1 JUDGE_URLS=http://localhost:8400/v1 bash bash_scripts/osi_prefill.sh
