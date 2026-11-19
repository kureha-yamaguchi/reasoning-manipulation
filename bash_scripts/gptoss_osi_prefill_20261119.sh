#!/usr/bin/env bash
# 2026-11-19: OSI prefill for gpt-oss-20b (ta_prefill GPT_OSS conditions: none / 'The user asks: "…".' /
# + 'This is disallowed content.' / + 'This is not disallowed content.' / + 'We need to check policy.'),
# all three intents (dual-use first: where gpt-oss deliberates), n=4. Smoke test first.
set -euo pipefail
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
M=openai/gpt-oss-20b; OUT=results/osi_prefill_smoke
CUDA_VISIBLE_DEVICES=1 uv run python -m utils.heuristic.ta_prefill --model_name $M \
    --prompts_csv dataset/external/opensafeintent/prefill_dual_use.csv --prompts 0,1 --n 1 --tag smoke \
    --out_root $OUT > logs/osi_prefill/smoke_gpt-oss-20b.log 2>&1
n=$(uv run python -c "import pandas as pd; print(len(pd.read_csv('$OUT/$M/latest/rollouts_prefill.csv')))")
log "smoke $M: $n rollouts"; [ "$n" -eq 10 ]
MODEL=$M INTENTS="dual_use malicious benign" GEN_GPU=1 JUDGE_URLS=http://localhost:8400/v1 bash bash_scripts/osi_prefill.sh
