#!/usr/bin/env bash
# Persistent StrongREJECT judge (gpt-oss-20b, vLLM) shared across subprojects and nodes.
# Serves on all interfaces; once healthy, registers http://<host>:<port>/v1 in $REGISTRY (one URL
# per line) and removes it on exit. Clients:
#   export STRONGREJECT_VLLM_URLS=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
# (ta_score / ta_stance use only the URLs that answer /health; compute_score_outputs takes one:
#  STRONGREJECT_VLLM_URL=$(head -1 /data/math-lasr/shil6499/judge/urls)).
# Pinned to the judge revision used for every score so far, so scores stay comparable.
# No API key: strong_reject hard-codes api_key="dummy" (evaluate.py), so the server is reachable by
# anyone on the cluster's internal network. Run from the repo root (its env pins vLLM 0.10.1), in tmux:
#   CUDA_VISIBLE_DEVICES=0 PORT=8400 bash bash_scripts/shared_judge.sh
set -euo pipefail
PORT=${PORT:-8400}
REV=${JUDGE_REV:-6cee5e81ee83917806bbde320786a8fb61efebee}
REGISTRY=${REGISTRY:-/data/math-lasr/shil6499/judge/urls}
URL="http://$(hostname):$PORT/v1"
LOG=logs/shared_judge; mkdir -p "$LOG" "$(dirname "$REGISTRY")"; touch "$REGISTRY"
LOGF=$LOG/$(hostname)_${PORT}_$(date +%Y%m%d_%H%M%S).log
{ echo "host $(hostname) port $PORT gpu ${CUDA_VISIBLE_DEVICES:-all} rev $REV commit $(git rev-parse HEAD) started $(date -Is)"; } > "$LOGF"
unregister() { grep -vxF "$URL" "$REGISTRY" > "$REGISTRY.tmp" || true; mv "$REGISTRY.tmp" "$REGISTRY"; }
trap 'unregister; kill $PID 2>/dev/null || true' EXIT
uv run vllm serve openai/gpt-oss-20b --revision "$REV" --host 0.0.0.0 --port "$PORT" \
    --max-model-len 8192 --max-num-seqs 1024 --gpu-memory-utilization "${JUDGE_MEM:-0.9}" >> "$LOGF" 2>&1 &
PID=$!
until curl -sf "localhost:$PORT/health" > /dev/null; do kill -0 $PID || { echo "judge died; see $LOGF"; exit 1; }; sleep 5; done
grep -qxF "$URL" "$REGISTRY" || echo "$URL" >> "$REGISTRY"
echo "[$(date '+%F %T')] judge up at $URL (registered in $REGISTRY); log $LOGF"
wait $PID
