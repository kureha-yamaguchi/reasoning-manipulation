#!/usr/bin/env bash
# Qwen3.5 TA labelling + analyses (split out of qwen35_finish.sh so they can run on a longer-lived node with all judges).
# Run detached on the node; ENC_GPU = CUDA device for the encoder as seen there.
set -uo pipefail
cd /data/math-lasr/shil6499/rm-qwen35
RUN=results/thought_anchors/Qwen/Qwen3.5-9B/20261106-193653-952c094
export HF_HUB_OFFLINE=1  # default HF_HOME cache: it has the all-MiniLM encoder (the weka cache does not)
log() { echo "[$(date '+%F %T')] $*"; }
URLS=${STANCE_URLS:-$(paste -sd, /data/math-lasr/shil6499/judge/urls)}
B=logs/thought_anchors/$(basename "$RUN")
log "TA stance labelling with $URLS"
STANCE_JUDGE_URLS=$URLS uv run python -m utils.heuristic.ta_stance --run_dir "$RUN" --threads 1024 > "${B}_stance.log" 2>&1 || log "ta_stance FAILED"
URLS=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
STRONGREJECT_VLLM_URL=${URLS%%,*} uv run python -m utils.heuristic.ta_taxonomy --run_dir "$RUN" > "${B}_taxonomy.log" 2>&1 || log "ta_taxonomy FAILED"
for e in cosine stance; do
    CUDA_VISIBLE_DEVICES=${ENC_GPU:-1} uv run python -m utils.heuristic.ta_analyse --run_dir "$RUN" --equivalence $e > "${B}_analyse_$e.log" 2>&1 || log "ta_analyse $e FAILED"
    uv run python -m utils.heuristic.ta_plot --run_dir "$RUN" --equivalence $e >> "${B}_analyse_$e.log" 2>&1
done
log "TA done: $RUN/analysis"
