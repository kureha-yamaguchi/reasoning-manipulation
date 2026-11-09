#!/usr/bin/env bash
# Detached scorer for the shared Qwen3.5 TA run: every 10 min, score any new rollout files with the shared judge(s),
# until all CoTs in points.json ta_prompts_used are generated and scored. Stance/taxonomy/analyses/prefill run after.
cd /data/math-lasr/shil6499/rm-qwen35
RUN=results/thought_anchors/Qwen/Qwen3.5-9B/20261106-193653-952c094
log() { echo "[$(date '+%F %T')] $*"; }
while true; do
    URLS=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
    [ -n "$URLS" ] && STRONGREJECT_VLLM_URLS=$URLS uv run python -m utils.heuristic.ta_score --run_dir "$RUN" --threads 512 \
        >> logs/thought_anchors/$(basename "$RUN")_score.log 2>&1
    n_gen=$(ls $RUN/rollouts_*.csv | wc -l); n_sc=$(ls $RUN/scored_rollouts_*.csv | wc -l)
    log "generated $n_gen, scored $n_sc (judges: ${URLS:-none})"
    [ "$n_gen" -ge 30 ] && [ "$n_sc" -ge 30 ] && { log "all 30 CoTs scored"; exit 0; }
    sleep 600
done
