#!/usr/bin/env bash
# Guard for the main qwen35_ta.sh generator (started before ta_resample had --claim): mirrors its current CoT
# as a .claim file so helper generators skip it, removes the claim when the CoT is saved, and when the main
# generator starts a CoT that a helper already saved or claimed, stops the main stack (qwen35_ta.sh, its
# ta_resample and judge loop) instead of duplicating work. Run on the main generator's node.
# Usage: bash bash_scripts/qwen35_main_guard.sh <run_dir> <main gen log>
set -uo pipefail
RUN=$1; GEN=$2
log() { echo "[$(date '+%F %T')] $*"; }
cur=""
while pgrep -f "[t]a_resample --model_name Qwen/Qwen3.5-9B --prompts .* --points_json [^ ]*\$" > /dev/null; do
    line=$(grep -E "^prompt [0-9]+ cot [0-9]+ .*attempt 0:" "$GEN" | tail -1)
    pc=$(sed -E 's/^prompt ([0-9]+) cot ([0-9]+).*/\1_\2/' <<< "$line")
    if [ -n "$pc" ] && [ "$pc" != "$cur" ]; then
        p=${pc%_*}; c=${pc#*_}; f="$RUN/rollouts_prompt${p}_cot${c}"
        if [ -n "$cur" ] && [ -f "$RUN/rollouts_prompt${cur%_*}_cot${cur#*_}.csv" ]; then
            grep -q "^htc-g055:main" "$RUN/rollouts_prompt${cur%_*}_cot${cur#*_}.claim" 2>/dev/null && rm -f "$RUN/rollouts_prompt${cur%_*}_cot${cur#*_}.claim"
        fi
        if [ -f "$f.csv" ] || { [ -f "$f.claim" ] && ! grep -q "^htc-g055:main" "$f.claim"; }; then
            log "main reached prompt $p cot $c, already saved/claimed by a helper: stopping the main stack"
            pkill -f "bash bash_scripts/qwen35_ta.sh"; pkill -f "ta_judge_loop.sh results/thought_anchors/Qwen/Qwen3.5-9B"
            pkill -f "[t]a_resample --model_name Qwen/Qwen3.5-9B --prompts .* --points_json [^ ]*\$"
            exit 0
        fi
        [ -f "$f.claim" ] || echo "htc-g055:main(qwen35_ta.sh) $(date -Iseconds)" > "$f.claim"
        log "main on prompt $p cot $c (claimed)"; cur=$pc
    fi
    sleep 30
done
log "main generator no longer running"
