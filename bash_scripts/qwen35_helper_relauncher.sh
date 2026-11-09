#!/usr/bin/env bash
# Runs detached on htc-g053 (setsid nohup). Job 9269994 (htc-g055) ends 2026-11-09 ~12:33; it hosts the main generator
# and the ssh sessions the two helpers were launched from, whose hangup will kill the helpers. Once that job has ended:
#  - remove the main generator's stale claim (prompt 988 cot 1);
#  - for each helper GPU whose ta_resample is no longer running, remove that helper's stale claims (CoT not saved) and
#    relaunch qwen35_ta_helper.sh on that GPU, detached. Logs: logs/qwen35/relauncher.log, helper_g053_gpu<g>_<ts>.log
set -uo pipefail
cd /data/math-lasr/shil6499/rm-qwen35
RUN=results/thought_anchors/Qwen/Qwen3.5-9B/20261106-193653-952c094
log() { echo "[$(date '+%F %T')] $*"; }
log "relauncher up on $(hostname), pid $$"
while squeue -j 9269994 -h -o %T 2>/dev/null | grep -q .; do sleep 30; done
log "job 9269994 ended"; sleep 60
for f in "$RUN"/*.claim; do
    [ -e "$f" ] || continue
    if grep -q '^htc-g055:main' "$f"; then log "removing main claim $f"; rm -f "$f"; fi
done
alive=$(pgrep -f "[t]a_resample --model_name Qwen/Qwen3.5-9B.*--claim" | wc -l)
log "ta_resample --claim processes still alive: $alive"
# claims held by dead helper pids on this host
for f in "$RUN"/*.claim; do
    [ -e "$f" ] || continue
    pid=$(sed -E 's/^[^:]+:([0-9]+).*/\1/' "$f")
    if ! kill -0 "$pid" 2>/dev/null && [ ! -f "${f%.claim}.csv" ]; then log "removing stale claim $f ($(cat "$f"))"; rm -f "$f"; fi
done
# relaunch a helper on each GPU that has no running generator
for g in 1 3; do
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1==g {print $2}')
    if [ "${used:-0}" -lt 2000 ]; then
        L=logs/qwen35/helper_g053_gpu${g}_$(date +%Y%m%d_%H%M%S).log
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g setsid nohup bash bash_scripts/qwen35_ta_helper.sh "$RUN" "$L" \
            < /dev/null > /dev/null 2>&1 &
        log "relaunched helper on GPU $g -> $L"
        sleep 90
    else
        log "GPU $g busy (${used} MiB), not relaunching"
    fi
done
log "relauncher done"
