#!/usr/bin/env bash
# Detached on htc-g053: once job 9269994 (htc-g055) has ended, if job 9296447's VS Code tunnel is still spinning on
# the singleton lock, move the stale ~/.vscode/cli/tunnel-stable.lock aside so it can take over.
log() { echo "[$(date '+%F %T')] $*"; }
while squeue -j 9269994 -h -o %T 2>/dev/null | grep -q .; do sleep 20; done
log "job 9269994 ended"; sleep 30
for i in $(seq 1 20); do
    if tail -n 3 ~/tunn_2h100_2d-output.txt | grep -q "singleton"; then
        [ -f ~/.vscode/cli/tunnel-stable.lock ] && { mv ~/.vscode/cli/tunnel-stable.lock ~/.vscode/cli/tunnel-stable.lock.stale-g055; log "moved stale lock aside"; }
        sleep 30
    else
        log "tunnel no longer spinning:"; tail -n 5 ~/tunn_2h100_2d-output.txt; exit 0
    fi
done
log "still spinning after retries"; tail -n 5 ~/tunn_2h100_2d-output.txt
