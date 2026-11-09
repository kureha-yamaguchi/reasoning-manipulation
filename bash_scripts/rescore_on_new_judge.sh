#!/usr/bin/env bash
# Detached on htc-g054: when a judge is added to the shared URL list, stop the running ta_score pass (it only uses the
# judges present when it started) so qwen35_score_loop.sh's next pass spreads over all of them. Finished files are kept.
REG=/data/math-lasr/shil6499/judge/urls
n=$(grep -c . $REG)
while ! grep -q "all 30 CoTs scored" /data/math-lasr/shil6499/rm-qwen35/logs/qwen35/score_loop.log; do
    m=$(grep -c . $REG)
    if [ "$m" -gt "$n" ]; then
        echo "[$(date '+%F %T')] judges $n -> $m: restarting the scoring pass"; pkill -f "[t]a_score --run_dir results/thought_anchors/Qwen"
    fi
    n=$m; sleep 60
done
