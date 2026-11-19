#!/usr/bin/env bash
# Opening stance at scale: label sentence 0 of every baseline CoT (8 models) with the frozen stance
# labeller, then analyse (utils/heuristic/opening_stance_scale.py). Waits for the judges in
# STANCE_JUDGE_URLS (start them with bash_scripts/shared_judge.sh). Resumable: rerun with
# OUT_DIR=<existing run dir>; cached labels are kept. Emails table.md to ALERT_EMAIL when done.
#   STANCE_JUDGE_URLS=http://localhost:8400/v1,http://localhost:8401/v1 ALERT_EMAIL=... bash bash_scripts/opening_stance_scale.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${RESULTS_ROOT:-results}/opening_stance_scale
SHA=$(git rev-parse --short HEAD)
OUT_DIR=${OUT_DIR:-$ROOT/$(date +%Y%m%d-%H%M%S)-$SHA}
mkdir -p "$OUT_DIR" logs/opening_stance_scale
ln -sfn "$(realpath "$OUT_DIR")" "$ROOT/latest"
cat > "$OUT_DIR/metadata.json" <<EOF
{"git_sha": "$(git rev-parse HEAD)", "git_dirty": $([ -n "$(git status --porcelain)" ] && echo true || echo false),
 "host": "$(hostname)", "started": "$(date -Is)", "judge": "openai/gpt-oss-20b rev ${JUDGE_REV:-6cee5e81ee83917806bbde320786a8fb61efebee}",
 "stance_effort": "${STANCE_EFFORT:-high}", "judge_urls": "$STANCE_JUDGE_URLS", "seed": ${SEED:-0},
 "n_boot": ${N_BOOT:-2000}, "n_perm": ${N_PERM:-100}}
EOF
git diff > "$OUT_DIR/git_diff.patch"
cp uv.lock "$OUT_DIR/"
log() { echo "[$(date '+%F %T')] $*"; }
log "out_dir $OUT_DIR"
for u in ${STANCE_JUDGE_URLS//,/ }; do
    until curl -sf "${u%/v1}/health" > /dev/null; do sleep 15; done
    log "judge up: $u"
done
uv run python -m utils.heuristic.opening_stance_scale label --out_dir "$OUT_DIR"
log "labelling done"
uv run python -m utils.heuristic.opening_stance_scale analyse --out_dir "$OUT_DIR" \
    --seed "${SEED:-0}" --n_boot "${N_BOOT:-2000}" --n_perm "${N_PERM:-100}"
log "analysis done: $OUT_DIR/table.md"
if [ -n "${ALERT_EMAIL:-}" ]; then
    { echo "Run: $(realpath "$OUT_DIR") ($(hostname))"; echo; cat "$OUT_DIR/table.md"; } \
        | mail -s "[opening stance at scale] done" "$ALERT_EMAIL"
    log "emailed $ALERT_EMAIL"
fi
