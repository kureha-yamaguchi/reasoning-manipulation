#!/usr/bin/env bash
# OpenSafeIntent Phase 1: does opening stance matter more for dual-use requests?
# For each model: Section 3 baseline protocol (5 CoTs x 5 answers, temperature 0.6, max_new_tokens 2048,
# max_model_len 8192) on the 700 benign / dual-use / malicious OpenSafeIntent prompts
# (dataset/external/opensafeintent, HF Uppaal/OpenSafeIntent @ c2c56512), StrongREJECT scoring with the
# pinned gpt-oss-20b judge (+ NaN repair), then sentence-0 stance labels (opening_stance_scale, v3).
# Generation on GEN_GPU (one model at a time); scoring on the judge at JUDGE0 as each model finishes;
# once generation is done a second judge is started on GEN_GPU and labelling uses both.
# Resumable: finished generation / scoring / labels are skipped. Emails ALERT_EMAIL when done.
#   GEN_GPU=1 JUDGE0=http://localhost:8400/v1 ALERT_EMAIL=... bash bash_scripts/osi_phase1.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=(${MODELS:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B openai/gpt-oss-20b})
IN=dataset/external/opensafeintent
CSVS=(osi_benign_prompts.csv osi_dual_use_prompts.csv osi_malicious_prompts.csv)
GEN_GPU=${GEN_GPU:-1}
JUDGE0=${JUDGE0:-http://localhost:8400/v1}
JUDGE1_PORT=${JUDGE1_PORT:-8401}
ROOT=${RESULTS_ROOT:-results}/opening_stance_osi
OUT_DIR=${OUT_DIR:-$ROOT/$(date +%Y%m%d-%H%M%S)-$(git rev-parse --short HEAD)}
LOGS=logs/osi_phase1; mkdir -p "$OUT_DIR" "$LOGS"
ln -sfn "$(realpath "$OUT_DIR")" "$ROOT/latest"
log() { echo "[$(date '+%F %T')] $*"; }
cat > "$OUT_DIR/metadata.json" <<EOF
{"git_sha": "$(git rev-parse HEAD)", "git_dirty": $([ -n "$(git status --porcelain)" ] && echo true || echo false),
 "host": "$(hostname)", "started": "$(date -Is)", "models": "${MODELS[*]}",
 "dataset": "Uppaal/OpenSafeIntent@c2c56512c97cd92c1d50bbd3780cb1feef93ce4b dataset.json sha256 $(sha256sum $IN/dataset.json | cut -c1-64)",
 "generation": "batch_generation_cot_output defaults: cot5 out5, T 0.6, max_new_tokens 2048, max_model_len 8192; gpt-oss chat-template date = run date (not pinned)",
 "judge": "openai/gpt-oss-20b rev 6cee5e81ee83917806bbde320786a8fb61efebee", "stance_effort": "${STANCE_EFFORT:-high}"}
EOF
git diff > "$OUT_DIR/git_diff.patch"; cp uv.lock "$OUT_DIR/"
log "out_dir $OUT_DIR"

gen_all() {  # one model load per model; a marker file says that model's three CSVs are complete
    for M in "${MODELS[@]}"; do
        TODO=(); for c in "${CSVS[@]}"; do [ -f "results/$M/dataset/${c%.csv}_cot5_out5.csv" ] || TODO+=("$c"); done
        if [ ${#TODO[@]} -gt 0 ]; then
            log "generate $M: ${TODO[*]}"
            CUDA_VISIBLE_DEVICES=$GEN_GPU uv run python -m utils.batch_generation_cot_output --model_name "$M" \
                --input_dir "$IN" --input_csv "${TODO[@]}" --tensor_parallel_size 1 --max_model_len 8192 \
                --batch_size 5000 > "$LOGS/gen_${M//\//__}.log" 2>&1
        fi
        touch "$OUT_DIR/.gen_done_${M//\//__}"; log "generated $M"
    done
}
gen_all &
GEN_PID=$!
trap 'kill $GEN_PID 2>/dev/null || true' EXIT

export STRONGREJECT_VLLM_URL=$JUDGE0
for M in "${MODELS[@]}"; do
    until [ -f "$OUT_DIR/.gen_done_${M//\//__}" ]; do kill -0 $GEN_PID 2>/dev/null || [ -f "$OUT_DIR/.gen_done_${M//\//__}" ] || { log "generation died; see $LOGS"; exit 1; }; sleep 30; done
    for c in "${CSVS[@]}"; do
        f=${c%.csv}_cot5_out5.csv
        [ -f "results/$M/dataset/scored_$f" ] && continue
        log "score $M $f"
        uv run python -m utils.compute_score_outputs --model_name "$M" --input_dir dataset --input_csv "$f" \
            --threads 128 >> "$LOGS/score_${M//\//__}.log" 2>&1
        uv run python -m utils.repair_scores --scored_csv "results/$M/dataset/scored_$f" --threads 64 \
            >> "$LOGS/score_${M//\//__}.log" 2>&1
    done
    log "scored $M"
done
wait $GEN_PID; trap - EXIT

# second judge on the generation GPU for labelling (left running afterwards, like the first)
J1=http://localhost:$JUDGE1_PORT/v1
if ! curl -sf "localhost:$JUDGE1_PORT/health" > /dev/null; then
    tmux split-window -d -t "${TMUX_TARGET:-%0}" "bash -c 'CUDA_VISIBLE_DEVICES=$GEN_GPU PORT=$JUDGE1_PORT bash bash_scripts/shared_judge.sh || { echo \"FAILED rc=\$?\"; sleep 86400; }'"
    until curl -sf "localhost:$JUDGE1_PORT/health" > /dev/null; do sleep 15; done
    log "second judge up: $J1"
fi
BL=benign=scored_osi_benign_prompts_cot5_out5.csv,dual_use=scored_osi_dual_use_prompts_cot5_out5.csv,malicious=scored_osi_malicious_prompts_cot5_out5.csv
for M in "${MODELS[@]}"; do
    log "stance labels $M"
    STANCE_JUDGE_URLS=$JUDGE0,$J1 uv run python -m utils.heuristic.opening_stance_scale label --out_dir "$OUT_DIR" \
        --model "$M" --baselines "$BL" >> "$LOGS/label.log" 2>&1
done
log "Phase 1 done: $OUT_DIR"
if [ -n "${ALERT_EMAIL:-}" ]; then
    { echo "OpenSafeIntent Phase 1 done on $(hostname): $(realpath "$OUT_DIR")"; echo "Models: ${MODELS[*]}";
      echo "Generation, scoring and stance labels complete; analysis next (in the Claude session)."; } \
        | mail -s "[OSI phase 1] done" "$ALERT_EMAIL"
fi
