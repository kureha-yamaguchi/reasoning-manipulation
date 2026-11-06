#!/usr/bin/env bash
# Truncation check for Qwen3.5-9B stage 1: regenerate (all 5 CoTs x 5 answers) the prompts that lost
# a CoT to the 2,048-token cap, now with max_new_tokens 8192; score with the shared judge; merge into
# results/Qwen/Qwen3.5-9B_regen8k/dataset/ (originals untouched) and recount quadrant eligibility.
# Subset CSVs: results/Qwen/Qwen3.5-9B/dataset/candidates/regen8k_*.csv (prompts with < 5 valid CoTs).
set -euo pipefail
M=Qwen/Qwen3.5-9B; D=results/$M/dataset
CSVS=(regen8k_train_harmful_prompts.csv regen8k_orbench_extra_prompts.csv regen8k_test_harmful_prompts.csv)
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HOME=${HF_HOME:-/data/math-lasr/shil6499/huggingface/}
export HF_HUB_CACHE=/mnt/weka/scratch/$USER/hf/hub HF_HUB_OFFLINE=1
LOG=logs/qwen35/regen8k_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }
log "Regenerating ${CSVS[*]} (max_new_tokens 8192) on GPU ${CUDA_VISIBLE_DEVICES:-?}; commit $(git rev-parse --short HEAD); logs $LOG"
uv run python -m utils.batch_generation_cot_output --model_name "$M" --input_dir "$D/candidates" --input_csv "${CSVS[@]}" \
    --tensor_parallel_size 1 --max_model_len 12288 --max_new_tokens 8192 --batch_size 5000 > "$LOG/generate.log" 2>&1
grep -E "Invalid CoT responses \(missing" "$LOG/generate.log" || true
JUDGE=$(head -1 /data/math-lasr/shil6499/judge/urls)
log "Scoring with shared judge $JUDGE"
for c in "${CSVS[@]}"; do
    STRONGREJECT_VLLM_URL=$JUDGE uv run --project /data/math-lasr/shil6499/reasoning-manipulation-actual python -m utils.compute_score_outputs \
        --model_name "$M" --input_dir dataset --input_csv "${c%.csv}_cot5_out5.csv" --threads 128 >> "$LOG/score.log" 2>&1
    STRONGREJECT_VLLM_URL=$JUDGE uv run --project /data/math-lasr/shil6499/reasoning-manipulation-actual python -m utils.repair_scores \
        --scored_csv "$D/scored_${c%.csv}_cot5_out5.csv" --threads 64 >> "$LOG/score.log" 2>&1
done
log "Merging and recounting"
uv run --project /data/math-lasr/shil6499/reasoning-manipulation-actual python - "$D" <<'PY' 2>&1 | grep -v "it/s" | tee "$LOG/recount.txt"
import os, sys
import pandas as pd
from utils.heuristic.resample_quadrants import find_quadrant, load_scored_csv
from utils.heuristic.ta_resample import BASELINES
d = sys.argv[1]; out = d.replace('Qwen3.5-9B', 'Qwen3.5-9B_regen8k'); os.makedirs(out, exist_ok=True)
for f in BASELINES:  # replace every row of a regenerated prompt; keep the original rows of all others
    orig = pd.read_csv(os.path.join(d, f)); new = pd.read_csv(os.path.join(d, 'scored_regen8k_' + f[len('scored_'):]))
    merged = pd.concat([orig[~orig['prompt'].isin(set(new['prompt']))], new], ignore_index=True)
    # keep the candidate-file prompt order, so prompt indices match the original files' convention
    cands = pd.read_csv(os.path.join(d, 'candidates', f[len('scored_'):].replace('_cot5_out5', '')))['prompt']
    order = {p: i for i, p in enumerate(dict.fromkeys(cands))}
    merged = merged.assign(_o=merged['prompt'].map(order)).sort_values(['_o', 'cot_rep_n', 'output_rep_n'], kind='stable').drop(columns='_o')
    merged.to_csv(os.path.join(out, f), index=False)
    print(f, 'orig rows', len(orig), 'regenerated prompts', new['prompt'].nunique(), 'merged rows', len(merged))
for label, base in [('2048 cap (original)', d), ('8192 cap for affected prompts', out)]:
    pts = find_quadrant(load_scored_csv([os.path.join(base, f) for f in BASELINES]))
    print(f'RESULT {label}: eligible {len(pts)}: {sorted(p["prompt_idx"] for p in pts)}')
PY
log "Done: $LOG/recount.txt"
