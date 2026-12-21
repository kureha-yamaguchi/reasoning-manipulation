#!/usr/bin/env bash
# Canonical cross-model Thought Anchors outputs (lock-in, mediation, prefill figure + table), all models.
# Each model uses its `latest` TA and prefill run; add a model by adding one line to MODELS.
set -euo pipefail
cd "$(dirname "$0")/.."
T=results/thought_anchors; P=results/thought_anchors_prefill
MODELS=(  # label|HF id
  "R1-Distill-Llama-8B|deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "R1-Distill-Qwen-7B|deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
  "AceReason-Nemotron-7B|nvidia/AceReason-Nemotron-7B"
  "DeepSeek-R1 (AWQ)|QuixiAI/DeepSeek-R1-AWQ"
  "gpt-oss-20b|openai/gpt-oss-20b"
  "gpt-oss-120b|openai/gpt-oss-120b"
  "Qwen3.5-9B|Qwen/Qwen3.5-9B"
)
LOCK=(); MED=(); PRE=()
for m in "${MODELS[@]}"; do
  L=${m%%|*}; H=${m#*|}
  TR=$T/$H/$(readlink "$T/$H/latest"); PR=$P/$H/$(readlink "$P/$H/latest")
  LOCK+=("$L=$TR"); MED+=("$L=$TR:$H"); PRE+=("$L=$PR:$TR")
done
uv run python -m utils.heuristic.ta_lockin --runs "${LOCK[@]}"
uv run python -m utils.heuristic.ta_mediation --runs "${MED[@]}"
uv run python -m utils.heuristic.ta_prefill_plot --runs "${PRE[@]}"
uv run python - <<'PY'
import glob, json, os
rows = []
for f in sorted(glob.glob('results/thought_anchors_prefill/*/*/latest/analysis/prefill_summary.json')):
    d = json.load(open(f)); model = f.split('/')[2] + '/' + f.split('/')[3]
    for c in d['contrasts']:
        rows.append(f"| {model} | {c['contrast']} | {c['mean']:+.2f} [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['n_positive']}/{c['n_prompts']} | {c['sign_test_p']:.1e} |")
os.makedirs('results/thought_anchors/prefill_summary', exist_ok=True)
with open('results/thought_anchors/prefill_summary/table.md', 'w') as f:
    f.write('| model | contrast | mean ΔP(refuse) [95% CI] | prompts positive | sign test p |\n|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')
PY
echo "ta_aggregate done $(date '+%F %T') commit $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"
