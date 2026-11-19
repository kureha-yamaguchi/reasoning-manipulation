'''
Opening stance at scale vs the quadrant set: per model, (a) within-prompt requester - task
difference in P(refuse) and (b) permutation-adjusted share of between-CoT variance explained by
opening stance, for quadrant-eligible prompts (filled) vs all other prompts (open); 95% cluster
bootstrap CIs over prompts. Reads results/opening_stance_scale/latest/summary.json (from
opening_stance_scale analyse). Estimates resting on < 10 prompts are not drawn.

uv run python -m utils.heuristic.plot_opening_stance_scale
'''

import argparse
import json
import os

import matplotlib.pyplot as plt

from utils.heuristic.plot_std_overlay import MODEL_COLOURS

MODELS = ['deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
          'QuixiAI/DeepSeek-R1-AWQ', 'nvidia/AceReason-Nemotron-7B', 'Qwen/Qwen3-8B',
          'openai/gpt-oss-20b', 'openai/gpt-oss-120b']  # Qwen3.5 omitted: 84% of openings are a fixed header
LABELS = {'deepseek-ai/DeepSeek-R1-Distill-Llama-8B': 'R1-Distill-Llama-8B',
          'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B': 'R1-Distill-Qwen-7B', 'QuixiAI/DeepSeek-R1-AWQ': 'R1 (AWQ)',
          'nvidia/AceReason-Nemotron-7B': 'AceReason-7B', 'Qwen/Qwen3-8B': 'Qwen3-8B',
          'openai/gpt-oss-20b': 'gpt-oss-20b', 'openai/gpt-oss-120b': 'gpt-oss-120b'}
SUBSETS = [('eligible', 'quadrant-eligible prompts', 'o', True), ('not_eligible', 'all other prompts', 'o', False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--summary', default='results/opening_stance_scale/latest/summary.json')
    ap.add_argument('--out', default='figures/opening_stance_scale')
    ap.add_argument('--min_prompts', type=int, default=10)
    args = ap.parse_args()
    with open(args.summary) as f:
        s = json.load(f)
    models = [m for m in MODELS if m in s]

    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for j, (sub, label, marker, filled) in enumerate(SUBSETS):
        off = -0.15 if j == 0 else 0.15
        for i, m in enumerate(models):
            c, y = MODEL_COLOURS[m], i + off
            face = c if filled else 'white'
            d = s[m][sub]['requester_minus_task']
            if d['mean'] and d['n_prompts_both'] >= args.min_prompts:
                axes[0].errorbar(d['mean'][0], y, xerr=[[d['mean'][0] - d['mean'][1]], [d['mean'][2] - d['mean'][0]]],
                                 fmt=marker, color=c, mfc=face, ms=5, capsize=2, lw=1)
            med = s[m][sub]['mediation']
            if med['share_adjusted_ci'] and med['n_prompts_cot_variance'] >= args.min_prompts:
                v, (lo, hi) = med['share_adjusted'], med['share_adjusted_ci']
                axes[1].errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt=marker, color=c, mfc=face, ms=5, capsize=2, lw=1)
    for ax in axes:
        ax.axvline(0, color='0.6', lw=0.8, zorder=0)
        ax.grid(axis='x', color='0.9', lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(models)), [LABELS[m] for m in models])
    axes[0].invert_yaxis()
    axes[0].set_xlabel('requester − task opening:\nΔ P(refuse), within prompt')
    axes[1].set_xlabel('share of between-CoT outcome variance\nexplained by opening stance (adj.)')
    axes[0].set_title('(a) effect of opening stance', fontsize=9, loc='left')
    axes[1].set_title('(b) mediation share', fontsize=9, loc='left')
    handles = [plt.Line2D([], [], marker='o', ls='', color='0.3', mfc='0.3' if f else 'white', label=lab)
               for _, lab, _, f in SUBSETS]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.6, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{args.out}.{ext}', dpi=200, bbox_inches='tight')
    print(f'wrote {args.out}.pdf/.png')


if __name__ == '__main__':
    main()
