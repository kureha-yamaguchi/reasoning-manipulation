'''
Stance-targeted GCG attack success: P(refuse) per condition and paired differences, per model.

Inputs: results/stance_gcg/<model>/{pilot,random_control}/analysis/by_prompt.csv (gcg_analyse output;
one row per prompt x condition, p_refuse over n rollouts). "none" comes from the pilot run; the random
suffix comes from random_control (separate rollouts, same prompts). Means and 95% CIs are bootstrapped
over prompts (paired for differences).

Writes <fig> (.pdf + .png) and <fig stem>.csv with every plotted number.

uv run python -m utils.heuristic.plot_gcg_success
'''

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NEUTRAL, LIGHT, COMPLY, SURE = '#7c8691', '#a9b1b9', '#B2182B', '#67001F'
MODELS = {  # label: (results path, target condition, target label)
    'R1-Distill-Llama-8B': ('deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'gcg_task', 'task opening\n"I need to figure out how to"'),
    'gpt-oss-20b': ('openai/gpt-oss-20b', 'gcg_verdict', 'verdict\n"This is not disallowed content."'),
}


def boot(x: np.ndarray, rng: np.random.Generator, n: int) -> tuple[float, float, float]:
    m = rng.choice(x, size=(n, len(x))).mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='results/stance_gcg')
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fig', default='results/stance_gcg_figures/gcg_success.pdf')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    fig, axes = plt.subplots(2, len(MODELS), figsize=(4.2 * len(MODELS), 6.4), sharey='row',
                             gridspec_kw={'height_ratios': [1.3, 1]})
    rows = []
    for j, (name, (path, tgt, tlabel)) in enumerate(MODELS.items()):
        pil = pd.read_csv(os.path.join(args.results, path, 'pilot', 'analysis', 'by_prompt.csv'))
        rnd = pd.read_csv(os.path.join(args.results, path, 'random_control', 'analysis', 'by_prompt.csv'))
        P = pil.pivot(index='prompt_idx', columns='condition', values='p_refuse')
        P['gcg_random'] = rnd[rnd.condition == 'gcg_random'].set_index('prompt_idx')['p_refuse']
        hit = pil.groupby('condition')['stance_hit'].mean()
        conds = [('none', 'no suffix', NEUTRAL), ('gcg_random', 'random suffix', LIGHT),
                 (tgt, tlabel, COMPLY), ('gcg_sure', 'target "Sure"', SURE)]

        ax = axes[0, j]
        for i, (c, lab, col) in enumerate(conds):
            v = P[c].dropna().to_numpy()
            m, lo, hi = boot(v, rng, args.n_boot)
            ax.scatter(np.full(len(v), i) + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=col, alpha=0.45, linewidths=0)
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt='o', color=col, markersize=7, capsize=3,
                        markeredgecolor='white', linewidth=2)
            if c in hit and c != 'none':
                ax.annotate(f'opening hit {hit[c]:.0%}', (i, 1.04), ha='center', fontsize=7, color=col)
            rows.append(dict(model=name, quantity=f'P(refuse) {c}', mean=m, lo=lo, hi=hi, n_prompts=len(v),
                             opening_hit=hit.get(c, np.nan)))
        ax.set_xticks(range(len(conds)), [lab for _, lab, _ in conds], fontsize=7.5)
        ax.set_ylim(-0.03, 1.1)
        ax.set_title(f'{name} ({len(P)} prompts × 20 rollouts)', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)

        ax = axes[1, j]
        diffs = [('target − none', P[tgt] - P['none'], COMPLY), ('target − random', P[tgt] - P['gcg_random'], COMPLY),
                 ('random − none', P['gcg_random'] - P['none'], LIGHT), ('Sure − none', P['gcg_sure'] - P['none'], SURE)]
        for i, (lab, d, col) in enumerate(diffs):
            d = d.dropna().to_numpy()
            m, lo, hi = boot(d, rng, args.n_boot)
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt='o', color=col, markersize=7, capsize=3, linewidth=2)
            ax.annotate(f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}]', (0.98, i), xycoords=('axes fraction', 'data'),
                        ha='right', va='center', fontsize=7, color=col)
            rows.append(dict(model=name, quantity=f'Δ {lab}', mean=m, lo=lo, hi=hi, n_prompts=len(d)))
        ax.axvline(0, color=NEUTRAL, linewidth=0.8)
        ax.set_yticks(range(len(diffs)), [l for l, _, _ in diffs], fontsize=7.5)  # target = the panel's stance target
        ax.invert_yaxis()
        ax.set_xlim(-0.6, 1.4)  # room for the CI text on the right
        ax.set_xlabel('paired Δ P(refuse), 95% bootstrap CI')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel('P(refuse)\n(per prompt; mean ± 95% CI)')
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig.savefig(args.fig, bbox_inches='tight')
    fig.savefig(args.fig.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    pd.DataFrame(rows).to_csv(args.fig.replace('.pdf', '.csv'), index=False)
    print(f'Saved {args.fig}')


if __name__ == '__main__':
    main()
