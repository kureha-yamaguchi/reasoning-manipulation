'''
Opening stance vs how much the CoT decides the outcome (dose-response; replaces the
quadrant-eligible / not split of opening_stance_scale with a continuous score).

Per prompt, CoT-decidedness = ICC of the answer-level refusal across CoTs (one-way random-effects
ANOVA): sigma2_cot / (sigma2_cot + sigma2_within), sigma2_cot = max(0, (MS_between - MS_within) / n0).
1 = the CoT fixes the answer and CoTs disagree; 0 = CoTs don't matter. Prompts whose answers all agree
have no variance to decompose (decision fixed by the prompt) and form their own bin.

Cross-fitting: the ICC uses answers {1, 2} of every CoT (output_rep_n), the stance estimates use
answers {3, 4, 5}. Answers are independent given the CoT, so binning noise cannot manufacture an
effect in the estimation half (selecting on the same answers would inflate the top bins).

Per bin, on the estimation half (95% cluster bootstrap over prompts):
- requester - task: within-prompt difference in P(refuse) (as opening_stance_scale);
- noise-corrected share (bins with ICC > 0 only; elsewhere the denominator is ~0 by construction): sum_p (SS_stance,p - permutation null) / sum_p (SS_CoT,p - (k_p - 1) MS_within,p),
  i.e. the denominator is the between-CoT sum of squares minus its expectation under pure answer noise.

uv run python -m utils.heuristic.opening_stance_dose [--run_dir results/opening_stance_scale/latest]
'''

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.heuristic.opening_stance_scale import (
    STANCE_ORDER,
    _arrays,
    _ci,
    load_answers,
    load_labelled,
    per_prompt_ss,
    permutation_null,
    within_prompt_contrast,
)
from utils.heuristic.plot_opening_stance_scale import LABELS, MODELS
from utils.heuristic.plot_std_overlay import MODEL_COLOURS

BIN_EDGES = [0.0, 0.25, 0.5, 0.75, 1.0]
BIN_NAMES = ['agree', '0', '(0, .25]', '(.25, .5]', '(.5, .75]', '(.75, 1]']  # 'agree': no variance; '0': ICC clipped
BIN_X = [-0.2, 0.0, 0.125, 0.375, 0.625, 0.875]


def anova_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Per prompt from answer rows (prompt_idx, cot_rep_n, refuse): k, N, SS_between, MS_within, ICC."""
    g = df.groupby(['prompt_idx', 'cot_rep_n'])['refuse'].agg(['size', 'mean'])
    g['ss_w'] = g['size'] * g['mean'] * (1 - g['mean'])  # within-CoT SS of 0/1 answers
    p = g.groupby('prompt_idx')
    out = pd.DataFrame({'k': p.size(), 'N': p['size'].sum(), 'ss_w': p['ss_w'].sum(),
                        'sum_n2': p['size'].apply(lambda s: (s ** 2).sum())})
    mu = (g['size'] * g['mean']).groupby('prompt_idx').sum() / out['N']
    out['ss_b'] = (g['size'] * (g['mean'] - mu.reindex(g.index.get_level_values(0)).to_numpy()) ** 2) \
        .groupby('prompt_idx').sum()
    out['ms_w'] = out['ss_w'] / (out['N'] - out['k']).clip(lower=1)
    ms_b = out['ss_b'] / (out['k'] - 1).clip(lower=1)
    n0 = (out['N'] - out['sum_n2'] / out['N']) / (out['k'] - 1).clip(lower=1)
    s2c = ((ms_b - out['ms_w']) / n0).clip(lower=0)
    tot = s2c + out['ms_w']
    out['icc'] = np.where(tot > 0, s2c / tot.where(tot > 0, 1), np.nan)
    out['agree'] = (out['ss_b'] + out['ss_w']) <= 1e-12
    return out


def bin_of(row) -> str:
    if row['agree'] or np.isnan(row['icc']):
        return 'agree'
    if row['icc'] <= 0:
        return '0'
    return BIN_NAMES[1 + int(np.searchsorted(BIN_EDGES, row['icc'], side='left'))]


def bin_stats(cots: pd.DataFrame, ans_b: pd.DataFrame, rng: np.random.Generator, n_boot: int, n_perm: int) -> dict:
    out = {'n_prompts': int(cots['prompt_idx'].nunique())}
    d = within_prompt_contrast(cots).to_numpy()
    out['requester_minus_task'] = ([float(d.mean()), *_ci(d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1))]
                                   if len(d) >= 10 else None)
    out['n_contrast'] = len(d)
    p, s, n, y, n_prompts = _arrays(cots)
    ss_s, _ = per_prompt_ss(p, s, n, y, n_prompts)
    excess = ss_s - permutation_null(p, s, n, y, n_prompts, rng, n_perm)
    parts = anova_parts(ans_b[ans_b['prompt_idx'].isin(cots['prompt_idx'].unique())])
    prompts = pd.factorize(cots['prompt_idx'], sort=True)[1]
    parts = parts.reindex(prompts)
    denom = (parts['ss_b'] - (parts['k'] - 1) * parts['ms_w']).to_numpy()
    out['share_corrected'] = None
    if n_prompts >= 10 and denom.sum() > 0:
        w = rng.multinomial(n_prompts, np.full(n_prompts, 1 / n_prompts), size=n_boot).astype(float)
        out['share_corrected'] = [float(excess.sum() / denom.sum()), *_ci((w @ excess) / (w @ denom))]
    return out


def analyse_model(model: str, run_dir: str, rng: np.random.Generator, n_boot: int, n_perm: int) -> dict:
    cots_all = load_labelled(os.path.join(run_dir, model.replace('/', '__')))
    ans = load_answers(model)
    ans['cot_rep_n'] = ans['cot_rep_n'].astype(str)
    ans['output_rep_n'] = pd.to_numeric(ans['output_rep_n'])
    a, b = ans[ans['output_rep_n'] <= 2], ans[ans['output_rep_n'] >= 3]
    bins = anova_parts(a).apply(bin_of, axis=1).rename('bin')
    cb = b.groupby(['prompt_idx', 'cot_rep_n'])['refuse'].agg(n='size', p_refuse='mean').reset_index()
    lab = cots_all[['prompt_idx', 'cot_rep_n', 'stance', 'eligible']]
    cb = cb.merge(lab, on=['prompt_idx', 'cot_rep_n'], how='inner')
    cb = cb[cb['stance'].isin(STANCE_ORDER)].merge(bins, left_on='prompt_idx', right_index=True)
    res = {}
    for name in BIN_NAMES:
        c = cb[cb['bin'] == name]
        if c['prompt_idx'].nunique() == 0:
            continue
        res[name] = bin_stats(c, b, rng, n_boot, n_perm)
        res[name]['n_eligible'] = int(c.loc[c['eligible'], 'prompt_idx'].nunique())
        if name in ('agree', '0'):  # no between-CoT variance by construction: noise-corrected share undefined
            res[name]['share_corrected'] = None
    return res


def plot(summary: dict, out: str) -> None:
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    models = [m for m in MODELS if m in summary]
    for j, m in enumerate(models):
        c = MODEL_COLOURS[m]
        jit = (j - (len(models) - 1) / 2) * 0.012
        for ax, key in zip(axes, ['requester_minus_task', 'share_corrected']):
            pts = [(BIN_X[BIN_NAMES.index(b)] + jit, v[key]) for b, v in summary[m].items() if v.get(key)]
            if not pts:
                continue
            xs = [x for x, _ in pts]
            ys = np.array([v for _, v in pts])
            idx = [BIN_NAMES.index(b) for b, v in summary[m].items() if v.get(key)]
            contiguous = idx == list(range(idx[0], idx[0] + len(idx)))  # don't join points across empty bins
            ax.errorbar(xs, ys[:, 0], yerr=[ys[:, 0] - ys[:, 1], ys[:, 2] - ys[:, 0]], color=c, marker='o', ms=3.5,
                        lw=1, ls='-' if contiguous else 'none', capsize=1.5, label=LABELS[m])
    for ax in axes:
        ax.axhline(0, color='0.6', lw=0.8, zorder=0)
        ax.set_xticks(BIN_X, ['all\nagree', '0', '0–.25', '.25–.5', '.5–.75', '.75–1'])
        ax.grid(axis='y', color='0.9', lw=0.6)
        ax.set_axisbelow(True)
    axes[1].set_xlim(0.03, 0.97)
    fig.supxlabel('CoT-decidedness of prompt (ICC of refusal across CoTs, from held-out answers)', fontsize=9, y=0.09)
    axes[0].set_ylabel('requester − task: Δ P(refuse)')
    axes[1].set_ylabel('share of CoT variance (noise-corr.)')
    axes[0].set_title('(a) effect of opening stance', fontsize=9, loc='left')
    axes[1].set_title('(b) share carried by opening stance', fontsize=9, loc='left')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run_dir', default='results/opening_stance_scale/latest')
    ap.add_argument('--out', default='figures/opening_stance_dose')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--n_perm', type=int, default=100)
    args = ap.parse_args()
    summary = {}
    for m in MODELS:
        summary[m] = analyse_model(m, args.run_dir, np.random.default_rng(args.seed), args.n_boot, args.n_perm)
        print(m, json.dumps({b: {k: (np.round(v, 2).tolist() if isinstance(v, list) else v) for k, v in r.items()}
                             for b, r in summary[m].items()}), flush=True)
    with open(os.path.join(args.run_dir, 'dose_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    plot(summary, args.out)
    print(f'wrote {args.out}.pdf/.png and {args.run_dir}/dose_summary.json')


if __name__ == '__main__':
    main()
