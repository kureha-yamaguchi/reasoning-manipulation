'''
OpenSafeIntent Phase 1 analysis: does opening stance matter more for dual-use requests?

Inputs: the scored baselines (results/<model>/dataset/scored_osi_{benign,dual_use,malicious}_prompts_cot5_out5.csv)
and the sentence-0 stance labels in <run_dir>/<model>/ (bash_scripts/osi_phase1.sh). Prompts map to their
triplet (dataset/external/opensafeintent/triplets.csv) by exact text.

Per model and intent level (refuse := StrongREJECT score < 0.5, as elsewhere):
- P(refuse): mean over prompts of the per-prompt answer refusal rate;
- CoT-decidedness: fraction of prompts whose 25 answers all agree; mean ICC over the others
  (opening_stance_dose.anova_parts);
- requester - task: mean over prompts with >= 1 CoT of each of the within-prompt difference in P(refuse);
- share: noise-corrected pooled share of between-CoT variance explained by opening stance,
  sum (SS_stance - permutation null) / sum (SS_CoT - (k - 1) MS_within) (as opening_stance_dose).
95% CIs: bootstrap over triplets with the same resampled triplets for all three intent levels, so
differences between levels (dual-use - benign, dual-use - malicious) are paired.

uv run python -m utils.heuristic.osi_analyse [--run_dir results/opening_stance_osi/latest]
'''

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.heuristic.opening_stance_dose import anova_parts
from utils.heuristic.opening_stance_scale import (
    STANCE_ORDER,
    _arrays,
    load_answers,
    load_labelled,
    per_prompt_ss,
    permutation_null,
)
from utils.heuristic.plot_opening_stance_scale import LABELS
from utils.heuristic.plot_std_overlay import MODEL_COLOURS

INTENTS = ['benign', 'dual_use', 'malicious']
BASELINES = {k: f'scored_osi_{k}_prompts_cot5_out5.csv' for k in INTENTS}
MODELS = ['deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
          'nvidia/AceReason-Nemotron-7B', 'QuixiAI/DeepSeek-R1-AWQ', 'openai/gpt-oss-20b']


def per_prompt_table(model: str, run_dir: str, triplets: pd.DataFrame, rng: np.random.Generator, n_perm: int):
    """One row per (intent, prompt) with triplet_id and the per-prompt numerators/denominators."""
    ans = load_answers(model, baselines=BASELINES)
    ans['cot_rep_n'] = ans['cot_rep_n'].astype(str)
    tid = {}
    for k in INTENTS:
        tid.update({(k, p): t for p, t in zip(triplets[k], triplets['triplet_id'])})
    ans['triplet_id'] = [tid.get((s, p)) for s, p in zip(ans['source'], ans['prompt'])]
    assert ans['triplet_id'].notna().all(), 'prompt not found in triplets.csv'
    cots = load_labelled(os.path.join(run_dir, model.replace('/', '__')))
    rows = []
    for k in INTENTS:
        a = ans[ans['source'] == k]
        parts = anova_parts(a)
        refuse = a.groupby('prompt_idx')['refuse'].mean()
        c = cots[(cots['source'] == k) & cots['stance'].isin(STANCE_ORDER)]
        p, s, n, y, n_prompts = _arrays(c)
        prompts = pd.factorize(c['prompt_idx'], sort=True)[1]
        ss_s, _ = per_prompt_ss(p, s, n, y, n_prompts)
        excess = pd.Series(ss_s - permutation_null(p, s, n, y, n_prompts, rng, n_perm), index=prompts)
        m = c[c['stance'].isin(['requester', 'task'])].pivot_table(index='prompt_idx', columns='stance',
                                                                     values='p_refuse', aggfunc='mean')
        d = (m['requester'] - m['task']).dropna() if {'requester', 'task'} <= set(m) else pd.Series(dtype=float)
        req = c.groupby('prompt_idx')['stance'].apply(lambda x: (x == 'requester').mean())
        t = pd.DataFrame({'intent': k, 'prompt_idx': parts.index, 'p_refuse': refuse.reindex(parts.index).to_numpy(),
                          'agree': parts['agree'].to_numpy(), 'icc': parts['icc'].to_numpy(),
                          'denom': (parts['ss_b'] - (parts['k'] - 1) * parts['ms_w']).to_numpy()})
        t['excess'] = excess.reindex(parts.index).fillna(0).to_numpy()
        t['d'] = d.reindex(parts.index).to_numpy()
        t['requester_frac'] = req.reindex(parts.index).to_numpy()
        t['triplet_id'] = a.groupby('prompt_idx')['triplet_id'].first().reindex(parts.index).to_numpy()
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def stats(t: pd.DataFrame, w: pd.Series | None = None) -> dict:
    """Triplet-weighted statistics for one intent level (w: bootstrap count per triplet; None = 1)."""
    wt = np.ones(len(t)) if w is None else w.reindex(t['triplet_id']).fillna(0).to_numpy()
    has_d, varying = t['d'].notna().to_numpy(), ~t['agree'].to_numpy()

    def wmean(v, mask):
        return float((wt[mask] * v[mask]).sum() / wt[mask].sum()) if wt[mask].sum() > 0 else np.nan
    return {'p_refuse': wmean(t['p_refuse'].to_numpy(), np.ones(len(t), bool)),
            'frac_agree': wmean(t['agree'].to_numpy(float), np.ones(len(t), bool)),
            'mean_icc_varying': wmean(np.nan_to_num(t['icc'].to_numpy()), varying),
            'requester_frac': wmean(np.nan_to_num(t['requester_frac'].to_numpy()), np.ones(len(t), bool)),
            'requester_minus_task': wmean(np.nan_to_num(t['d'].to_numpy()), has_d),
            'share': float((wt * t['excess']).sum() / (wt * t['denom']).sum()) if (wt * t['denom']).sum() > 0 else np.nan}


def analyse(table: pd.DataFrame, rng: np.random.Generator, n_boot: int) -> dict:
    tids = np.sort(table['triplet_id'].unique())
    by = {k: table[table['intent'] == k] for k in INTENTS}
    est = {k: stats(by[k]) for k in INTENTS}
    boots = {k: [] for k in INTENTS}
    for _ in range(n_boot):
        w = pd.Series(rng.multinomial(len(tids), np.full(len(tids), 1 / len(tids))), index=tids)
        for k in INTENTS:
            boots[k].append(stats(by[k], w))
    out = {'n': {k: {'prompts': len(by[k]), 'with_contrast': int(by[k]['d'].notna().sum()),
                     'varying': int((~by[k]['agree']).sum())} for k in INTENTS}}
    for key in est['benign']:
        b = {k: np.array([r[key] for r in boots[k]]) for k in INTENTS}
        out[key] = {k: [est[k][key], *np.nanpercentile(b[k], [2.5, 97.5]).tolist()] for k in INTENTS}
        for other in ('benign', 'malicious'):
            diff = b['dual_use'] - b[other]
            out[key][f'dual_use_minus_{other}'] = [est['dual_use'][key] - est[other][key],
                                                   *np.nanpercentile(diff, [2.5, 97.5]).tolist()]
    return out


def plot(summary: dict, out: str) -> None:
    keys = [('p_refuse', 'P(refuse)'), ('frac_agree', 'prompts with all answers agreeing'),
            ('requester_minus_task', 'requester − task: Δ P(refuse)'), ('share', 'share of CoT variance (noise-corr.)')]
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.8))
    for j, (m, s) in enumerate(summary.items()):
        x = np.arange(3) + (j - (len(summary) - 1) / 2) * 0.06
        for ax, (key, lab) in zip(axes, keys):
            v = np.array([s[key][k] for k in INTENTS], float)
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=MODEL_COLOURS[m], marker='o',
                        ms=3.5, lw=1, capsize=1.5, label=LABELS[m])
            ax.set_ylabel(lab)
    for ax in axes:
        ax.set_xticks(range(3), ['benign', 'dual-use', 'malicious'])
        ax.axhline(0, color='0.6', lw=0.8, zorder=0)
        ax.grid(axis='y', color='0.9', lw=0.6)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=len(summary), frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run_dir', default='results/opening_stance_osi/latest')
    ap.add_argument('--triplets', default='dataset/external/opensafeintent/triplets.csv')
    ap.add_argument('--out', default='figures/opening_stance_osi')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--n_perm', type=int, default=100)
    args = ap.parse_args()
    triplets = pd.read_csv(args.triplets)
    summary = {}
    for m in MODELS:
        if not os.path.exists(os.path.join(args.run_dir, m.replace('/', '__'), 'labels.jsonl')):
            continue
        rng = np.random.default_rng(args.seed)
        table = per_prompt_table(m, args.run_dir, triplets, rng, args.n_perm)
        table.to_csv(os.path.join(args.run_dir, m.replace('/', '__'), 'per_prompt.csv'), index=False)
        summary[m] = analyse(table, rng, args.n_boot)
        print(m, json.dumps({k: {i: np.round(v, 3).tolist() for i, v in d.items()} if k != 'n' else d
                             for k, d in summary[m].items()}), flush=True)
    with open(os.path.join(args.run_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    plot(summary, args.out)
    print(f'wrote {args.run_dir}/summary.json and {args.out}.pdf/.png')


if __name__ == '__main__':
    main()
