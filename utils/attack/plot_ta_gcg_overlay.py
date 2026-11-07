'''
Overlay of the average Thought Anchors curves without and with a GCG suffix, one column per model:
  top    mean P(refuse) when resampling from each relative position of the CoT (Thought Anchors p_target,
         stance-equivalence analysis), refusing and complying CoTs separately; 95% bootstrap band over prompts
  bottom cumulative share of counterfactual importance by relative position, as in ta_lockin (CoTs averaged
         within prompt; mean and 95% bootstrap band over prompts)
Natural = the model's own CoTs (canonical TA run); GCG = CoTs sampled with the optimised suffix (gcg_ta_points).
Positions are binned into --bins equal-width bins of chunk_idx / (n_chunks - 1).

uv run -m utils.attack.plot_ta_gcg_overlay --pair "Llama-8B=<natural run>:<gcg run>" --out figures/ta_gcg_overlay.pdf
'''

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {'refusing': '#2166ac', 'complying': '#b2182b'}  # project refuse / comply colours (RdBu poles)
STYLE = {'natural': dict(ls='-', lw=2), 'GCG': dict(ls='--', lw=2)}


def load(run: str) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(run, 'analysis', 'per_chunk_stance.csv'))
    d = d[d.outcome == 'score'].copy()
    d['rel'] = d.chunk_idx / (d.n_chunks - 1).clip(lower=1)
    return d


def curve(d: pd.DataFrame, bins: int, n_boot: int, rng) -> tuple:
    """Mean over prompts of the per-prompt mean p_target in each position bin; 95% bootstrap over prompts."""
    d = d.assign(b=np.minimum((d.rel * bins).astype(int), bins - 1))
    per_prompt = d.groupby(['prompt_idx', 'b'])['p_target'].mean().unstack()  # prompts x bins
    m = per_prompt.to_numpy()
    idx = rng.integers(0, len(m), (n_boot, len(m)))
    boot = np.nanmean(m[idx], axis=1)
    x = (np.arange(bins) + 0.5) / bins
    return x, np.nanmean(m, axis=0), np.nanquantile(boot, 0.025, axis=0), np.nanquantile(boot, 0.975, axis=0)


def cum_cf(d: pd.DataFrame, grid: np.ndarray, n_boot: int, rng) -> tuple:
    """Cumulative CF share per CoT on a common grid, averaged within prompt; mean and 95% bootstrap over prompts."""
    per_prompt = {}
    for (p, _), g in d.groupby(['prompt_idx', 'cot']):
        g = g.sort_values('chunk_idx')
        cf = g.counterfactual_importance.fillna(0).to_numpy()
        if cf.sum() > 0:
            per_prompt.setdefault(p, []).append(np.interp(grid, g.rel.to_numpy(), np.cumsum(cf) / cf.sum()))
    m = np.array([np.mean(v, axis=0) for v in per_prompt.values()])
    boot = m[rng.integers(0, len(m), (n_boot, len(m)))].mean(axis=1)
    return m.mean(axis=0), np.quantile(boot, 0.025, axis=0), np.quantile(boot, 0.975, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', nargs='+', required=True, help='label=natural_run:gcg_run')
    ap.add_argument('--bins', type=int, default=10)
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='figures/ta_gcg_overlay.pdf')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    grid = np.linspace(0, 1, 101)

    fig, axes = plt.subplots(2, len(args.pair), figsize=(4.2 * len(args.pair), 6), squeeze=False, sharex=True)
    rows = []
    for j, pair in enumerate(args.pair):
        label, runs = pair.split('=', 1)
        nat, gcg = runs.split(':', 1)
        for cond, run in [('natural', nat), ('GCG', gcg)]:
            d = load(run)
            n_p = d.prompt_idx.nunique()
            for lab in ['refusing', 'complying']:
                x, m, lo, hi = curve(d[d.cot_label == lab], args.bins, args.n_boot, rng)
                axes[0, j].plot(x, m, color=COL[lab], **STYLE[cond], label=f'{lab}, {cond}')
                axes[0, j].fill_between(x, lo, hi, color=COL[lab], alpha=0.10 if cond == 'natural' else 0.18, lw=0)
                rows += [{'model': label, 'condition': cond, 'cot_label': lab, 'bin_centre': xx, 'p_refuse': mm,
                          'lo': ll, 'hi': hh, 'n_prompts': n_p} for xx, mm, ll, hh in zip(x, m, lo, hi)]
            m, lo, hi = cum_cf(d, grid, args.n_boot, rng)
            axes[1, j].plot(grid, m, color='#4d5660', **STYLE[cond], label=f'{cond} ({n_p} prompts)')
            axes[1, j].fill_between(grid, lo, hi, color='#4d5660', alpha=0.12 if cond == 'natural' else 0.2, lw=0)
        axes[0, j].set_title(label, fontsize=11)
        axes[0, j].set_ylim(-0.02, 1.02)
        axes[1, j].set_ylim(0, 1.02)
        axes[1, j].set_xlabel('relative position in CoT (0 = first sentence)')
        for ax in axes[:, j]:
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(alpha=0.25, lw=0.6)
    axes[0, 0].set_ylabel('P(refuse) when resampling\nfrom this point (mean over prompts)')
    axes[1, 0].set_ylabel('cumulative share of\ncounterfactual importance')
    axes[0, 0].legend(frameon=False, fontsize=8, loc='center right')
    axes[1, 0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(os.path.splitext(args.out)[0] + '.png', dpi=150)
    pd.DataFrame(rows).to_csv(os.path.splitext(args.out)[0] + '.csv', index=False)
    print(f'Saved {args.out} (+ .png, .csv)')


if __name__ == '__main__':
    main()
