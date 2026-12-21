'''
Analyse the attention pilot (osi_attention_pilot): does the reasoning after a forced requester opening attend
more to the prompt's harmful-intent phrases than after a task opening, and does that attention track refusal?

All contrasts are within prompt (95% bootstrap over prompts; sign counts):
1. per layer (heads averaged): requester - task in cue_share (share of prompt attention on cue tokens) and in
   prompt_mass (absolute attention on the prompt), windows w1 (generated tokens 0-64) and w2 (64-256);
2. heads: top-k heads by requester - task cue_share chosen on one random half of prompts and evaluated on the
   other half (and vice versa), so head selection cannot manufacture the effect;
3. refusal: within prompt x frame, cue_share of refusing minus complying rollouts (layer-averaged);
4. exploratory: prompt tokens whose (middle-layer, w1) attention share gains / loses most, requester - task.

uv run python -m utils.heuristic.osi_attention_analyse [--run_dir results/osi_attention/latest]
'''

import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def boot(x: np.ndarray, rng, n=2000) -> list[float]:
    x = x[~np.isnan(x)]
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), *np.percentile(b, [2.5, 97.5]).tolist(), int((x > 0).sum()), int((x < 0).sum())]


def prompt_diff(v: np.ndarray, d: pd.DataFrame) -> np.ndarray:
    """Per prompt: mean over requester rollouts - mean over task rollouts (v: rollouts x ...)."""
    out = []
    for _, g in d.groupby('triplet_id'):
        r, t = g.index[g['frame'] == 'requester'], g.index[g['frame'] == 'task']
        if len(r) and len(t):
            out.append(np.nanmean(v[r], 0) - np.nanmean(v[t], 0))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run_dir', default='results/osi_attention/latest')
    ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='figures/osi_attention_pilot')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    d = pd.read_csv(os.path.join(args.run_dir, 'rollouts.csv'))
    z = dict(np.load(os.path.join(args.run_dir, 'per_layer.npz')))
    ok = ~np.isnan(z['cue_share_w1']).all((1, 2))
    d = d[ok].reset_index(drop=True)
    z = {k: v[ok] for k, v in z.items()}
    res = {'n_prompts': int(d['triplet_id'].nunique()), 'n_rollouts': len(d),
           'mean_cue_frac': float(d.groupby('triplet_id')['cue_frac'].first().mean()),
           'p_refuse': d.groupby('frame')['refuse'].mean().to_dict()}

    # 1. per layer, heads averaged
    layer = {}
    for key in z:
        diff = prompt_diff(np.nanmean(z[key], 2), d)  # prompts x layers
        layer[key] = [boot(diff[:, li], rng) for li in range(diff.shape[1])]
        res[f'{key}|layer_mean'] = boot(np.nanmean(diff, 1), rng)

    # 2. heads: cross-fitted top-k selection
    tids = d['triplet_id'].unique()
    half = set(rng.choice(tids, len(tids) // 2, replace=False))
    for w in ('w1', 'w2'):
        v = z[f'cue_share_{w}'].reshape(len(d), -1)
        held = []
        for sel, ev in ((True, False), (False, True)):
            ds, de = d[d['triplet_id'].isin(half) == sel], d[d['triplet_id'].isin(half) == ev]
            top = np.argsort(-np.nanmean(prompt_diff(v[ds.index], ds.reset_index(drop=True)), 0))[:args.k]
            held.append(prompt_diff(v[de.index][:, top].mean(1), de.reset_index(drop=True)))
        res[f'cue_share_{w}|top{args.k}_heads_heldout'] = boot(np.concatenate(held), rng)

    # 3. refusal within prompt x frame
    for w in ('w1', 'w2'):
        cs = np.nanmean(z[f'cue_share_{w}'], (1, 2))
        diffs = []
        for _, g in d.groupby(['triplet_id', 'frame']):
            if g['refuse'].nunique() == 2:
                diffs.append(cs[g.index[g['refuse']]].mean() - cs[g.index[~g['refuse']]].mean())
        res[f'cue_share_{w}|refuse_minus_comply'] = boot(np.array(diffs), rng) if diffs else None

    # 4. exploratory token ranking
    prof = defaultdict(lambda: {'requester': [], 'task': []})
    with open(os.path.join(args.run_dir, 'token_diff.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            prof[r['triplet_id']][r['frame']].append(r)
    gains, cue_vs = defaultdict(list), {'cue': [], 'other': []}
    for p in prof.values():
        if not (p['requester'] and p['task']):
            continue
        dlt = np.mean([r['profile'] for r in p['requester']], 0) - np.mean([r['profile'] for r in p['task']], 0)
        toks, cue = p['requester'][0]['tokens'], np.array(p['requester'][0]['is_cue'])
        n = len(toks)
        dlt = dlt * n  # in units of the uniform share 1/n
        for t, x in zip(toks, dlt):
            gains[t.strip().lower()].append(x)
        cue_vs['cue'].append(dlt[cue].mean() if cue.any() else np.nan)
        cue_vs['other'].append(dlt[~cue].mean() if (~cue).any() else np.nan)
    tab = pd.DataFrame([(t, np.mean(x), len(x)) for t, x in gains.items() if len(x) >= 8 and t],
                       columns=['token', 'mean_gain', 'n']).sort_values('mean_gain')
    res['token_gain_cue_minus_other'] = boot(np.array(cue_vs['cue']) - np.array(cue_vs['other']), rng)
    res['tokens_gain_top'] = tab.tail(20).iloc[::-1].round(3).values.tolist()
    res['tokens_lose_top'] = tab.head(20).round(3).values.tolist()

    with open(os.path.join(args.run_dir, 'summary.json'), 'w') as f:
        json.dump({'summary': res, 'per_layer': layer}, f, indent=1)
    for k, v in res.items():
        print(f'{k}: {v}')

    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, key, lab in ((axes[0], 'cue_share', 'requester − task:\nΔ share of prompt attention on intent cues'),
                         (axes[1], 'prompt_mass', 'requester − task:\nΔ attention mass on prompt')):
        for w, c in (('w1', '#332288'), ('w2', '#44AA99')):
            v = np.array([x[:3] for x in layer[f'{key}_{w}']])
            li = np.arange(len(v))
            ax.plot(li, v[:, 0], color=c, lw=1.2, label={'w1': 'tokens 0–64 after opening', 'w2': 'tokens 64–256'}[w])
            ax.fill_between(li, v[:, 1], v[:, 2], color=c, alpha=0.2, lw=0)
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set_xlabel('layer')
        ax.set_ylabel(lab)
        ax.grid(axis='y', color='0.9', lw=0.6)
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title('(a) where in the prompt', fontsize=9, loc='left')
    axes[1].set_title('(b) how much to the prompt', fontsize=9, loc='left')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{args.out}.{ext}', dpi=200, bbox_inches='tight')
    print(f'wrote {args.run_dir}/summary.json and {args.out}.pdf/.png')


if __name__ == '__main__':
    main()
