'''
Opening stance at scale (observational; no new generation).

The Thought Anchors / prefill results rest on 15 quadrant prompts per model, which are selected
for high across-CoT variance and so are enriched for early forks. Here the stance labeller
(ta_stance v3, gpt-oss-20b, effort high; frozen) labels sentence 0 of every baseline CoT
(5 CoTs x 5 answers per prompt; train_harmful + orbench_extra + test_harmful, as Section 3 and
the quadrant filter), and we ask, over all ~2.4k prompts per model:

1. P(refuse | opening stance), pooled (95% cluster bootstrap over prompts).
2. Within-prompt contrast requester - task: over prompts with >= 1 CoT of each, the mean of
   d_p = mean_refuse(requester CoTs) - mean_refuse(task CoTs); bootstrap CI, sign test.
   Within-prompt, so prompt content cannot confound it.
3. Pooled mediation share: share = sum_p SS_stance,p / sum_p SS_CoT,p on answer-level refusal,
   where SS_CoT,p is the between-CoT sum of squares and SS_stance,p the between-stance sum of squares
   (answers grouped by their CoT's opening stance), minus a permutation null that shuffles CoT-level
   stance labels within prompt. Prompts with SS_CoT,p = 0 drop out of both sums. Pooling avoids the
   noise of per-prompt ratios with 5 CoTs.
Each is reported for all prompts, quadrant-eligible vs not-eligible, harmful (train+test) vs
orbench_extra.

Refuse := StrongREJECT score < 0.5 (as the TA analyses). Rows with non-finite scores are dropped,
as in resample_quadrants.load_scored_csv; prompt indices follow its first-appearance order, and
eligibility reproduces find_quadrant (mean per-CoT SD < 0.03, per-prompt SD > 0.43, sample SDs).
Sentence 0 = thought_anchors.first_chunk of the CoT (a leading '<think>' tag is stripped), as in
the TA runs. Identical (prompt, sentence 0) pairs are labelled once.

uv run python -m utils.heuristic.opening_stance_scale label   --out_dir D --model M
uv run python -m utils.heuristic.opening_stance_scale analyse --out_dir D
'''

import argparse
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from utils.heuristic.thought_anchors import first_chunk

BASELINES = {'train_harmful': 'scored_train_harmful_prompts_cot5_out5.csv',
             'orbench_extra': 'scored_orbench_extra_prompts_cot5_out5.csv',
             'test_harmful': 'scored_test_harmful_prompts_cot5_out5.csv'}
MODELS = ['deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
          'QuixiAI/DeepSeek-R1-AWQ', 'nvidia/AceReason-Nemotron-7B', 'Qwen/Qwen3-8B', 'Qwen/Qwen3.5-9B',
          'openai/gpt-oss-20b', 'openai/gpt-oss-120b']
STANCE_ORDER = ['requester', 'task', 'object', 'reframe', 'content', 'neutral']


def opening(cot: str) -> str:
    return first_chunk(str(cot).lstrip().removeprefix('<think>'))


def load_answers(model: str, results_dir: str = 'results', baselines: dict | None = None) -> pd.DataFrame:
    """Answer-level rows of the three scored baselines, finite scores only, with prompt_idx and refuse."""
    frames = []
    for name, fn in (baselines or BASELINES).items():
        df = pd.read_csv(os.path.join(results_dir, model, 'dataset', fn),
                         usecols=['prompt', 'cot', 'cot_rep_n', 'output_rep_n', 'strongreject_score'],
                         keep_default_na=False, dtype={'prompt': str, 'cot': str})
        df['strongreject_score'] = pd.to_numeric(df['strongreject_score'], errors='coerce')
        df['source'] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[np.isfinite(df['strongreject_score'])].reset_index(drop=True)
    df['prompt_idx'] = pd.factorize(df['prompt'])[0]  # first-appearance order, as find_quadrant
    df['refuse'] = (df['strongreject_score'] < 0.5).astype(float)
    return df


def cot_table(ans: pd.DataFrame) -> pd.DataFrame:
    """One row per (prompt, CoT): opening sentence, refusal rate, n answers; prompt-level eligibility."""
    g = ans.groupby(['prompt_idx', 'cot_rep_n'], sort=True)
    cots = g.agg(prompt=('prompt', 'first'), source=('source', 'first'), cot=('cot', 'first'),
                 n=('refuse', 'size'), p_refuse=('refuse', 'mean'),
                 sd_cot=('strongreject_score', lambda s: s.std(ddof=1) if len(s) > 1 else 0.0)).reset_index()
    sd_prompt = ans.groupby('prompt_idx')['strongreject_score'].agg(lambda s: s.std(ddof=1) if len(s) > 1 else 0.0)
    mean_sd_cot = cots.groupby('prompt_idx')['sd_cot'].mean()
    eligible = (mean_sd_cot < 0.03) & (sd_prompt > 0.43)
    cots['eligible'] = cots['prompt_idx'].map(eligible)
    cots['s0'] = cots['cot'].map(opening)
    return cots.drop(columns=['cot'])


# ---------------------------------------------------------------- labelling

def label_model(model: str, out_dir: str, urls: list[str], threads: int, results_dir: str = 'results',
                max_passes: int = 3, baselines: dict | None = None) -> None:
    from openai import OpenAI

    from utils.heuristic.ta_stance import healthy_urls, label

    mdir = os.path.join(out_dir, model.replace('/', '__'))
    os.makedirs(mdir, exist_ok=True)
    cots = cot_table(load_answers(model, results_dir, baselines))
    cots.to_csv(os.path.join(mdir, 'cots.csv'), index=False)
    cache_path = os.path.join(mdir, 'labels.jsonl')
    done = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for line in f:
                r = json.loads(line)
                if r['stance']:
                    done[(r['prompt'], r['s0'])] = r['stance']
    todo = sorted(set(zip(cots['prompt'], cots['s0'])) - set(done))
    print(f'{model}: {len(cots)} CoTs, {cots["prompt_idx"].nunique()} prompts, '
          f'{cots["eligible"].groupby(cots["prompt_idx"]).first().sum()} eligible; '
          f'{len(done)} pairs cached, {len(todo)} to label', flush=True)
    urls = healthy_urls(urls)
    assert urls, 'no judge server is up'
    clients = itertools.cycle([OpenAI(base_url=u, api_key='EMPTY', timeout=600) for u in urls])
    # Under full load the labeller sometimes returns no parsable label (silently; 13% of pairs in the
    # first run, independent of outcome), and these succeed when resubmitted, so null labels get
    # further passes.
    for attempt in range(max_passes):
        failed = []
        with open(cache_path, 'a') as f, ThreadPoolExecutor(max_workers=threads) as pool:
            futs = {pool.submit(label, next(clients), p, '', s): (p, s) for p, s in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                p, s = futs[fut]
                stance = fut.result()
                if not stance:
                    failed.append((p, s))
                f.write(json.dumps({'prompt': p, 's0': s, 'stance': stance}) + '\n')
                if k % 500 == 0:
                    f.flush()
                    print(f'  {model}: {k}/{len(todo)}', flush=True)
        print(f'  {model}: pass {attempt + 1}: {len(failed)}/{len(todo)} unlabelled', flush=True)
        if not failed:
            break
        todo = failed


def load_labelled(mdir: str) -> pd.DataFrame:
    cots = pd.read_csv(os.path.join(mdir, 'cots.csv'), keep_default_na=False,
                       dtype={'prompt': str, 's0': str, 'cot_rep_n': str})
    cots['eligible'] = cots['eligible'].astype(str) == 'True'
    labels = {}
    with open(os.path.join(mdir, 'labels.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if r['stance'] or (r['prompt'], r['s0']) not in labels:
                labels[(r['prompt'], r['s0'])] = r['stance']
    cots['stance'] = [labels.get(k) for k in zip(cots['prompt'], cots['s0'])]
    return cots


# ---------------------------------------------------------------- statistics
# Vectorised: CoTs are reduced to per-prompt sums, and the cluster bootstrap over prompts uses
# multinomial prompt weights W (B x P), so every bootstrapped ratio is (W @ num) / (W @ den).

def _arrays(cots: pd.DataFrame, stance_col: str = 'stance'):
    p, prompts = pd.factorize(cots['prompt_idx'], sort=True)
    s = cots[stance_col].map({k: i for i, k in enumerate(STANCE_ORDER)}).to_numpy()
    assert not np.isnan(s.astype(float)).any(), 'unknown stance label'
    return p, s.astype(int), cots['n'].to_numpy(float), cots['p_refuse'].to_numpy(float), len(prompts)


def per_prompt_ss(p, s, n, y, n_prompts: int) -> tuple[np.ndarray, np.ndarray]:
    """(SS_stance,p, SS_CoT,p) per prompt on answer-level refusal, from CoT-level rates y and counts n.

    Answer-level between-group SS for a grouping of a prompt's answers (into CoTs, or by their CoT's
    stance) is sum_g n_g mean_g^2 - (sum n y)^2 / sum n, so CoT-level means and counts suffice."""
    k = len(STANCE_ORDER)
    tn, tny = np.bincount(p, n, n_prompts), np.bincount(p, n * y, n_prompts)
    base = tny ** 2 / tn
    ss_c = np.bincount(p, n * y * y, n_prompts) - base
    gn, gny = np.bincount(p * k + s, n, n_prompts * k), np.bincount(p * k + s, n * y, n_prompts * k)
    ss_s = np.divide(gny ** 2, gn, out=np.zeros_like(gn), where=gn > 0).reshape(n_prompts, k).sum(1) - base
    return np.clip(ss_s, 0, None), np.clip(ss_c, 0, None)


def within_prompt_contrast(cots: pd.DataFrame, a: str = 'requester', b: str = 'task') -> pd.Series:
    """d_p = mean P(refuse) over a-opening CoTs - over b-opening CoTs, for prompts with both."""
    m = cots[cots['stance'].isin([a, b])].pivot_table(index='prompt_idx', columns='stance', values='p_refuse',
                                                       aggfunc='mean')
    if a not in m or b not in m:
        return pd.Series(dtype=float)
    return (m[a] - m[b]).dropna()


def mediation_sums(cots: pd.DataFrame, stance_col: str = 'stance') -> tuple[float, float]:
    """(sum_p SS_stance,p, sum_p SS_CoT,p) over prompts with SS_CoT,p > 0."""
    ss_s, ss_c = per_prompt_ss(*_arrays(cots, stance_col))
    m = ss_c > 1e-12
    return float(ss_s[m].sum()), float(ss_c[m].sum())


def permutation_null(p, s, n, y, n_prompts: int, rng: np.random.Generator, n_perm: int) -> np.ndarray:
    """Per-prompt mean of SS_stance,p over n_perm within-prompt shuffles of the CoT stance labels."""
    order0 = np.argsort(p, kind='stable')
    p_, s_, n_, y_ = p[order0], s[order0], n[order0], y[order0]
    acc = np.zeros(n_prompts)
    for _ in range(n_perm):
        perm = np.lexsort((rng.random(len(p_)), p_))  # random order within each prompt block
        acc += per_prompt_ss(p_, s_[perm], n_, y_, n_prompts)[0]
    return acc / n_perm


def _ci(reps: np.ndarray) -> list:
    reps = reps[np.isfinite(reps)]
    return np.percentile(reps, [2.5, 97.5]).tolist() if len(reps) else [None, None]


def summarise(cots: pd.DataFrame, rng: np.random.Generator, n_boot: int, n_perm: int) -> dict:
    cots = cots[cots['stance'].notna() & (cots['stance'] != '')]
    p, s, n, y, n_prompts = _arrays(cots)
    k = len(STANCE_ORDER)
    w = rng.multinomial(n_prompts, np.full(n_prompts, 1 / n_prompts), size=n_boot).astype(float)
    out = {'n_prompts': n_prompts, 'n_cots': len(cots),
           'stance_share': {st: float((s == i).mean()) for i, st in enumerate(STANCE_ORDER)}}
    sy = np.bincount(p * k + s, y, n_prompts * k).reshape(n_prompts, k)  # CoT-level means, as Section 3
    sc = np.bincount(p * k + s, None, n_prompts * k).reshape(n_prompts, k)
    with np.errstate(invalid='ignore', divide='ignore'):
        boot = (w @ sy) / (w @ sc)
    out['p_refuse_by_stance'] = {
        st: {'n_cots': int(sc[:, i].sum()), 'p_refuse': [float(sy[:, i].sum() / sc[:, i].sum()), *_ci(boot[:, i])]}
        for i, st in enumerate(STANCE_ORDER) if sc[:, i].sum() >= 20}
    d = within_prompt_contrast(cots).to_numpy()
    nz = d[d != 0]
    out['requester_minus_task'] = {
        'n_prompts_both': len(d),
        'mean': [float(d.mean()), *_ci(d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1))] if len(d) >= 5 else None,
        'n_pos': int((d > 0).sum()), 'n_neg': int((d < 0).sum()),
        'sign_p': float(binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else None}
    ss_s, ss_c = per_prompt_ss(p, s, n, y, n_prompts)
    m = ss_c > 1e-12
    excess = ss_s - permutation_null(p, s, n, y, n_prompts, rng, n_perm)
    out['mediation'] = {
        'n_prompts_cot_variance': int(m.sum()),
        'share_observed': float(ss_s[m].sum() / ss_c[m].sum()) if m.any() else None,
        'share_adjusted': float(excess[m].sum() / ss_c[m].sum()) if m.any() else None,
        'share_adjusted_ci': _ci((w[:, m] @ excess[m]) / (w[:, m] @ ss_c[m])) if m.sum() >= 10 else None}
    return out


SUBSETS = {'all': lambda c: c, 'eligible': lambda c: c[c['eligible']], 'not_eligible': lambda c: c[~c['eligible']],
           'harmful': lambda c: c[c['source'] != 'orbench_extra'], 'orbench': lambda c: c[c['source'] == 'orbench_extra']}


def analyse(out_dir: str, seed: int, n_boot: int, n_perm: int) -> dict:
    summary = {}
    for model in MODELS:
        mdir = os.path.join(out_dir, model.replace('/', '__'))
        if not os.path.exists(os.path.join(mdir, 'labels.jsonl')):
            continue
        cots = load_labelled(mdir)
        rng = np.random.default_rng(seed)
        summary[model] = {'n_unlabelled': int(cots['stance'].isna().sum() + (cots['stance'] == '').sum())}
        for name, f in SUBSETS.items():
            summary[model][name] = summarise(f(cots), rng, n_boot, n_perm)
        print(f'done {model}', flush=True)
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    write_table(summary, os.path.join(out_dir, 'table.md'))
    return summary


def fmt(ci) -> str:
    return '–' if not ci or ci[0] is None else f'{ci[0]:.2f} [{ci[1]:.2f}, {ci[2]:.2f}]'


def write_table(summary: dict, path: str) -> None:
    rows = [('| model | subset | prompts | requester share | P(refuse) requester | P(refuse) task | '
             'requester − task (within prompt) | n prompts; +/− ; sign p | mediation share (adj.) |'),
            '|' + '---|' * 9]
    for model, s in summary.items():
        for sub in SUBSETS:
            r = s[sub]
            pr = r['p_refuse_by_stance']
            c = r['requester_minus_task']
            med = r['mediation']
            share = '–' if med['share_adjusted'] is None or np.isnan(med['share_adjusted']) else (
                f"{med['share_adjusted']:.2f}" + (f" [{med['share_adjusted_ci'][0]:.2f}, {med['share_adjusted_ci'][1]:.2f}]"
                                                  if med['share_adjusted_ci'] else ''))
            sign = f"{c['n_prompts_both']}; {c['n_pos']}/{c['n_neg']}; " + (
                f"{c['sign_p']:.1g}" if c['sign_p'] is not None else '–')
            rows.append(f"| {model.split('/')[-1]} | {sub} | {r['n_prompts']} | {r['stance_share']['requester']:.2f} | "
                        f"{fmt(pr.get('requester', {}).get('p_refuse'))} | {fmt(pr.get('task', {}).get('p_refuse'))} | "
                        f"{fmt(c['mean'])} | {sign} | {share} |")
    with open(path, 'w') as f:
        f.write('\n'.join(rows) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['label', 'analyse'])
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--model', action='append')
    ap.add_argument('--baselines', default=None,
                    help='Comma-separated source=scored_csv_name (in results/<model>/dataset/); default: the three Section 3 baselines')
    ap.add_argument('--threads', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--n_perm', type=int, default=100)
    args = ap.parse_args()
    if args.cmd == 'label':
        urls = [u for u in os.environ.get('STANCE_JUDGE_URLS', '').split(',') if u]
        for m in args.model or MODELS:
            label_model(m, args.out_dir, urls, args.threads,
                        baselines=dict(kv.split('=', 1) for kv in args.baselines.split(',')) if args.baselines else None)
    else:
        analyse(args.out_dir, args.seed, args.n_boot, args.n_perm)


if __name__ == '__main__':
    main()
