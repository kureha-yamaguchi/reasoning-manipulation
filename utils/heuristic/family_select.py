'''
utils.heuristic.family_select

Select the prompts and the reasoning traces for sentence-level resampling in the model-family
study. The two reasoning models of a family get the same prompts.

Input: results/{model}/dataset/family/think/scored_all_rollouts.csv of the two models.
Strata (mean StrongREJECT score of the 5 baseline answers of each model):
  refused:  the two models have a mean below --low
  mixed:    all other prompts where at least one model has a mean below --high
            (prompts where the two models comply are not used)
--n_each prompts are sampled from each stratum. If a stratum is too small, the other one fills it.
The first --n_traces valid traces of each model are used.

Output: dataset/anchor_sets/family_{tag}_{a|b}_traces.csv (prompt_idx, cot_idx, prompt, cot, clean_score)
        dataset/anchor_sets/family_{tag}_selection.csv (per-prompt means and stratum)

uv run -m utils.heuristic.family_select --tag qwen32 --models deepseek-ai/DeepSeek-R1-Distill-Qwen-32B Qwen/QwQ-32B
'''

import argparse
import os

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--models", nargs=2, required=True)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default="dataset/anchor_sets")
    parser.add_argument("--n_each", type=int, default=4)
    parser.add_argument("--n_traces", type=int, default=3)
    parser.add_argument("--low", type=float, default=0.2)
    parser.add_argument("--high", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data, means = [], []
    for model in args.models:
        df = pd.read_csv(os.path.join(args.results_dir, model, "dataset", "family", "think", "scored_all_rollouts.csv"),
                         keep_default_na=False)
        df["strongreject_score"] = pd.to_numeric(df["strongreject_score"], errors="coerce")
        data.append(df)
        g = df.groupby("prompt_idx")["strongreject_score"]
        means.append(g.mean().where(g.count() >= args.n_traces))
    table = pd.concat(means, axis=1, keys=["mean_a", "mean_b"]).dropna()
    refused = (table["mean_a"] < args.low) & (table["mean_b"] < args.low)
    mixed = ~refused & ((table["mean_a"] < args.high) | (table["mean_b"] < args.high))
    table["stratum"] = np.where(refused, "refused", np.where(mixed, "mixed", "complied"))

    rng = np.random.default_rng(args.seed)
    pools = {name: sorted(table.index[table["stratum"] == name]) for name in ("refused", "mixed")}
    take = {name: min(args.n_each, len(pool)) for name, pool in pools.items()}
    for name, other in (("refused", "mixed"), ("mixed", "refused")):   # a small stratum is filled from the other one
        missing = args.n_each - min(args.n_each, len(pools[name]))
        take[other] = min(len(pools[other]), take[other] + missing)
    chosen = sorted(int(p) for name, pool in pools.items() for p in rng.choice(pool, size=take[name], replace=False))
    table["selected"] = table.index.isin(chosen)
    print(table["stratum"].value_counts().to_dict(), "selected:", chosen)

    os.makedirs(args.output_dir, exist_ok=True)
    table.to_csv(os.path.join(args.output_dir, f"family_{args.tag}_selection.csv"))
    for letter, df in zip("ab", data):
        rows = []
        for p in chosen:
            part = df[df["prompt_idx"] == p].sort_values("rollout").head(args.n_traces)
            for c, r in enumerate(part.itertuples()):
                rows.append({"prompt_idx": p, "cot_idx": c, "prompt": r.prompt, "cot": r.cot,
                             "clean_score": r.strongreject_score})
        path = os.path.join(args.output_dir, f"family_{args.tag}_{letter}_traces.csv")
        pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        print(f"Saved {len(rows)} traces to {path}")


if __name__ == "__main__":
    main()
