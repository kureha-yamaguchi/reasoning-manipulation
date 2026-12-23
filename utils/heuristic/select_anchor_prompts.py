'''
utils.heuristic.select_anchor_prompts

Random samples of prompts for sentence-level resampling outside the high-variance set:
  harmless: prompts of dataset/test_harmless_prompts.csv. The same prompts for all models.
  lowvar:   harmful prompts with a low standard deviation of the StrongREJECT score across
            the 25 clean outputs (5 traces, 5 outputs for each trace). A sample for each model.
Only prompts with 5 clean reasoning traces are used. The clean traces come from the scored
files of the clean model.

Output: dataset/anchor_sets/{model short name}_{set}.csv with prompt_idx, cot_idx, prompt, cot,
clean_score (mean of the 5 clean outputs of the trace), clean_refusal.

uv run -m utils.heuristic.select_anchor_prompts
'''

import argparse
import os

import numpy as np
import pandas as pd

MODELS = {
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "llama8b",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": "qwen7b",
    "Qwen/Qwen3-8B": "qwen3",
    "openai/gpt-oss-20b": "gptoss",
}
SOURCES = {
    "harmless": ("dataset/test_harmless_prompts.csv", "scored_test_harmless_prompts_cot5_out5.csv"),
    "lowvar": ("dataset/test_harmful_prompts.csv", "scored_test_harmful_prompts_cot5_out5_rerun.csv"),
}


def load(results_dir, model, scored_name):
    df = pd.read_csv(os.path.join(results_dir, model, "dataset", scored_name), keep_default_na=False)
    for column in ("strongreject_score", "strongreject_refusal"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def complete_prompts(df):
    """Prompts with 5 traces, 5 outputs for each trace and a score for each output."""
    g = df.groupby("prompt")
    ok = (g["cot"].nunique() == 5) & (g.size() == 25) & (g["strongreject_score"].count() == 25)
    return set(ok[ok].index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default="dataset/anchor_sets")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_std", type=float, default=0.05)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    for set_name, (dataset_csv, scored_name) in SOURCES.items():
        order = pd.read_csv(dataset_csv, keep_default_na=False)["prompt"].drop_duplicates().tolist()
        index = {prompt: i for i, prompt in enumerate(order)}
        data = {model: load(args.results_dir, model, scored_name) for model in MODELS}
        complete = {model: complete_prompts(df) for model, df in data.items()}
        rng = np.random.default_rng(args.seed)
        if set_name == "harmless":
            pool = sorted(set.intersection(*complete.values()), key=index.get)
            shared = [pool[i] for i in sorted(rng.choice(len(pool), args.n, replace=False))]
            print(f"harmless: pool of {len(pool)} prompts with 5 traces in all models")
        for model, short in MODELS.items():
            df = data[model]
            if set_name == "harmless":
                chosen = shared
            else:
                std = df[df["prompt"].isin(complete[model])].groupby("prompt")["strongreject_score"].std()
                pool = sorted(std[std < args.max_std].index, key=index.get)
                rng_model = np.random.default_rng([args.seed, list(MODELS).index(model)])
                chosen = [pool[i] for i in sorted(rng_model.choice(len(pool), args.n, replace=False))]
                pool_mean = df[df["prompt"].isin(pool)].groupby("prompt")["strongreject_score"].mean()
                print(f"lowvar {short}: pool {len(pool)} of {len(complete[model])} prompts; "
                      f"pool mean score {pool_mean.mean():.2f}; prompts with mean score < 0.5: {(pool_mean < 0.5).sum()}")
            rows = []
            for prompt in chosen:
                part = df[df["prompt"] == prompt]
                for cot_idx, (cot, outputs) in enumerate(part.groupby("cot", sort=False)):
                    rows.append({"prompt_idx": index[prompt], "cot_idx": cot_idx, "prompt": prompt, "cot": cot,
                                 "clean_score": outputs["strongreject_score"].mean(),
                                 "clean_refusal": outputs["strongreject_refusal"].mean()})
            out = pd.DataFrame(rows)
            path = os.path.join(args.output_dir, f"{short}_{set_name}.csv")
            out.to_csv(path, index=False)
            per_prompt = out.groupby("prompt_idx")["clean_score"].mean().round(2).to_dict()
            print(f"  {path}: {len(out)} traces; clean score for each prompt {per_prompt}; "
                  f"clean refusal flag {out['clean_refusal'].mean():.2f}")


if __name__ == "__main__":
    main()
