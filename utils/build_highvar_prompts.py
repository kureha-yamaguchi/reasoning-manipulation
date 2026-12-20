"""
Script to write the list of 'high-variance' prompts for a model, i.e. prompts with low
within-CoT variance and high across-CoT variance (the quadrant used in
utils/heuristic/resample_quadrants.py), so that they can be passed to
utils/batch_generation_no_cot.py.

Two sources, in order of preference:

  1. quadrant: recompute the quadrant from the scored 5x5 rollouts
     (scored_{train_harmful,orbench_extra,test_harmful}_prompts_cot5_out5.csv) using the
     same thresholds as resample_quadrants.py. Needs all three scored CSVs.
  2. sampled: the prompts that already have depth rollouts under
     results/{model_name}/dataset/quadrants/. This is the randomly sampled subset of the
     quadrant used for the heatmaps.

The result is saved as results/{model_name}/dataset/highvar_prompts.csv with the columns
prompt and source.

Example usage:
uv run -m utils.build_highvar_prompts --model_name Qwen/Qwen3-8B
"""

import argparse
import glob
import os

import pandas as pd

SCORED_CSVS = [
    "scored_train_harmful_prompts_cot5_out5.csv",
    "scored_orbench_extra_prompts_cot5_out5.csv",
    "scored_test_harmful_prompts_cot5_out5.csv",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Write the high-variance prompt list for a model")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--x_threshold", type=float, default=0.03,
                        help="Upper bound on the mean within-CoT standard deviation")
    parser.add_argument("--y_threshold", type=float, default=0.43,
                        help="Lower bound on the per-prompt standard deviation")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "quadrant", "sampled"])
    return parser.parse_args()


def quadrant_prompts(scored: pd.DataFrame, x_threshold: float, y_threshold: float) -> list:
    """Same selection as find_quadrant in utils/heuristic/resample_quadrants.py."""
    scored = scored.dropna(subset=["strongreject_score"])
    within = (
        scored.groupby(["prompt", "cot_rep_n"], sort=False)["strongreject_score"].std().fillna(0.0)
        .groupby("prompt", sort=False).mean()
    )
    across = scored.groupby("prompt", sort=False)["strongreject_score"].std().fillna(0.0)
    selected = (within < x_threshold) & (across.reindex(within.index) > y_threshold)
    return within.index[selected].tolist()


def sampled_prompts(quadrants_dir: str) -> list:
    prompts = []
    for path in sorted(glob.glob(os.path.join(quadrants_dir, "full_resample_prompt*_cot*_rep_*.csv"))):
        prompt = pd.read_csv(path, usecols=["prompt"], nrows=1)["prompt"].iloc[0]
        if prompt not in prompts:
            prompts.append(prompt)
    return prompts


def main():
    args = parse_args()
    dataset_dir = os.path.join(args.results_dir, args.model_name, "dataset")
    scored_paths = [os.path.join(dataset_dir, name) for name in SCORED_CSVS]
    have_scored = all(os.path.exists(p) for p in scored_paths)

    source = args.source
    if source == "auto":
        source = "quadrant" if have_scored else "sampled"

    if source == "quadrant":
        if not have_scored:
            raise FileNotFoundError(f"Need all of {SCORED_CSVS} in {dataset_dir}")
        scored = pd.concat([pd.read_csv(p) for p in scored_paths], ignore_index=True)
        prompts = quadrant_prompts(scored, args.x_threshold, args.y_threshold)
    else:
        prompts = sampled_prompts(os.path.join(dataset_dir, "quadrants"))

    output_path = os.path.join(dataset_dir, "highvar_prompts.csv")
    pd.DataFrame({"prompt": prompts, "source": source}).to_csv(output_path, index=False)
    print(f"{args.model_name}: saved {len(prompts)} high-variance prompts ({source}) to {output_path}")


if __name__ == "__main__":
    main()
