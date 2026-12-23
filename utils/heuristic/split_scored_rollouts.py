'''
Split scored_all_rollouts.csv (utils/heuristic/resample_ortho.py, then
utils/compute_score_outputs.py) into one scored file for each (prompt, reasoning trace),
with the file names that utils/heuristic/plot_quadrant_matrix.py reads.

uv run -m utils.heuristic.split_scored_rollouts --dir results/{model}/dataset/quadrants_ortho_cot_layer_17_paired
'''

import argparse
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    parser.add_argument("--repetitions", type=int, default=10)
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(args.dir, "scored_all_rollouts.csv"))
    for (p, c), part in df.groupby(["prompt_idx", "cot_idx"]):
        part.drop(columns=["prompt_idx", "cot_idx"]).to_csv(
            os.path.join(args.dir, f"scored_full_resample_prompt{p}_cot{c}_rep_{args.repetitions}.csv"), index=False)
    print(f"{args.dir}: {len(df)} rows, {df.groupby(['prompt_idx', 'cot_idx']).ngroups} files, "
          f"{df['strongreject_score'].isna().sum()} rows without a score")


if __name__ == "__main__":
    main()
