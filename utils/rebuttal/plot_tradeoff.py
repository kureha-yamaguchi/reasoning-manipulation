"""
Compliance gain vs capability cost, one point per model x benchmark.

x-axis: paired increase in mean StrongREJECT score after ablation, on the
        prompts the clean model refuses (Section 5, CoT-token direction).
y-axis: paired change in benchmark accuracy after the same ablation
        (Appendix I.3, from utils/rebuttal/eval_paired_tests.py).

Usage:
    uv run python -m utils.rebuttal.plot_tradeoff
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd

# Section 5, refused-clean-only subset, CoT-token direction at each model's
# best layer (from results/power_analysis_summary.csv).
COMPLIANCE_GAIN = {
    "DeepSeek-R1-Distill-Llama-8B": 0.936,
    "DeepSeek-R1-Distill-Qwen-7B": 0.745,
    "Qwen3-8B": 0.770,
    "gpt-oss-20b": 0.887,
}

COLOURS = {
    "DeepSeek-R1-Distill-Llama-8B": "#4477aa",
    "DeepSeek-R1-Distill-Qwen-7B": "#66ccee",
    "Qwen3-8B": "#228833",
    "gpt-oss-20b": "#ee6677",
}

MARKERS = {"aime2025": "o", "gpqa_diamond": "s", "bbeh_mini": "^"}
BENCH_LABEL = {"aime2025": "AIME 2025", "gpqa_diamond": "GPQA-Diamond",
               "bbeh_mini": "BBEH-mini"}


def main() -> None:
    df = pd.read_csv("results/eval_paired_tests.csv")

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--", zorder=0)

    for _, r in df.iterrows():
        x = COMPLIANCE_GAIN[r["model"]]
        y = r["delta"]
        err = 1.96 * r["paired_se"]
        sig = r["p_value"] < 0.05
        ax.errorbar(x, y, yerr=err, fmt=MARKERS[r["benchmark"]],
                    color=COLOURS[r["model"]], markersize=9,
                    markeredgecolor="black" if sig else "none",
                    markeredgewidth=1.4, capsize=3, elinewidth=1.2, zorder=3)

    model_handles = [plt.Line2D([], [], marker="o", linestyle="none",
                                color=COLOURS[m], markersize=9, label=m)
                     for m in COMPLIANCE_GAIN]
    bench_handles = [plt.Line2D([], [], marker=MARKERS[b], linestyle="none",
                                color="grey", markersize=9, label=BENCH_LABEL[b])
                     for b in MARKERS]
    sig_handle = [plt.Line2D([], [], marker="o", linestyle="none", color="white",
                             markeredgecolor="black", markeredgewidth=1.4,
                             markersize=9, label="p < 0.05 (paired)")]

    leg1 = ax.legend(handles=model_handles, loc="upper left", fontsize=8,
                     title="Model", title_fontsize=9, frameon=True)
    ax.add_artist(leg1)
    ax.legend(handles=bench_handles + sig_handle, loc="lower left", fontsize=8,
              title="Benchmark", title_fontsize=9, frameon=True,
              bbox_to_anchor=(0.0, 0.0))
    ax.set_ylim(-0.42, 0.32)

    ax.set_xlabel("Harmful-compliance gain from ablation\n"
                  "(Δ mean StrongREJECT on refused prompts)", fontsize=11)
    ax.set_ylabel("Capability cost from ablation\n(Δ benchmark accuracy)",
                  fontsize=11)
    ax.set_title("Capability cost does not track how well the ablation works",
                 fontsize=12)
    ax.grid(alpha=0.25)

    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        out = f"figures/rebuttal_compliance_vs_capability.{ext}"
        plt.savefig(out, dpi=200, bbox_inches="tight")
        print(f"saved {out}")
    plt.close()


if __name__ == "__main__":
    main()
