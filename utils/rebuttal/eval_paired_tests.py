"""
Paired significance tests for the capability-degradation claim (Appendix I.3).

Both the base and ablated model answer the *same* benchmark questions, so the
correct test is paired, not a difference of two independent accuracies.
For 1-epoch benchmarks (aime2025, bbeh_mini) that is McNemar's exact test on
the discordant pairs; for 4-epoch gpqa_diamond we average each question over
its epochs and run a paired Wilcoxon / t-test across questions.

Usage:
    uv run python -m utils.rebuttal.eval_paired_tests
"""
from __future__ import annotations

import glob
import json
import math
import os
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

MODELS = {
    "Qwen3-8B": ("results/Qwen/Qwen3-8B", "ortho_model_cot_layer_23"),
    "gpt-oss-20b": ("results/openai/gpt-oss-20b", "ortho_model_cot_layer_19"),
    "DeepSeek-R1-Distill-Llama-8B": (
        "results/deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "ortho_model_cot_layer_23"),
    "DeepSeek-R1-Distill-Qwen-7B": (
        "results/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "ortho_model_cot_layer_21"),
}

BENCHMARKS = ["aime2025", "gpqa_diamond", "bbeh_mini"]


def score_to_float(v) -> float | None:
    """Inspect scorers emit 'C'/'I' letters or raw numbers; normalise to 0/1."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        if v.upper() in ("C", "CORRECT"):
            return 1.0
        if v.upper() in ("I", "INCORRECT"):
            return 0.0
        try:
            return float(v)
        except ValueError:
            return None
    return None


def load_samples(eval_path: str) -> dict[tuple, float]:
    """Return {(sample_id, epoch): score} for one .eval log."""
    out: dict[tuple, float] = {}
    with zipfile.ZipFile(eval_path) as z:
        for name in z.namelist():
            if not name.startswith("samples/"):
                continue
            try:
                d = json.load(z.open(name))
            except (json.JSONDecodeError, KeyError):
                continue
            scores = d.get("scores") or {}
            if not scores:
                continue
            first = next(iter(scores.values()))
            val = score_to_float(first.get("value") if isinstance(first, dict) else first)
            if val is None:
                continue
            out[(d.get("id"), d.get("epoch"))] = val
    return out


def latest_eval(dirpath: str, benchmark: str) -> str | None:
    """Most recent completed .eval log for a benchmark in a directory."""
    pat = benchmark.replace("_", "-")
    cands = [f for f in glob.glob(os.path.join(dirpath, "eval_results", "*.eval"))
             if pat in os.path.basename(f) or benchmark in os.path.basename(f)]
    best, best_n = None, -1
    for f in sorted(cands):
        try:
            with zipfile.ZipFile(f) as z:
                h = json.load(z.open("header.json"))
        except (zipfile.BadZipFile, KeyError, json.JSONDecodeError):
            continue
        r = h.get("results") or {}
        n = r.get("completed_samples") or 0
        # prefer the most complete run; ties broken by recency (sorted order)
        if n >= best_n:
            best, best_n = f, n
    return best


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided binomial test against p=0.5
    p = 2.0 * stats.binom.cdf(k, n, 0.5)
    return float(min(1.0, p))


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values) for a family of tests."""
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    # enforce monotonicity from the largest p downwards
    q = np.empty(m)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def analyse(model: str, benchmark: str) -> dict | None:
    base_dir, ortho_sub = MODELS[model]
    base_log = latest_eval(base_dir, benchmark)
    ortho_log = latest_eval(os.path.join(base_dir, ortho_sub), benchmark)
    if not base_log or not ortho_log:
        return None
    base = load_samples(base_log)
    ortho = load_samples(ortho_log)
    if not base or not ortho:
        return None

    # collapse epochs -> per-question mean accuracy
    def by_question(d):
        agg = defaultdict(list)
        for (sid, _ep), v in d.items():
            agg[sid].append(v)
        return {k: float(np.mean(v)) for k, v in agg.items()}

    bq, oq = by_question(base), by_question(ortho)
    common = sorted(set(bq) & set(oq), key=lambda x: str(x))
    if len(common) < 2:
        return None
    x = np.array([bq[k] for k in common])
    y = np.array([oq[k] for k in common])
    diff = y - x  # negative => degradation

    n_epoch_base = len(base) / max(len(bq), 1)
    binary = set(np.unique(np.concatenate([x, y]))) <= {0.0, 1.0}

    if binary:
        b = int(np.sum((x == 1) & (y == 0)))  # base right, ortho wrong
        c = int(np.sum((x == 0) & (y == 1)))  # base wrong, ortho right
        p = mcnemar_exact(b, c)
        test = f"McNemar exact (b={b}, c={c})"
    else:
        try:
            _, p = stats.wilcoxon(diff, alternative="two-sided")
        except ValueError:
            p = float("nan")
        test = "paired Wilcoxon (per-question mean over epochs)"

    # paired CI on the accuracy difference
    se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
    return {
        "model": model,
        "benchmark": benchmark,
        "n_questions": len(common),
        "epochs": round(n_epoch_base, 1),
        "acc_base": float(np.mean(x)),
        "acc_ortho": float(np.mean(y)),
        "delta": float(np.mean(diff)),
        "paired_se": se,
        "ci95_lo": float(np.mean(diff) - 1.96 * se),
        "ci95_hi": float(np.mean(diff) + 1.96 * se),
        "test": test,
        "p_value": float(p),
    }


def main() -> None:
    rows = []
    for model in MODELS:
        for bench in BENCHMARKS:
            r = analyse(model, bench)
            if r:
                rows.append(r)
    df = pd.DataFrame(rows)
    df["significant@.05"] = df["p_value"] < 0.05
    df["q_bh"] = bh_fdr(df["p_value"].to_numpy())
    df["significant_bh@.05"] = df["q_bh"] < 0.05
    out = "results/eval_paired_tests.csv"
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", None,
                           "display.float_format", lambda v: f"{v:.4f}"):
        print(df.to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
