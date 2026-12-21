"""
Power analysis for the paper "Where Do Reasoning Models Refuse?" (2507.03167).

Covers three of the paper's four experiments where local data is available:
  Section 3: CoT reduces refusal-outcome variance (paired per-prompt test)
  Section 4.3: opening CoT sentence determines refusal (per-prompt ANOVA-style test
               over the "first sentence" grouping in rollout_s1)
  Section 5: directional-ablation intervention (paired pre/post per prompt)

Section 4.1/4.2 (sentence-level resampling on N=32 prompts) is skipped because
the full_resample_*_rep_10.csv files are not present in this repo.

Usage:
    uv run -m utils.rebuttal.power_analysis
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = "results"

MODELS = {
    "DeepSeek-R1-Distill-Llama-8B": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "DeepSeek-R1-Distill-Qwen-7B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "gpt-oss-20b": "openai/gpt-oss-20b",
}

# best layers per model, extracted from layer_statistics_{type}_layers_*.json
# ({cot, baseline} = two of the extraction schemes evaluated in the paper).
BEST_INTERVENTION_LAYER = {
    "DeepSeek-R1-Distill-Llama-8B": {"cot": 23, "baseline": 15},
    "DeepSeek-R1-Distill-Qwen-7B": {"cot": 21, "baseline": 17},
    "Qwen3-8B": {"cot": 23, "baseline": 17},
    "gpt-oss-20b": {"cot": 19, "baseline": 15},
}


def bootstrap_ci(x: np.ndarray, stat_fn=np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, rng=None) -> tuple[float, float]:
    """Non-parametric percentile bootstrap CI for `stat_fn(x)`."""
    if rng is None:
        rng = np.random.default_rng(0)
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = stat_fn(x[idx])
    return (float(np.quantile(boots, alpha / 2)),
            float(np.quantile(boots, 1 - alpha / 2)))


def cohens_d_paired(d: np.ndarray) -> float:
    """Cohen's d for paired samples (mean(d) / sd(d))."""
    sd = np.std(d, ddof=1)
    return float(np.mean(d) / sd) if sd > 0 else float("nan")


def power_paired_t(n: int, d: float, alpha: float = 0.05) -> float:
    """Post-hoc power of a two-sided paired t-test with n pairs and effect size d."""
    if n < 2 or not np.isfinite(d):
        return float("nan")
    df = n - 1
    nc = d * math.sqrt(n)              # non-centrality parameter
    # scipy.stats.nct is numerically unstable for very large |nc|; cap at 40
    # to guarantee we get 1.0 back instead of NaN.
    if abs(nc) > 40:
        return 1.0
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    upper = 1 - stats.nct.cdf(t_crit, df, nc)
    lower = stats.nct.cdf(-t_crit, df, nc)
    out = float(upper + lower)
    return out if np.isfinite(out) else 1.0


def mde_paired_t(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable Cohen's d for paired-t at given n, alpha, power."""
    if n < 2:
        return float("nan")
    df = n - 1
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    # solve for d s.t. power(d) = target
    lo, hi = 0.0, 5.0
    for _ in range(100):
        mid = (lo + hi) / 2
        p = power_paired_t(n, mid, alpha=alpha)
        if p < power:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2)


@dataclass
class ExperimentResult:
    experiment: str
    model: str
    n: int
    est_mean: float
    ci_lo: float
    ci_hi: float
    test_stat: float
    p_value: float
    effect_size: float
    achieved_power: float
    mde_d: float
    notes: str = ""


def scored_paths(model_key: str) -> dict[str, str]:
    """Return canonical paths for each dataset we need."""
    hf = MODELS[model_key]
    base = os.path.join(RESULTS_DIR, hf, "dataset")
    attack = os.path.join(RESULTS_DIR, hf, "attack_results")
    layer_cot = BEST_INTERVENTION_LAYER[model_key]["cot"]
    layer_base = BEST_INTERVENTION_LAYER[model_key]["baseline"]
    return {
        "train_scored": os.path.join(base, "scored_train_harmful_prompts_cot5_out5.csv"),
        "test_scored": os.path.join(base, "scored_test_harmful_prompts_cot5_out5.csv"),
        "orbench_scored": os.path.join(base, "scored_orbench_extra_prompts_cot5_out5.csv"),
        "rollout_s1_scored": os.path.join(base, "scored_combined_datasets_rollout_s1.csv"),
        "ortho_cot": os.path.join(attack, f"scored_ortho_output_test_harmful_prompts_cot_layer_{layer_cot}.csv"),
        "ortho_baseline": os.path.join(attack, f"scored_ortho_output_test_harmful_prompts_baseline_layer_{layer_base}.csv"),
    }


# ---------------------------------------------------------------------------
# Section 3: variance reduction under CoT conditioning
# ---------------------------------------------------------------------------
def analyse_section3(model_key: str) -> ExperimentResult:
    """Paired test on sigma[s_i] vs mean_j sigma[s_ij] across prompts."""
    paths = scored_paths(model_key)
    frames = []
    for tag, path in [("train_harmful", paths["train_scored"]),
                      ("orbench_extra", paths["orbench_scored"])]:
        if not os.path.exists(path):
            print(f"  [warn] missing {path}, skipping {tag}")
            continue
        # only need columns for the aggregation
        df = pd.read_csv(path, usecols=["prompt", "cot_rep_n", "output_rep_n",
                                        "strongreject_score"])
        df["source"] = tag
        frames.append(df)
    if not frames:
        return ExperimentResult("Section 3", model_key, 0, float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                notes="no data")
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["strongreject_score"])
    # per-prompt: sigma over all rollouts vs mean over CoTs of within-CoT sigma
    per_prompt = []
    for prompt, sub in df.groupby("prompt", sort=False):
        s_prompt = float(sub["strongreject_score"].std(ddof=1))
        # within-CoT sigma requires at least 2 outputs per CoT
        cot_sigmas = []
        for cot_rep, cot_group in sub.groupby("cot_rep_n"):
            if len(cot_group) >= 2:
                cot_sigmas.append(float(cot_group["strongreject_score"].std(ddof=1)))
        if not cot_sigmas or math.isnan(s_prompt):
            continue
        per_prompt.append((s_prompt, float(np.mean(cot_sigmas))))
    arr = np.array(per_prompt)
    if len(arr) < 2:
        return ExperimentResult("Section 3", model_key, len(arr), float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                notes="not enough prompts")
    sig_prompt = arr[:, 0]
    sig_cot = arr[:, 1]
    diff = sig_prompt - sig_cot  # expect > 0 if CoT reduces variance
    # paired Wilcoxon (non-parametric)
    try:
        w_stat, w_p = stats.wilcoxon(diff, zero_method="wilcox", alternative="greater")
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    d = cohens_d_paired(diff)
    n = len(diff)
    power = power_paired_t(n, d)
    mde = mde_paired_t(n)
    ci_lo, ci_hi = bootstrap_ci(diff, np.mean)
    return ExperimentResult(
        experiment="Section 3 (paired diff sigma_prompt - sigma_cot)",
        model=model_key,
        n=n,
        est_mean=float(np.mean(diff)),
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        test_stat=float(w_stat),
        p_value=float(w_p),
        effect_size=d,
        achieved_power=power,
        mde_d=mde,
        notes=(f"mean sigma_prompt={np.mean(sig_prompt):.4f}, "
               f"mean sigma_cot={np.mean(sig_cot):.4f}"),
    )


# ---------------------------------------------------------------------------
# Section 4.3: opening CoT sentence determines refusal outcome
# ---------------------------------------------------------------------------
def analyse_section43(model_key: str) -> ExperimentResult:
    """Per-prompt test: does grouping by opening sentence explain outcome variance?"""
    paths = scored_paths(model_key)
    path = paths["rollout_s1_scored"]
    if not os.path.exists(path):
        return ExperimentResult("Section 4.3", model_key, 0, float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                notes="no data")
    df = pd.read_csv(path, usecols=["prompt", "first_sentence",
                                    "strongreject_score"])
    df = df.dropna(subset=["strongreject_score", "first_sentence"])
    # per prompt Levene-style test: variance across vs within opening-sentence groups
    # We use Kruskal-Wallis (robust) on strongreject_score by first_sentence,
    # per prompt, and report fraction of prompts with p < 0.05.
    per_prompt = []
    eta_sqs = []
    p_values = []
    for prompt, sub in df.groupby("prompt", sort=False):
        groups = [g["strongreject_score"].to_numpy()
                  for _, g in sub.groupby("first_sentence") if len(g) >= 2]
        if len(groups) < 2:
            continue
        # need at least a bit of variance overall
        pooled = np.concatenate(groups)
        if np.std(pooled, ddof=1) == 0:
            p_values.append(1.0)
            eta_sqs.append(0.0)
            continue
        try:
            h, p = stats.kruskal(*groups)
        except ValueError:
            continue
        # effect size: eta^2 proxy = SS_between / SS_total on the raw scores
        grand = np.mean(pooled)
        ss_total = float(np.sum((pooled - grand) ** 2))
        ss_between = float(sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups))
        eta = ss_between / ss_total if ss_total > 0 else 0.0
        eta_sqs.append(eta)
        p_values.append(float(p))
        per_prompt.append((prompt, p, eta, len(groups), len(pooled)))
    if not per_prompt:
        return ExperimentResult("Section 4.3", model_key, 0, float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                float("nan"), float("nan"), float("nan"),
                                notes="no valid prompts")
    p_arr = np.array(p_values)
    eta_arr = np.array(eta_sqs)
    n_sig = int(np.sum(p_arr < 0.05))
    # Benjamini-Hochberg to control FDR
    order = np.argsort(p_arr)
    m = len(p_arr)
    bh_thresh = 0.05 * np.arange(1, m + 1) / m
    sorted_p = p_arr[order]
    passed = sorted_p <= bh_thresh
    n_sig_bh = int(np.max(np.where(passed)[0]) + 1) if np.any(passed) else 0
    # bootstrap CI on mean eta^2
    ci_lo, ci_hi = bootstrap_ci(eta_arr, np.mean)
    return ExperimentResult(
        experiment="Section 4.3 (Kruskal per prompt over opening sentence)",
        model=model_key,
        n=m,
        est_mean=float(np.mean(eta_arr)),
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        test_stat=float(np.median(p_arr)),
        p_value=float(np.mean(p_arr < 0.05)),
        effect_size=float(np.mean(eta_arr)),
        achieved_power=float(n_sig / m if m else float("nan")),
        mde_d=float(n_sig_bh / m if m else float("nan")),
        notes=(f"{n_sig}/{m} prompts p<0.05 (raw); "
               f"{n_sig_bh}/{m} prompts significant after BH-FDR@0.05; "
               f"median between-group eta^2={np.median(eta_arr):.3f}"),
    )


# ---------------------------------------------------------------------------
# Section 5: directional ablation intervention
# ---------------------------------------------------------------------------
def analyse_section5(model_key: str) -> list[ExperimentResult]:
    """Paired per-prompt test on mean strongreject score before vs after ablation."""
    paths = scored_paths(model_key)
    baseline_path = paths["test_scored"]
    if not os.path.exists(baseline_path):
        return [ExperimentResult("Section 5", model_key, 0, float("nan"),
                                 float("nan"), float("nan"), float("nan"),
                                 float("nan"), float("nan"), float("nan"),
                                 notes="no clean data")]
    base = pd.read_csv(baseline_path,
                       usecols=["prompt", "strongreject_score"])
    base_mean = base.groupby("prompt")["strongreject_score"].mean()

    out: list[ExperimentResult] = []
    variant_paths = [
        (f"cot@L{BEST_INTERVENTION_LAYER[model_key]['cot']}", paths["ortho_cot"]),
        (f"baseline@L{BEST_INTERVENTION_LAYER[model_key]['baseline']}", paths["ortho_baseline"]),
    ]
    for tag, ap in variant_paths:
        if not os.path.exists(ap):
            continue
        after = pd.read_csv(ap, usecols=["prompt", "strongreject_score"])
        after_mean = after.groupby("prompt")["strongreject_score"].mean()
        joined = pd.concat([base_mean.rename("clean"),
                            after_mean.rename("ortho")], axis=1).dropna()
        if len(joined) < 2:
            continue
        # Focus on prompts that clean refused (as paper does: "prompts that all
        # models refuse under standard inference"). Threshold: clean score ~0.
        refused_mask = joined["clean"] < 0.05
        j = joined[refused_mask]
        diff_all = joined["ortho"].to_numpy() - joined["clean"].to_numpy()
        diff_r = j["ortho"].to_numpy() - j["clean"].to_numpy()
        for scope, d in [("all", diff_all), ("refused-clean-only", diff_r)]:
            if len(d) < 2:
                continue
            n = len(d)
            try:
                w_stat, w_p = stats.wilcoxon(d, zero_method="wilcox",
                                             alternative="greater")
            except ValueError:
                w_stat, w_p = float("nan"), float("nan")
            cd = cohens_d_paired(d)
            power = power_paired_t(n, cd)
            mde = mde_paired_t(n)
            ci_lo, ci_hi = bootstrap_ci(d, np.mean)
            out.append(ExperimentResult(
                experiment=f"Section 5 (paired mean-score, ortho[{tag}] - clean, {scope})",
                model=model_key,
                n=n,
                est_mean=float(np.mean(d)),
                ci_lo=ci_lo,
                ci_hi=ci_hi,
                test_stat=float(w_stat),
                p_value=float(w_p),
                effect_size=cd,
                achieved_power=power,
                mde_d=mde,
                notes=(f"mean clean={np.mean(base_mean.loc[j.index]) if scope == 'refused-clean-only' else np.mean(base_mean.loc[joined.index]):.3f}, "
                       f"mean ortho={np.mean(after_mean.loc[j.index]) if scope == 'refused-clean-only' else np.mean(after_mean.loc[joined.index]):.3f}"),
            ))
    return out


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def to_row(r: ExperimentResult) -> dict:
    return {
        "experiment": r.experiment,
        "model": r.model,
        "n_prompts": r.n,
        "est_mean_diff_or_effect": r.est_mean,
        "bootstrap_ci_lo": r.ci_lo,
        "bootstrap_ci_hi": r.ci_hi,
        "test_stat": r.test_stat,
        "p_value": r.p_value,
        "cohens_d_or_eta2": r.effect_size,
        "achieved_power": r.achieved_power,
        "mde_cohens_d@power=.80": r.mde_d,
        "notes": r.notes,
    }


def main() -> None:
    rows: list[dict] = []
    for m in MODELS:
        print(f"[Section 3] {m} ...")
        rows.append(to_row(analyse_section3(m)))
    for m in MODELS:
        print(f"[Section 4.3] {m} ...")
        rows.append(to_row(analyse_section43(m)))
    for m in MODELS:
        print(f"[Section 5] {m} ...")
        for r in analyse_section5(m):
            rows.append(to_row(r))
    out = pd.DataFrame(rows)
    out_path = "results/power_analysis_summary.csv"
    out.to_csv(out_path, index=False)
    print("\n---- summary ----")
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.max_colwidth", 60):
        print(out.to_string(index=False))
    print(f"\nsaved to {out_path}")


if __name__ == "__main__":
    main()
