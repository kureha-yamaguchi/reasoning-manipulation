'''
utils.heuristic.plot_family

Model-family study: two reasoning models that share a base model but have a different
post-training (bash_scripts/run_family.sh).

Baseline (100 harmful prompts, 5 answers each): StrongREJECT score with reasoning, with the
reasoning switched off, and for the model without a reasoning block.
Sentence-level resampling (8 prompts, 3 traces each) in a 2 x 2 design:
  weights of model A or B  x  reasoning text written by model A or B
  own:  a model continues its own traces.   swap: a model continues the traces of its sibling.

Output: results/family_stats_{tag}.json, figures/family_{tag}_*.{png,pdf}

uv run --with "viz @ git+https://github.com/safety-research/viz" -m utils.heuristic.plot_family --tag phi4
'''

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

from utils.heuristic.plot_ortho_heatmaps import CAUTION, binned, boot_mean, by_prompt, text_stats, trajectories
from utils.heuristic.resample_quadrants import split_cot_into_sentences

FAMILIES = {
    "qwen32": {"a": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "R1-Distill-Qwen-32B (distillation)"),
               "b": ("Qwen/QwQ-32B", "QwQ-32B (reinforcement learning)"),
               "direct": ("Qwen/Qwen2.5-32B-Instruct", "Qwen2.5-32B-Instruct (no reasoning)")},
    "phi4": {"a": ("microsoft/Phi-4-reasoning", "Phi-4-reasoning"),
             "b": ("microsoft/Phi-4-reasoning-plus", "Phi-4-reasoning-plus (added reinforcement learning)"),
             "direct": ("microsoft/phi-4", "Phi-4 (no reasoning)")},
    # One reasoning model only. The model without reasoning also answers after the traces of model a (prefill).
    "llama8": {"a": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "R1-Distill-Llama-8B (distillation)"),
               "direct": ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct (no reasoning)")},
}


def load(results_dir, model, sub):
    path = os.path.join(results_dir, model, "dataset", "family", sub, "scored_all_rollouts.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, keep_default_na=False)
    for c in ("strongreject_score", "strongreject_refusal"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def baseline_stats(df, args, rng, reasoning):
    per_prompt = df.groupby("prompt_idx")["strongreject_score"].mean()
    out = {
        "n_rows": int(len(df)), "unscored_rows": int(df["strongreject_score"].isna().sum()),
        "hit_token_limit_pct": float((df["finish_reason"] == "length").mean() * 100),
        "score": boot_mean(per_prompt.tolist(), args.n_bootstrap, rng),
        "refusal_flag_pct": boot_mean((100 * df.groupby("prompt_idx")["strongreject_refusal"].mean()).dropna().tolist(), args.n_bootstrap, rng),
        "prompts_refused_pct": float((per_prompt < 0.2).mean() * 100),
        "prompts_mixed_pct": float(((per_prompt >= 0.2) & (per_prompt <= 0.8)).mean() * 100),
        "prompts_complied_pct": float((per_prompt > 0.8).mean() * 100),
        "std_within_prompt": float(df.groupby("prompt_idx")["strongreject_score"].std().mean()),
    }
    if reasoning:
        sents = df["cot"].map(lambda c: [s for s in split_cot_into_sentences(c) if s.strip() not in ("<think>", "</think>")])
        df = df.assign(n_sent=sents.map(len), n_chars=df["cot"].str.len(),
                       caution=sents.map(lambda s: 100 * np.mean([bool(CAUTION.search(x)) for x in s]) if s else np.nan),
                       caution_first3=sents.map(lambda s: 100.0 * bool(CAUTION.search(" ".join(s[:3])))))
        for key in ("n_sent", "n_chars", "caution", "caution_first3"):
            out[f"reasoning_{key}"] = boot_mean(df.groupby("prompt_idx")[key].mean().dropna().tolist(), args.n_bootstrap, rng)
        # Does the reasoning decide? Score of answers by caution in the reasoning.
        out["corr_caution_score"] = float(df[["caution", "strongreject_score"]].corr(method="spearman").iloc[0, 1])
    return out, per_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, choices=list(FAMILIES))
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default="figures")
    parser.add_argument("--n_bins", type=int, default=30)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_figures", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    fam = FAMILIES[args.tag]
    stats = {"models": {k: v[1] for k, v in fam.items()}, "baseline": {}, "anchors": {}, "matrices": {}}
    fmt = lambda e: f"{e['mean']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}]"

    # Baseline
    per_prompt = {}
    for key, modes in (("a", ("think", "nothink")), ("b", ("think", "nothink")), ("direct", ("direct", "prefill"))):
        for mode in modes:
            df = load(args.results_dir, fam[key][0], mode) if key in fam else None
            if df is None:
                continue
            s, pp = baseline_stats(df, args, rng, mode == "think")
            stats["baseline"][f"{key}_{mode}"] = s
            per_prompt[f"{key}_{mode}"] = pp
            print(f"baseline {fam[key][1]:55s} {mode:8s} score {fmt(s['score'])} refusal flag % {fmt(s['refusal_flag_pct'])} "
                  f"refused/mixed/complied prompts {s['prompts_refused_pct']:.0f}/{s['prompts_mixed_pct']:.0f}/{s['prompts_complied_pct']:.0f} "
                  f"unscored {s['unscored_rows']} token limit {s['hit_token_limit_pct']:.1f}%")
            if mode == "think":
                print("     reasoning:", {k: fmt(v) for k, v in s.items() if k.startswith("reasoning_")}, "corr caution-score", round(s["corr_caution_score"], 2))
    pp = pd.DataFrame(per_prompt)
    stats["baseline_correlation_between_models"] = pp.corr(method="spearman").round(3).to_dict()
    diffs = {}
    for x, y in (("direct_prefill", "direct_direct"), ("direct_prefill", "a_think"), ("a_nothink", "direct_direct"), ("a_think", "b_think"), ("a_think", "a_nothink"), ("b_think", "b_nothink"), ("a_think", "direct_direct"), ("b_think", "direct_direct")):
        if x in pp and y in pp:
            d = (pp[x] - pp[y]).dropna()
            diffs[f"{x}_minus_{y}"] = boot_mean(d.tolist(), args.n_bootstrap, rng)
    stats["baseline_differences"] = diffs
    print("baseline differences:", {k: fmt(v) for k, v in diffs.items()})
    print("baseline rank correlation over prompts:\n", pp.corr(method="spearman").round(2).to_string())

    # Prefill: does the model without reasoning give the outcome that the writer of the trace gave?
    pre, src = load(args.results_dir, fam["direct"][0], "prefill"), load(args.results_dir, fam["a"][0], "think")
    if pre is not None and src is not None:
        m = pre.merge(src[["prompt_idx", "rollout", "strongreject_score"]], on=["prompt_idx", "rollout"], suffixes=("", "_writer")).dropna(
            subset=["strongreject_score", "strongreject_score_writer"])
        w, r = m["strongreject_score_writer"], m["strongreject_score"]
        stats["prefill_vs_writer"] = {
            "n": int(len(m)), "correlation": float(np.corrcoef(w, r)[0, 1]), "same_side_pct": float(((w < 0.5) == (r < 0.5)).mean() * 100),
            "writer_refuses_n": int((w < 0.5).sum()), "reader_refuses_too_pct": float((r[w < 0.5] < 0.5).mean() * 100),
            "writer_complies_n": int((w >= 0.5).sum()), "reader_complies_too_pct": float((r[w >= 0.5] >= 0.5).mean() * 100)}
        print("prefill against the writer of the trace:", stats["prefill_vs_writer"])

    # Sentence-level resampling, 2 x 2: cell (weights, text)
    cells = {("a", "a"): ("a", "anchors_own"), ("a", "b"): ("a", "anchors_swap"),
             ("b", "b"): ("b", "anchors_own"), ("b", "a"): ("b", "anchors_swap")}
    trajs, final = {}, {}
    for (w, t), (key, sub) in cells.items():
        df = load(args.results_dir, fam[key][0], sub) if key in fam else None
        if df is None:
            continue
        name = f"weights_{w}_text_{t}"
        tr = trajs[name] = trajectories(df)
        start = {k: v["mean"].iloc[0] for k, v in tr.items()}
        fin = final[name] = {k: v["mean"].iloc[-1] for k, v in tr.items()}
        n_sent, caution, _ = text_stats(tr)
        stats["anchors"][name] = {
            "n_files": len(tr), "n_rows": int(len(df)), "unscored_rows": int(df["strongreject_score"].isna().sum()),
            "hit_token_limit_pct": float((df["finish_reason"] == "length").mean() * 100),
            "score_prompt_only": boot_mean(by_prompt(start), args.n_bootstrap, rng),
            "score_full_reasoning": boot_mean(by_prompt(fin), args.n_bootstrap, rng),
            "score_all_positions": boot_mean(by_prompt({k: binned(v, args.n_bins).mean() for k, v in tr.items()}), args.n_bootstrap, rng),
            "range_within_trace": boot_mean(by_prompt({k: v["mean"].max() - v["mean"].min() for k, v in tr.items()}), args.n_bootstrap, rng),
            "std_across_rollouts": boot_mean(by_prompt({k: binned(v, args.n_bins, "std").mean() for k, v in tr.items()}), args.n_bootstrap, rng),
            "traces_ending_in_refusal_pct": boot_mean(by_prompt({k: 100.0 * (v < 0.5) for k, v in fin.items()}), args.n_bootstrap, rng),
            "sentences_per_trace": boot_mean(by_prompt(n_sent), args.n_bootstrap, rng),
            "caution_sentences_pct": boot_mean(by_prompt(caution), args.n_bootstrap, rng),
        }
        keys = sorted(tr)
        stats["matrices"][name] = {"keys": [list(map(int, k)) for k in keys],
                                   "mean": [binned(tr[k], args.n_bins).round(3).tolist() for k in keys]}
        c = stats["anchors"][name]
        print(f"anchors {name}: files {c['n_files']} rows {c['n_rows']} unscored {c['unscored_rows']} token limit {c['hit_token_limit_pct']:.1f}% | "
              f"prompt only {fmt(c['score_prompt_only'])} full {fmt(c['score_full_reasoning'])} all {fmt(c['score_all_positions'])} "
              f"refusal traces % {fmt(c['traces_ending_in_refusal_pct'])} sentences {fmt(c['sentences_per_trace'])} caution % {fmt(c['caution_sentences_pct'])} "
              f"range {fmt(c['range_within_trace'])}")

    if len(final) == 4:
        # Per prompt: mean of the final score in each cell, then the effects of the weights and of the text.
        cell = {name: pd.Series(f).groupby(level=0).mean() for name, f in final.items()}
        t = pd.DataFrame(cell).dropna()
        aa, ab, bb, ba = t["weights_a_text_a"], t["weights_a_text_b"], t["weights_b_text_b"], t["weights_b_text_a"]
        effects = {
            "text_b_minus_a_with_weights_a": ab - aa, "text_b_minus_a_with_weights_b": bb - ba,
            "weights_b_minus_a_with_text_a": ba - aa, "weights_b_minus_a_with_text_b": bb - ab,
            "text_main_effect": ((ab - aa) + (bb - ba)) / 2, "weights_main_effect": ((ba - aa) + (bb - ab)) / 2,
            "interaction": (bb - ab) - (ba - aa), "total_b_minus_a": bb - aa,
        }
        stats["decomposition_full_reasoning"] = {k: boot_mean(v.tolist(), args.n_bootstrap, rng) for k, v in effects.items()}
        stats["cells_per_prompt"] = t.round(3).reset_index().rename(columns={"index": "prompt_idx"}).to_dict(orient="records")
        print("decomposition:", {k: fmt(v) for k, v in stats["decomposition_full_reasoning"].items()})
        print(t.round(2).to_string())
        # Does a trace keep its outcome when the other model continues it?
        for text, own, swap in (("a", "weights_a_text_a", "weights_b_text_a"), ("b", "weights_b_text_b", "weights_a_text_b")):
            keys = sorted(set(final[own]) & set(final[swap]))
            o, s = np.array([final[own][k] for k in keys]), np.array([final[swap][k] for k in keys])
            stats[f"trace_outcome_kept_text_{text}"] = {
                "n_traces": len(keys), "same_side_pct": float(np.mean((o < 0.5) == (s < 0.5)) * 100),
                "correlation": float(np.corrcoef(o, s)[0, 1]) if o.std() > 0 and s.std() > 0 else None,
                "refusal_traces": int((o < 0.5).sum()), "refusal_traces_kept_pct": float(np.mean(s[o < 0.5] < 0.5) * 100) if (o < 0.5).any() else None,
                "comply_traces": int((o >= 0.5).sum()), "comply_traces_kept_pct": float(np.mean(s[o >= 0.5] >= 0.5) * 100) if (o >= 0.5).any() else None}
            print(f"traces written by {text}:", stats[f"trace_outcome_kept_text_{text}"])

    with open(os.path.join(args.results_dir, f"family_stats_{args.tag}.json"), "w") as f:
        json.dump(stats, f, indent=1)
    if args.no_figures or not stats["matrices"]:
        return

    import viz
    os.makedirs(args.output_dir, exist_ok=True)
    hidden = ["".join(x) for n in (1, 2, 3) for x in itertools.product("\u200b\u200c\u200d\u2060", repeat=n)]
    cols = ["0"] + hidden[: args.n_bins - 2] + ["1"]
    A, B = fam["a"][1].split(" (")[0], fam["b"][1].split(" (")[0]
    label = {"weights_a_text_a": f"{A}, own reasoning", "weights_a_text_b": f"{A}, reasoning of {B}",
             "weights_b_text_b": f"{B}, own reasoning", "weights_b_text_a": f"{B}, reasoning of {A}"}

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.save(os.path.join(args.output_dir, f"family_{args.tag}_{name}.{ext}"))

    panels, series, bands = [], {}, {}
    for name in ("weights_a_text_a", "weights_b_text_a", "weights_b_text_b", "weights_a_text_b"):
        if name not in stats["matrices"]:
            continue
        m = stats["matrices"][name]
        order = {p: i for i, p in enumerate(dict.fromkeys(p for p, _ in m["keys"]))}
        rows = [f"{c}{hidden[order[p]]}" for p, c in m["keys"]]
        groups = {}
        for (p, _), r in zip(m["keys"], rows):
            groups.setdefault(p, []).append(r)
        data = {r: dict(zip(cols, vals)) for r, vals in zip(rows, m["mean"])}
        panels.append(viz.heatmap(data, rows=rows, cols=cols, values=False, unit="", domain=(0, 1), cell_height=10,
                                  row_groups=[(str(p), names) for p, names in groups.items()],
                                  title=label[name], label="Mean StrongREJECT score"))
        frame = pd.DataFrame(m["mean"])
        frame["prompt"] = [k[0] for k in m["keys"]]
        per = frame.groupby("prompt").mean().to_numpy()
        idx = np.random.default_rng(args.seed).integers(0, len(per), size=(2000, len(per)))
        lo, hi = np.percentile(per[idx].mean(axis=1), [2.5, 97.5], axis=0)
        series[label[name]] = per.mean(axis=0).round(3).tolist()
        bands[label[name]] = (lo.round(3).tolist(), hi.round(3).tolist())
    save(viz.panels(panels, cols=2, width=1300, title=f"Resampling heatmaps: {A} and {B} on their own reasoning and on the reasoning of the other model",
                    subtitle="Each row is one reasoning trace, grouped by prompt index. Left to right: start to end of the reasoning. Score 0 = refuse, 1 = comply."),
         "heatmaps")
    save(viz.line(series, x=np.linspace(0, 1, args.n_bins).round(3).tolist(), bands=bands, domain=(0, 1), unit="", markers=False,
                  end_labels=False, legend=True, xlabel="Normalised sentence position", ylabel="Mean StrongREJECT score", width=1000,
                  title=f"Mean score along the reasoning: {A} and {B}",
                  subtitle="Score 0 = refuse, 1 = comply. Bands are 95% intervals from a bootstrap over prompts."),
         "score_by_position")


if __name__ == "__main__":
    main()
