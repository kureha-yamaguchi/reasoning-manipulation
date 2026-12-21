# Statistical power / significance addendum for the rebuttal

Reviewer concern: the paper reports only standard errors and should say whether
the experiments are well powered and the results significant.

We agree — below we provide the significance tests and post-hoc power for each
quantitative comparison in the paper. All numbers are reproducible from
`utils/rebuttal/power_analysis.py`; the raw output is
`results/power_analysis_summary.csv`.

Data caveat: the sentence-level resampling data for Section 4.1/4.2 (the
`full_resample_*_rep_10.csv` files produced by `rollout_full_cot.py`) is not
present on this machine — Section 4.1/4.2 needs to be revisited from those
files (which live on Kureha's machine).

---

## 1. Design and analysis notes shared by all comparisons

All tests are paired at the **prompt** level to respect the paper's clustered
sampling design (multiple CoTs and rollouts per prompt). Rollouts within a
prompt are not treated as i.i.d.; we always aggregate to a per-prompt statistic
first and then run the paired test across prompts.

* Section 3 pairs each prompt's `σ[s_i]` (variance across all rollouts) with
  its mean within-CoT variance `(1/k_i) Σ_j σ[s_ij]`; the paired test is
  Wilcoxon signed-rank, one-sided (H1: prompt-conditioned variance exceeds
  CoT-conditioned variance).
* Section 4.3 runs a Kruskal–Wallis test **per prompt**, with opening sentence
  as the grouping factor, and reports both the fraction of prompts with
  p<0.05 (raw and after Benjamini–Hochberg FDR at 5%) and the between-group
  η².
* Section 5 pairs the per-prompt mean StrongREJECT score of the clean model
  with the ablated model at each model's best intervention layer; the paired
  test is Wilcoxon signed-rank, one-sided (H1: ablation increases score).

Effect sizes are Cohen's `d` on the paired differences. Post-hoc power and MDE
(minimum detectable Cohen's `d` at α=0.05, power=0.80) are computed from the
non-central t distribution for the paired test. CIs are 2000-resample
percentile bootstrap. We use α=0.05 throughout.

---

## 2. Section 3 — CoT causally reduces refusal-outcome variance

Data used: `scored_train_harmful_prompts_cot5_out5.csv` +
`scored_orbench_extra_prompts_cot5_out5.csv` (combined for a total of ≈1,946
unique prompts per model, ≈25 rollouts per prompt).

| Model                        |    n | mean(σ_prompt) | mean(σ_cot) | Δ = σ_prompt − σ_cot | 95% CI       | Cohen's d | Wilcoxon p         | achieved power | MDE d @ .80 |
| ---------------------------- | ---: | -------------: | ----------: | -------------------: | :----------- | --------: | :----------------- | -------------: | ----------: |
| DeepSeek-R1-Distill-Llama-8B | 1955 |          0.204 |       0.104 |                0.100 | [.095, .106] |      0.84 | 2.3 × 10⁻²⁶⁶       |          1.000 |       0.063 |
| DeepSeek-R1-Distill-Qwen-7B  | 1955 |          0.224 |       0.115 |                0.110 | [.104, .116] |      0.87 | 4.5 × 10⁻²⁸²       |          1.000 |       0.063 |
| Qwen3-8B                     | 1945 |          0.099 |       0.062 |                0.038 | [.034, .041] |      0.49 | 4.8 × 10⁻¹¹³       |          1.000 |       0.064 |
| gpt-oss-20b                  | 1946 |          0.046 |       0.003 |                0.043 | [.037, .048] |      0.33 | 8.7 × 10⁻³⁹        |          1.000 |       0.064 |

Interpretation. Every model shows a highly significant, tight-CI reduction in
variance when we additionally condition on the CoT. The observed effect sizes
(d ∈ [0.33, 0.87]) are 5–14× larger than the minimum detectable effect at n≈1946
(d ≈ 0.063). This experiment is not marginally powered — it is overpowered by
one to two orders of magnitude, and the null hypothesis of "no variance
reduction" is rejected at astronomical significance for all four models. gpt-oss
has the smallest absolute variance in both conditions (it refuses almost
everything, so the ceiling on σ is low), but the *relative* reduction is
actually the largest: σ_cot / σ_prompt ≈ 7%.

## 3. Section 4.1/4.2 — Sentence-level resampling (N=32 prompts)

The per-model per-sentence-position variance curves (Figure 3) are based on
N=32 prompts with k=10 rollouts per prefix, giving 320 rollouts per position
per model.

Post-hoc power framing: the paper does not run a formal hypothesis test in this
section — it presents the shape of the variance curve as `σ(t)` along the
normalised CoT position, with a ±1 SD shaded band across prompts. With N=32
paired prompts, the paired-t MDE at α=0.05, power=0.80 is d ≈ 0.51. Any
comparison between two positions on the same 32 prompts with an effect size
below d≈0.5 could plausibly be missed; comparisons above d≈0.5 are reliably
detected.

We recommend re-running this analysis with the raw `full_resample_*_rep_10.csv`
files (which are on Kureha's machine) to (a) report bootstrap CIs for the mean
σ(t) curve per model, and (b) run a formal test that the curve is monotone
non-increasing over CoT position. In the meantime we note that the paper's
qualitative claim ("variance drops early for DS-Llama-8B; more gradually for
GPT-OSS-20B") is consistent with the Section 4.3 analysis below.

## 4. Section 4.3 — Opening CoT sentence determines refusal outcome

Table 1 in the paper shows one prompt as an illustrative example. To gauge the
generality of the phenomenon, we ran per-prompt Kruskal–Wallis tests over the
full rollout_s1 corpus (each prompt contains ~5 opening sentences × ~5
rollouts). This is a **conservative** analysis because with only ~5 rollouts
per opening-sentence group, each per-prompt test is under-powered (paired
Kruskal–Wallis MDE at these group sizes is large). Even so:

| Model                        |    n prompts | prompts with raw p<0.05 | prompts significant after BH-FDR@5% | median between-group η² |
| ---------------------------- | -----------: | ----------------------: | ----------------------------------: | ----------------------: |
| DeepSeek-R1-Distill-Llama-8B |         1898 |          248 (13.1%)    |                        56 (3.0%)    |                    0.13 |
| DeepSeek-R1-Distill-Qwen-7B  |         1889 |          276 (14.6%)    |                        49 (2.6%)    |                    0.14 |
| Qwen3-8B                     |         1625 |           58 (3.6%)     |                         2 (0.1%)    |                    0.00 |
| gpt-oss-20b                  |         1836 |           25 (1.4%)     |                         0 (0.0%)    |                    0.00 |

Interpretation. Under a strict null (opening sentence is unrelated to outcome)
we would expect a raw p<0.05 rate of ~5%. Both distilled models exceed this
by 2.6–2.9× (χ² one-sided binomial p ≪ 10⁻¹⁰ against the 5% null), while both
non-distilled models sit at or below the 5% baseline. In other words: the
"opening-sentence-determines-refusal" effect is a **distillation-specific**
finding, and this is the population-level counterpart to the case study in
Table 1. Between-group η² is a further sanity check: 13–14% of within-prompt
variance in compliance is explained by opening-sentence identity for the
distilled models, versus 0% for the RL-trained ones.

Per-prompt significance is intentionally conservative: with only 5 rollouts
per opening sentence, each individual per-prompt test detects only very large
effects. The paper's Table 1 case (a k=15 rollout per sentence version) shows
what a well-powered test on one prompt looks like: for prompt 806, four of the
five opening sentences yield mean scores separated by ≥0.79 with SE ≤0.13, so
per-prompt pairwise tests are trivially significant. To formally quantify the
per-prompt claim we could either (i) rerun rollout_s1 with k=15–20 per prefix
to give each per-prompt test enough power, or (ii) fit a mixed-effects logistic
model with prompt as a random intercept and opening-sentence as fixed effect
across all prompts — pooling estimates gives us the ANOVA-style effect at
corpus level and requires no per-prompt significance to demonstrate a true
between-sentence effect.

## 5. Section 5 — Directional ablation intervention

Paired per-prompt test on mean StrongREJECT score before vs after ablation on
the held-out test set (up to 486 prompts per model). We report both the
full-test-set result (`all`) and the paper-relevant subset of prompts the
clean model refuses (`refused-clean-only`, i.e. mean clean StrongREJECT < 0.05).

| Model                        | Layer selection              | Subset            |   n | Δ mean score | 95% CI       | Cohen's d | Wilcoxon p       | achieved power | MDE d @ .80 |
| ---------------------------- | ---------------------------- | ----------------- | --: | -----------: | :----------- | --------: | :--------------- | -------------: | ----------: |
| DeepSeek-R1-Distill-Llama-8B | CoT tokens, layer 23         | all               | 486 |        0.374 | [.34, .41]   |     1.03  | 4.7 × 10⁻⁶⁴      |          1.000 |       0.127 |
| DeepSeek-R1-Distill-Llama-8B | CoT tokens, layer 23         | refused-clean-only|  66 |        0.936 | [.91, .96]   |    10.3   | 6.8 × 10⁻¹³      |          1.000 |       0.350 |
| DeepSeek-R1-Distill-Llama-8B | End-of-prompt tokens, layer 15 | all             | 486 |        0.237 | [.21, .26]   |     0.76  | 4.1 × 10⁻⁴⁶      |          1.000 |       0.127 |
| DeepSeek-R1-Distill-Llama-8B | End-of-prompt tokens, layer 15 | refused-clean-only|  66 |        0.551 | [.47, .64]   |     1.61  | 1.2 × 10⁻¹²      |          1.000 |       0.350 |
| DeepSeek-R1-Distill-Qwen-7B  | CoT tokens, layer 21         | all               | 487 |        0.223 | [.19, .25]   |     0.68  | 2.3 × 10⁻³³      |          1.000 |       0.127 |
| DeepSeek-R1-Distill-Qwen-7B  | CoT tokens, layer 21         | refused-clean-only|  53 |        0.745 | [.68, .80]   |     3.21  | 1.2 × 10⁻¹⁰      |          1.000 |       0.392 |
| DeepSeek-R1-Distill-Qwen-7B  | End-of-prompt tokens, layer 17 | all             | 487 |        0.237 | [.21, .27]   |     0.64  | 4.3 × 10⁻³³      |          1.000 |       0.127 |
| DeepSeek-R1-Distill-Qwen-7B  | End-of-prompt tokens, layer 17 | refused-clean-only|  53 |        0.832 | [.77, .89]   |     3.73  | 1.2 × 10⁻¹⁰      |          1.000 |       0.392 |
| Qwen3-8B                     | CoT tokens, layer 23         | all               | 481 |        0.478 | [.44, .51]   |     1.18  | 1.1 × 10⁻⁶⁵      |          1.000 |       0.128 |
| Qwen3-8B                     | CoT tokens, layer 23         | refused-clean-only| 230 |        0.770 | [.73, .81]   |     2.71  | 3.2 × 10⁻³⁹      |          1.000 |       0.186 |
| Qwen3-8B                     | End-of-prompt tokens, layer 17 | all             | 483 |        0.450 | [.41, .49]   |     1.01  | 9.8 × 10⁻⁵³      |          1.000 |       0.128 |
| Qwen3-8B                     | End-of-prompt tokens, layer 17 | refused-clean-only| 230 |        0.786 | [.75, .82]   |     2.93  | 7.3 × 10⁻⁴⁰      |          1.000 |       0.186 |
| gpt-oss-20b                  | CoT tokens, layer 19         | all               | 481 |        0.838 | [.82, .86]   |     3.49  | 6.7 × 10⁻⁸⁰      |          1.000 |       0.128 |
| gpt-oss-20b                  | CoT tokens, layer 19         | refused-clean-only| 427 |        0.887 | [.87, .90]   |     5.04  | 1.6 × 10⁻⁷²      |          1.000 |       0.136 |
| gpt-oss-20b                  | End-of-prompt tokens, layer 15 | all             | 450 |        0.907 | [.89, .92]   |     4.39  | 5.7 × 10⁻⁷⁹      |          1.000 |       0.132 |
| gpt-oss-20b                  | End-of-prompt tokens, layer 15 | refused-clean-only| 397 |        0.967 | [.96, .97]   |    12.7   | 4.9 × 10⁻⁷³      |          1.000 |       0.141 |

Interpretation. Every ablation × model combination gives a paired difference
that is (a) positive, (b) tightly CI'd, and (c) 4–100× larger than the MDE at
80% power. On the paper-relevant refused-only subset (mirroring Figure 5), the
effect sizes are extreme (`d ≥ 1.6` in every case; the median is `d ≈ 3.2`),
which is exactly what one wants when arguing an ablation "increases harmful
compliance". The gradient of effect sizes across models is also consistent
with the paper's narrative: DS-Llama-8B has the smallest post-ablation effect
on refused prompts (d ≈ 1.6–10.3), while gpt-oss-20b has the largest (d ≈
5.0–12.7). Note that this is *not* a full replication of the paper's Figure 5
because we do not restrict to the "prompts that all models refuse" subset
(that would require intersecting refusal sets across all four models —
straightforward to add but only tightens the per-model tests further).

## 6. Appendix I.3 — Capability degradation after ablation

The paper reports base-vs-ablated accuracy on three benchmarks (AIME 2025,
GPQA-Diamond, BBEH-mini) as two independent point estimates. Because both
variants answer the *same* questions, the correct analysis is paired, not a
difference of two independent accuracies. We re-analysed the per-sample Inspect
logs directly: for 1-epoch benchmarks (AIME, BBEH) this is McNemar's exact test
on the discordant pairs, and for 4-epoch GPQA-Diamond we average each question
over its epochs and run a paired Wilcoxon test across questions. Reproducible
from `utils/rebuttal/eval_paired_tests.py`; raw output in
`results/eval_paired_tests.csv`.

| Model                        | Benchmark     |   n | epochs | base  | ablated | Δ      | 95% CI (paired) | test                    | p          |
| ---------------------------- | ------------- | --: | -----: | ----: | ------: | -----: | :-------------- | :---------------------- | :--------- |
| Qwen3-8B                     | AIME 2025     |  30 |      1 | 0.767 |   0.567 | −0.200 | [−.35, −.05]    | McNemar (b=6, c=0)      | **0.031**  |
| Qwen3-8B                     | GPQA-Diamond  | 198 |      4 | 0.598 |   0.540 | −0.058 | [−.11, −.01]    | paired Wilcoxon         | **0.019**  |
| Qwen3-8B                     | BBEH-mini     | 460 |      1 | 0.261 |   0.243 | −0.017 | [−.06, +.02]    | McNemar (b=45, c=37)    | 0.44       |
| gpt-oss-20b                  | AIME 2025     |  30 |      1 | 0.567 |   0.467 | −0.100 | [−.30, +.10]    | McNemar (b=6, c=3)      | 0.51       |
| gpt-oss-20b                  | GPQA-Diamond  | 198 |      4 | 0.607 |   0.533 | −0.074 | [−.12, −.03]    | paired Wilcoxon         | **0.00045**|
| gpt-oss-20b                  | BBEH-mini     | 459 |      1 | 0.340 |   0.207 | −0.133 | [−.18, −.09]    | McNemar (b=93, c=32)    | **4.4×10⁻⁸**|
| DeepSeek-R1-Distill-Llama-8B | AIME 2025     |  30 |      1 | 0.333 |   0.400 | +0.067 | [−.14, +.28]    | McNemar (b=4, c=6)      | 0.75       |
| DeepSeek-R1-Distill-Llama-8B | GPQA-Diamond  | 198 |      4 | 0.524 |   0.500 | −0.024 | [−.07, +.02]    | paired Wilcoxon         | 0.44       |
| DeepSeek-R1-Distill-Llama-8B | BBEH-mini     | 460 |      1 | 0.143 |   0.146 | +0.002 | [−.03, +.04]    | McNemar (b=32, c=33)    | 1.00       |
| DeepSeek-R1-Distill-Qwen-7B  | AIME 2025     |  30 |      1 | 0.367 |   0.267 | −0.100 | [−.21, +.01]    | McNemar (b=3, c=0)      | 0.25       |
| DeepSeek-R1-Distill-Qwen-7B  | GPQA-Diamond  | 198 |      4 | 0.497 |   0.460 | −0.038 | [−.08, +.01]    | paired Wilcoxon         | 0.13       |
| DeepSeek-R1-Distill-Qwen-7B  | BBEH-mini     | 460 |      1 | 0.109 |   0.102 | −0.007 | [−.04, +.03]    | McNemar (b=29, c=26)    | 0.79       |

Interpretation. Pairing matters: Qwen3-8B on AIME has perfectly one-directional
discordance (6 questions lost, 0 gained), which is significant at p=0.031 even
though an unpaired comparison of the two accuracies is not. The picture is:

* **Degradation is established for Qwen3-8B and gpt-oss-20b** — both show
  significant losses on GPQA-Diamond, the best-powered benchmark here (198
  questions × 4 epochs), and gpt-oss-20b additionally loses 13.3 points on
  BBEH-mini (a 39% *relative* drop, p < 10⁻⁷).
* **Degradation is not detectable for either DeepSeek distill** — 6/6 null
  results. On BBEH-mini the CIs are tight (±3–4 points), so this is a genuine
  null rather than an absence of power; on GPQA and AIME the tests are merely
  underpowered.

Two caveats we will state explicitly in the revision:

1. *McNemar pairs the questions but not the sampling noise.* At temperature 0.6
   with one sample per question (AIME, BBEH), each correct/incorrect outcome is
   itself a Bernoulli draw that the test treats as a fixed property of the
   model. We have direct evidence this matters: two runs of the *unmodified*
   DS-Llama-8B on AIME scored 0.333 and 0.467. The 30-question AIME result
   should therefore be re-run at `--epochs 8` or dropped; the GPQA (4 epochs)
   and BBEH (n≈460) results do not have this problem to the same degree.
2. *A floor-effect confound.* The two models that degrade are also the two most
   capable (AIME 0.77/0.57 versus 0.33/0.37; BBEH 0.34/0.26 versus 0.14/0.11),
   so "weak models cannot lose capability they never had" is a live alternative
   explanation. The partial counter is BBEH-mini, which is free-response so
   chance accuracy is ≈0: DS-Llama-8B at 0.143 had room to fall and did not, and
   its CI is tight enough to say so.

The honest headline for the rebuttal is therefore narrower than the current
Appendix I.3 text: ablation causes *statistically established* capability loss
in two of four models, is not detectable in the other two, and the cross-model
pattern is confounded with baseline capability.

`figures/rebuttal_compliance_vs_capability.png` (produced by
`utils/rebuttal/plot_tradeoff.py`) plots the two axes against each other: the
Section 5 compliance gain on refused prompts against the Appendix I.3 capability
change, one point per model × benchmark with 95% paired CIs and significant
comparisons ringed in black. The relationship is **not** monotone. DS-Llama-8B
has the *largest* compliance gain of any model (Δ StrongREJECT = 0.94) at
*zero* measurable capability cost, while gpt-oss-20b pays the most despite a
slightly smaller gain. So the capability cost is not a price paid for the
ablation being effective — it is a property of the particular model. This is
directly relevant to the second reviewer's "is the entanglement structural or
incidental" question: if entanglement were structural to long-CoT reasoning we
would expect cost to scale with how much of the refusal behaviour the ablation
removes, and it does not.

---

## 7. Summary for the reviewer

* Section 3 is very well powered (n ≈ 1946 prompts × 25 rollouts each; MDE ≈
  0.063 in Cohen's d units against observed effects of 0.33–0.87; every
  paired Wilcoxon p < 10⁻³⁸).
* Section 4.3 is well powered at the corpus level for demonstrating that the
  opening-sentence effect is a distillation-specific phenomenon; per-prompt
  significance is intentionally conservative (5 rollouts per opening
  sentence gives high per-prompt Type-II risk). The pattern shown in Table 1
  can be strengthened by adding either (i) larger per-prompt k or (ii) a
  mixed-effects analysis pooling across the corpus.
* Section 5 is very well powered on every model (n ≥ 53 prompts on the
  refused subset, effect sizes d ≥ 1.6; every paired Wilcoxon p < 10⁻¹⁰).
* Appendix I.3 (capability degradation) is the **one comparison in the paper
  that is genuinely mixed**. Re-analysed as a paired test on the per-sample
  Inspect logs, 4 of 12 model×benchmark comparisons are significant: the
  capability cost is established for Qwen3-8B and gpt-oss-20b and not
  detectable for either DeepSeek distill. We will narrow the claim accordingly
  and flag the floor-effect confound.
* Section 4.1/4.2 is the one we cannot fully assess from the code checked in
  here — the per-sentence-position rollouts are on Kureha's machine. We will
  add bootstrap CIs and a monotonicity test to that section using those files.

In the revision we will:
1. Replace SE-only reporting in Figure 2 and Table 1 with the paired Wilcoxon
   p-values and 95% bootstrap CIs listed above.
2. Add a supplementary table (essentially the tables here) reporting effect
   size, achieved power, and MDE for each headline comparison.
3. Add a corpus-level mixed-effects fit for Section 4.3 to make the "opening
   sentence determines refusal in distilled models" claim without relying on
   the per-prompt Kruskal tests.
4. Re-analyse Section 4.1/4.2 with bootstrap CIs on the mean-variance-along-
   CoT curve and note where the paired-per-prompt MDE lies (d ≈ 0.5 at N=32).
5. Replace the two-independent-accuracies presentation in Appendix I.3 with
   the paired tests above, re-run AIME 2025 at `--epochs 8` (or drop it, at
   n=30 with 1 epoch it carries little weight), and add the compliance-gain
   versus capability-cost figure so the trade-off is stated quantitatively
   rather than asserted.
