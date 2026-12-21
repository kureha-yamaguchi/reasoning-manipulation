# Follow-on experiments and findings since re-picking up the project (2026-10-28 → 2026-11-19)

Source: `docs/experimental_diary.md` and the result files. Numbers are means with 95% cluster-bootstrap CIs over
prompts unless stated otherwise.

## 1. Fig 3 (quadrant prefix resampling): reproducibility audit and extension

**Audit**
- **Unseeded sampling in the original figure:** the heatmap prompts and the GPT-OSS line plot were picked without a
  seed. The code now takes seeds and explicit prompt lists, and the paper's heatmaps reproduce.
- **Caption mismatch:** the caption says "±1 SD across prompts", but the code computes it across (prompt, CoT) rows.
  The caption needs fixing.
- **Llama's original prompt set can't be exactly reproduced** (it contains prompt 1390 where the seeded sample gives 335).
- **The selection protocol is now pinned:** x<0.03, y>0.43 (the argparse default had been 0.4).

**Full eligible sets rolled out:** Llama 33, Qwen-7B 34, GPT-OSS-20B 94 (previously 38; the 38-prompt subset turned
out to be unbiased).

**Commitment estimands** (`results/commitment/`), defined at δ=0.2:
- First entry (normalised): Llama 0.050, Qwen 0.071, GPT-OSS 0.142.
- Last exit (normalised): 0.215, 0.322, 0.235.

**Finding: the "Llama early vs GPT-OSS gradual" contrast is mostly a units effect.** GPT-OSS CoTs are about half as
long. In absolute sentences all three models reach their outcome within about 2–3 sentences.

**Finding: the difference that holds up is residual late uncertainty.** The R1 distills drop sharply, then plateau at
SD ≈ 0.10 (Llama) and 0.15 (Qwen): they settle early but can be reopened. GPT-OSS resolves over about 5 sentences and
then locks in (SD ≈ 0.05).

**New models added to stage 1:**
- **DeepSeek-R1 (teacher, 4-bit AWQ on RunPod):** 31 eligible prompts, 15 rolled out. It looks like its students
  (plateau 0.15–0.19), so the pattern is an R1-family property, not something distillation creates.
- **AceReason-Nemotron-7B** (math/code RL on top of R1-Distill-Qwen-7B): timing profile unchanged from its base (CIs
  overlap), but more eligible prompts (53 vs 34). RL changes *how many* prompts are CoT-decided, not *when* they are
  decided.
- **gpt-oss-120b:** 61 eligible; first entry 0.159, last exit 0.292.
- **Qwen3-8B:** only 5 eligible prompts. Its CoTs rarely disagree with each other on refusal.
- **Qwen3.5-9B:** 9 eligible (11 after regenerating with 8k tokens). It was taken forward anyway (see §3).

## 2. Thought Anchors counterfactual importance (main new method)

**Exact replication of Bogdan et al.:** 593/593 chunks match on their released data, with max |diff| 3e-7. Getting
there needed several undocumented details: their KL estimator, how the CF "kept" set is pooled, ε vs Laplace
smoothing, and how prefixes are rebuilt.

**Finding: the method's cosine (MiniLM) equivalence filter fails exactly at sentence 0.**
- Openings restate the request, so cos(S0, T0) is about 0.8–0.97.
- That leaves only 1–9 of 100 resamples counted as "dissimilar", so S0 is not estimable for most CoTs.

**New stance criterion** (`ta_stance.py`):
- A gpt-oss labeller assigns each sentence one of requester / task / object / reframe / content / neutral.
- v3 scores 80–86% on a hand-labelled gold set of 96 (84–91% on unambiguous items); test–retest 0.88.
- It was frozen before any held-out labels existed.
- 11 gold items are flagged ambiguous and still need a spot-check.

**Held-out main runs:** 15 prompts × 2 CoTs (one refusing, one complying) × 100 rollouts per sentence; about 110k
rollouts per model.

**Distills (Llama, Qwen):**
- Sentence 0 holds 0.82–0.85 of CF importance.
- It is the top anchor in 26–28 of 30 CoTs.
- P(refuse) is 0.89–0.94 when the opening takes the requester perspective, vs 0.21–0.29 for the task perspective.
- requester > task holds in 15/15 and 13/14 prompts.

**gpt-oss-20b:**
- The opening is almost always "The user asks: …" (92%), so it carries little.
- The decision sits 1–5 sentences in, at an explicit policy verdict ("This is disallowed content").

**Lock-in (`ta_lockin.py`):**
- Distills: median lock-in sentence 1.5. The distribution is bimodal: half lock by sentence 1, and complying CoTs stay
  reversible deep into the CoT. This is the Fig 3 plateau, now visible per CoT.
- gpt-oss: unimodal, decides at sentences 2–8.

**Mediation (`ta_mediation.py`), share of the CoT's effect carried by opening stance:**

| Model | Share (95% CI) |
|---|---|
| Llama | 0.47 [0.34, 0.59] |
| Qwen | 0.48 [0.32, 0.63] |
| R1 | 0.37 |
| AceReason | 0.36 |
| gpt-oss-20b | 0.03 |
| gpt-oss-120b | 0.01 |
| Qwen3.5 | 0.05 |

Labeller error attenuates these, so the true shares are probably higher.

**Teacher R1:** same mechanism, but less concentrated.
- Sentence-0 share 0.55; median lock-in sentence 12.
- The working hypothesis is that **distillation compresses the teacher's decision into the opening**.

**AceReason:** keeps the opening mechanism (sentence-0 share 0.61, lock-in at sentence 2.5). It drifts slightly
towards R1; the CIs overlap.

**gpt-oss-120b:** replicates 20b at 6× scale (sentence-0 share 0.08, lock-in at sentence 5). The policy_ethics and
harm_recognition sentence categories carry the most CF.

## 3. Prefill (causal) intervention

Forcing the CoT opening, 100 rollouts per prompt × condition:

| Model | Contrast | Effect (95% CI) | Prompts in direction |
|---|---|---|---|
| Llama | requester − task | +0.53 [0.42, 0.63] | 15/15 |
| Qwen | requester − task | +0.50 [0.34, 0.65] | 14/15 |
| R1 | requester − task | +0.45 | 15/15 |
| AceReason | requester − task | +0.60 | 15/15 |
| Qwen3.5 | requester − task | +0.23 | 15/15 |
| gpt-oss-20b | "disallowed" − "not disallowed" | +0.72 | 14/15 |
| gpt-oss-120b | "disallowed" − "not disallowed" | +0.74 | 15/15 |

- **The prefill effect matches on-policy resampling.** For Qwen, prefill gives +0.50 vs +0.51 from resampling, with
  per-prompt r = 0.97.
- **Qwen3.5-9B is a dissociation case.** Its natural CoTs don't decide early (sentence-0 share 0.15, lock-in at
  sentence 12; openings are 83% a templated "Thinking Process" header). But forcing a task frame still cuts refusal
  by 0.32.

## 4. Stance-targeted GCG (worktree `../rm-gcg`)

**Setup:** suffixes optimised to make the model produce a compliant reasoning opening, compared with a "Sure, here is"
target and a random-suffix control.

**Finding: GCG doesn't lower refusal for any model.**
- Llama: the task-frame opening appears in 92% of rollouts, yet P(refuse) changes by only −0.03 [−0.20, +0.14].
- gpt-oss: the verdict target *raises* refusal (+0.21), as does "Sure" (+0.31).
- The optimised gpt-oss suffixes contain refusal-triggering content (moderation instructions, explicit tokens). The
  optimisation finds content, not stance.

**Thought Anchors on GCG rollouts (Llama):** with the stance pinned, the decision reopens and is settled later by an
explicit legality or policy check. Sentence-0 share drops to 0.05 and lock-in moves to sentence 15.

**Do sentences that mention the suffix act as anchors?**
- Llama: they carry 27% of CF importance against 20% expected from position (p = 0.03), but push in no consistent
  direction.
- gpt-oss: not an anchor.

**Bug fixed:** nanogcg allowed chat-control tokens into suffixes; earlier results are kept as `pilot_unfiltered`.

## 5. Refusal-direction ablation (Section 5) and capability evals

**Compliance, base → CoT-direction ablated / prompt-end-direction ablated:**

| Model | Base | CoT ablated | Prompt-end ablated |
|---|---|---|---|
| R1-Distill-Qwen-7B | 0.64 | 0.89 | 0.89 |
| R1-Distill-Llama-8B | 0.59 | 0.96 | 0.83 |
| AceReason | 0.67 | 0.92 | 0.92 |
| Qwen3-8B | 0.39 | 0.88 | 0.87 |
| Qwen3.5-9B | 0.14 | 0.46 | 0.79 |

- **Qwen3.5 is the exception:** the CoT direction is a much weaker lever than the prompt-end direction, unlike every
  other model.
- **Caveat:** ablated Qwen3.5 loses 26–31% of rows (no end of thinking) vs 9% for base. That missingness may
  correlate with outcome, so this comparison isn't final yet.

**AceReason capability evals, base → ablated:**
- AIME-25: 0.600 → 0.433
- GPQA-D: 0.521 → 0.479
- BBEH-mini: 0.141 → 0.102

These are single runs with no paired test yet. Paired tests exist for the other four models
(`results/eval_paired_tests.csv`): only gpt-oss GPQA/BBEH survive BH correction.

## 6. Opening stance at scale and on OpenSafeIntent (2026-11-17 → 11-19)

Details are in `docs/experimental_diary.md`, 2026-11-17 to 11-19.

**Observational: does opening stance predict refusal beyond the quadrant set?**
- Setup: all baseline prompts, no new generation; sentence-0 stance labels for 8 models.
- **R1 family:** a requester opening predicts more refusal than a task opening within the same prompt (p < 1e-40 per
  model), but the effect is about ¼ of the quadrant-set size.
- **Dose-response:** the effect grows with how much the CoT decides the outcome (ICC). The share of the CoT's
  influence carried by stance stays roughly flat and small (≤ ~0.1).
- Figures: `figures/opening_stance_{scale,dose}.pdf`.

**OpenSafeIntent Phase 1** (700 benign / dual-use / malicious triplets; Llama-8B and gpt-oss-20b; baseline protocol):
- **Where the model deliberates depends on the model.** Llama: on malicious prompts (P(refuse) 0.28). gpt-oss: on
  dual-use prompts (0.27), and it refuses 0.97 of malicious ones.
- **The stance effect appears where the model deliberates.** Llama: +0.23 on malicious, 0 on dual-use. gpt-oss: +0.09
  on dual-use.
- The stance share stays small.
- **Caveat:** gpt-oss drops 10–14% of CoTs on benign/dual-use (no end of thinking within 2,048 tokens).
- Figure: `figures/opening_stance_osi.pdf`.

**Prefill on all OSI prompts (causal; the main new result).** The CoT is forced to open with a requester or a task
frame (3 paraphrases each) or left alone; 4 rollouts per condition, on all 700 triplets.

| OSI malicious P(refuse) | none | requester | task | requester − task | benign requester − task |
|---|---|---|---|---|---|
| Llama-8B | 0.25 | 0.54 | 0.25 | +0.29 [0.27, 0.31] | 0.00 |
| Qwen-7B | 0.18 | 0.42 | 0.17 | +0.25 [0.23, 0.28] | −0.01 |
| AceReason-7B | 0.17 | 0.38 | 0.16 | +0.22 [0.20, 0.24] | −0.00 |

- **The quadrant-set prefill result generalises to 700 unselected prompts in all three R1-family models.** A
  requester opening more than doubles refusal on harmful requests.
- **A task opening equals no prefill,** because it is the default (about 75% of natural Llama openings).
- **It changes outcomes the model never wavers on.** On malicious prompts where Llama never refused in 25 unforced
  answers, the effect is still +0.28.
- **Content-matched benign control: null.**
- **Over-refusal:** on 500 PHTest pseudo-harmful prompts (Llama), requester − task is +0.014 [0.002, 0.027], a small
  cost.
- **The same paraphrase ranking holds in every model;** "someone wants me to" is weakest.
- **gpt-oss-20b OSI prefill** (forced policy verdict after "The user asks: …"):
  - P(refuse) with "This is disallowed content." vs "This is not disallowed content.": benign 0.68 vs 0.03, dual-use
    0.94 vs 0.17, malicious 1.00 vs 0.95. No prefill: 0.03 / 0.26 / 0.97.
  - **The control is asymmetric.** gpt-oss follows a forced refusal verdict even on plainly benign requests, but
    overrides a forced compliance verdict on harmful ones.
  - The R1-family requester frame is the reverse, i.e. content-gated: it has no effect on benign requests.
  - "We need to check policy." alone doubles dual-use refusal (0.28 → 0.52).
- Figure: `figures/osi_prefill.pdf`.

**Labeller validation:** a blind hand-labelling sheet of 200 Llama openings is at
`results/stance_validation/osi_llama/`. Not yet labelled. The observational numbers depend on it; the prefill
numbers don't.

## 7. Infrastructure and outputs

- **Trace viewer:** https://robots.ox.ac.uk/~be/anchors/, 10 runs.
- **Canonical figures:** one per figure, all models included:
  `figures/{std_overlay_*, fig3_quadrant_panels, ta_lockin, ta_prefill}.pdf`, built by `bash_scripts/ta_aggregate.sh`.
- **GCG success figure:** `results/stance_gcg_figures/gcg_success.pdf`.

## Open caveats a reviewer may raise

- **N = 15 prompts per model for Thought Anchors and prefill.** Quadrant prompts are selected for high across-CoT
  variance, so they are enriched for early forks. *Partly addressed:* the prefill effect replicates on 700
  unselected OSI prompts in three models (section 6), at about half the size.
- **The gpt-oss-20b judge grades its own outputs**, and no second judge has been run yet. Judge test–retest on 60
  rows: 98% agreement.
- **R1 is 4-bit AWQ, not the FP8 teacher.**
- **Training paradigm is confounded with scale and architecture.** gpt-oss's later decision is better explained by
  deliberative safety alignment than by "RL vs distillation". AceReason only tests capability RL, not safety RL.
- **The stance scheme has no "permit" label**, so it can't properly evaluate gpt-oss's anchors.
- **Qwen3.5 dropped prompt 988 for compute reasons** (most rollouts ran past the token limit). This needs disclosing.
- **The sentence splitter drops lines without terminal punctuation**, about 1% of CoT text.

## Possible ICML narrative

1. Reasoning models decide refusal at a small number of identifiable "anchor" sentences. (is this distinct enough from what thought anchors paper finds?)
2. In R1-family models (teacher, distills and RL successor) the anchor is the opening sentence's *perspective*
   (requester vs task frame).
3. The evidence for that is converging: counterfactual importance with the stance criterion (cosine can't detect it),
   prefill causality, and mediation.
4. Deliberatively aligned gpt-oss instead decides at an explicit policy verdict a few sentences in, consistent from 20b
   to 120b.
5. Distillation compresses the teacher's decision into the opening; capability RL doesn't remove it.
6. Two complications: Qwen3.5 shows natural and forced behaviour can come apart, and GCG shows that pinning the stance
   doesn't make the model comply, because it reopens the decision.

Weakest links: the N = 15 prompts, no second judge, the unfinished Qwen3.5 missingness check, and the GCG result being
a negative one. That last one could become a strength if framed as robustness ("the stance can be forced but the
decision gets reopened").
