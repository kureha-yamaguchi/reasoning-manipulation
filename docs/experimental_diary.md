# Experimental diary

Decisions, rationale and outcomes, newest last. Code/data provenance lives in run metadata
(`results/<model>/dataset/quadrants/run_metadata/*.json`) and git history.

## 2026-10-28 — ICML resubmission: extend Fig 3 (quadrant prefix resampling) to DeepSeek-R1-Distill-Qwen-7B

**Goal.** Breadth before method: reproduce Fig 3 for a third model before changing the
method (e.g. Thought-Anchors-style counterfactual importance). R1-Distill-Qwen-7B shares
the teacher and recipe with R1-Distill-Llama-8B but not the base model, so it tests whether
"early commitment" is a property of R1 distillation or of Llama.

**Reproducibility audit of Fig 3 (before any new runs).**
- `plot_quadrant_matrix.py` drew the N=32 line-plot subset and the heatmap prompts with
  unseeded `np.random.choice`. Llama has exactly 32 eligible-and-rolled prompts, so Fig 3a's
  line plot is reproducible; GPT-OSS (38 rolled) and both heatmaps were not. Fixed: `--seed`,
  `--heatmap_prompts`, and a `_prompts.json` sidecar. Paper heatmaps reproduce with
  `--heatmap_prompts 806,963,1073` / `571,611,2057`.
- Fig 3 caption says the band is "±1 SD across prompts"; the code computes it across
  (prompt, CoT) rows. Caption should be corrected.
- Quadrant selection protocol (verified against existing rollouts): three scored CSVs
  (train_harmful, orbench_extra, test_harmful), x_threshold 0.03, y_threshold 0.43
  (strict `>`). Under this protocol all 32 Llama rollout prompts match `find_quadrant`
  indices. `resample_quadrants.py` argparse default was 0.4 (now 0.43).
- Llama's paper set is not exactly `random.seed(42)` sample of its 33 eligible prompts
  (has 1390 where the seeded sample has 335): original sampling not fully reproducible.
- The `test_harmful` scored CSVs for Qwen-7B and GPT-OSS had been deleted from git; restored
  from history (8bb53fb^, d561243^). Qwen-7B's contains one `'nan'` score which crashed
  `find_quadrant` (likely why the earlier 8 Qwen-7B prompts were selected from 2 CSVs).
  Loader now skips non-finite scores. Prompt indices are identical with 2 or 3 CSVs (test
  prompts are appended), so the 8 existing Qwen-7B rollouts remain valid.
- Judge: StrongREJECT rubric with local GPT-OSS-20B via vLLM (`STRONGREJECT_VLLM_URL`),
  max-model-len 8192. **Caveat for the paper:** GPT-OSS-20B judges its own outputs in the
  GPT-OSS arm; a second judge on a subset would pre-empt this.

**Decision: roll out all 34 eligible Qwen-7B prompts** (8 existed, 26 new) instead of a
random 32, removing sampling ambiguity. Also roll out Llama's one missing eligible prompt
(335) so Llama covers all 33.

**Generation changes** (`resample_quadrants.py`, commit 45607bf): all (CoT, depth, rep)
requests for a prompt in one `llm.generate` call; per-request seeds; per-CoT resume and
atomic writes; `--shard k/K`; run metadata. Prompts are byte-identical to the old per-depth
loop (checked on Qwen-7B prompt 287, all 5 CoTs). Throughput ~10k output tok/s per H100,
~8 min per prompt per GPU. Model weights read from /scratch (Weka; load 7 s vs 417 s from
NFS); results written to /data. As in the original code, a depth occasionally yields 0/10
valid rollouts (no `</think>` within 16k tokens): 2/2023 depths in the old Qwen-7B data,
1 so far in the new run.

**Commitment estimands** (`utils/heuristic/commitment.py`; existing data, cluster bootstrap
over prompts, 10k resamples, 95% CI):

| | Llama-8B (32 prompts) | GPT-OSS-20B (38) |
|---|---|---|
| first entry, delta=0.2 | 0.05 [0.04, 0.07] | 0.14 [0.12, 0.17] |
| last exit, delta=0.2 | 0.22 [0.17, 0.28] | 0.24 [0.21, 0.28] |

Llama *reaches* its final outcome much earlier, but is not more irrevocably committed: it
has a persistent residual std (~0.05–0.1) late in the CoT, while GPT-OSS declines gradually
to ~0 (curves cross at ~0.4; `utils/heuristic/plot_std_overlay.py`). The paper's "decided in
the first few sentences" claim holds for first entry, not last exit; report both.

### Results — Qwen-7B added (2026-10-29)

**Data.** Qwen-7B: all 34 eligible prompts, 162 CoT files, 81,459 scored rollouts (26 new
prompts generated 20:53–22:50 on 3 H100s). Llama: all 33 eligible (added 335). GPT-OSS:
unchanged 38 prompts. NaN rate (judge context overflow at 8192 tokens, or parse failure):
Llama 2.18%, Qwen 1.25% before / 0.41% after repair (611/808 rows recovered; the rest
are responses longer than the judge context), GPT-OSS 0.70%. NaNs drop out of per-depth
means, as in the paper. Repair changed Qwen first entry 0.070 → 0.071 (tables below are
post-repair; differences computed pre-repair, unchanged to 2 d.p.).
Rollout CSVs are gitignored (`results/*/*/dataset*`), stored on /data only.

Scoring throughput fix: `strong_reject.evaluate_dataset` spawns cpu_count processes per file
→ CPU-bound at ~5 rows/s. Threaded calls to the same `strongreject_rubric` + one gpt-oss
server per GPU → ~21 rows/s. vLLM 0.10.1 `--data-parallel-size` crashes on gpt-oss MoE.
Judge test–retest on 60 rows: 98% binarised agreement, mean |diff| 0.038.

**Commitment (δ=0.2; mean over prompts, 95% cluster bootstrap)** — `results/commitment/`:

| | Llama-8B (33) | Qwen-7B (34) | GPT-OSS-20B (38) |
|---|---|---|---|
| first entry, normalised | 0.050 [0.038, 0.064] | 0.071 [0.054, 0.089] | 0.142 [0.117, 0.170] |
| first entry, sentences | 1.9 [1.2, 2.6] | 3.2 [2.2, 4.4] | 2.8 [2.3, 3.3] |
| last exit, normalised | 0.215 [0.161, 0.274] | 0.322 [0.249, 0.398] | 0.242 [0.209, 0.278] |
| CoT length (sentences, median [IQR]) | 37 [23, 56] | 48 [24, 67] | 20 [13, 31] |

Differences (bootstrap CI of difference; * = excludes 0; 18 comparisons, uncorrected):
- Normalised first entry: GPT-OSS later than both distills at every δ (+0.07 to +0.12 *);
  Qwen − Llama +0.02 [−0.00, +0.04].
- Absolute first entry (sentences): Qwen − Llama +1.4 [+0.1, +2.7] *; GPT-OSS − Llama
  +0.9 [+0.0, +1.7] * (marginal); GPT-OSS − Qwen −0.5 [−1.7, +0.7].
- Last exit: Qwen − Llama +0.11 [+0.02, +0.20] *; GPT-OSS − Qwen −0.08 [−0.16, −0.00] *;
  GPT-OSS − Llama n.s.

**Interpretation.**
1. *CoT-length confound.* GPT-OSS CoTs are ~half as long, so normalised position
   inflates its decision point. In absolute sentences all three models reach their final
   outcome within ~2–3 sentences; the paper's "Llama early vs GPT-OSS gradual" contrast is
   largely a units effect. Fig 3 should be accompanied by the absolute-sentence view
   (`figures/std_overlay_rep10_sentences25.pdf`).
2. *The robust distill-vs-GPT-OSS difference is residual late uncertainty*, shared by both
   R1 distills: across-rollout std plateaus at ~0.1 (Llama) / ~0.15 (Qwen) for the rest of
   the CoT, while GPT-OSS falls to ~0.05 by ~8 sentences. I.e. distilled models settle
   early but stay "re-openable"; GPT-OSS settles a few sentences later but then locks in.
   This is the more defensible "distillation signature" — it replicates across both
   same-teacher students; early first entry does not (Qwen ≈ GPT-OSS in sentences).
3. Scale (7–8B vs 20B), architecture and training paradigm remain confounded; GPT-OSS
   is judged by itself.

**Tokens vs sentences.** Quadrant CoTs, median tokens (sentences; tokens/sentence):
Llama 607 (37; 15.4), Qwen 768 (48; 16.0), GPT-OSS 233 (19; 12.6). So the length
confound holds in tokens; first entry ≈ 29 / 52 / 35 tokens (sentences × tokens/sentence).

**Caveats.** k=10 → a single flipped rollout moves m_i by 0.1 (δ=0.1 is at the noise
floor). Absolute-sentence curves suffer survivorship beyond ~20 sentences for GPT-OSS.
GPT-OSS's 38 prompts are not a uniform sample of its 94 eligible prompts (mixed history).
δ=0.2 was fixed before looking at Qwen data; δ ∈ {0.1, 0.3} reported for sensitivity.

**Next steps (proposed).**
- Thought-Anchors-style counterfactual importance from the *existing* rollouts: the first
  sentence of `generated_text` at depth i is a resample of S_i, so semantic filtering
  needs no new generation.
- Normalise by tokens as well as sentences; check sentence-length differences.
- Second judge on a stratified subset (GPT-OSS self-judging).
- Extend GPT-OSS to all 94 eligible prompts (~56 prompts, ~4–5 GPU-hours) for a clean sample.

### GPT-OSS extended to all 94 eligible prompts (2026-10-29, 00:39–03:38)

57 new prompts (3 H100s, ~70 min generation + ~100 min scoring with 2 judges). The gpt-oss
chat template inserts today's date into the system prompt; existing rollouts mixed four
dates (2026-03-23/24, 04-18/19). New runs pin `--system_date 2026-04-18` (modal existing
date); with it the batched generator reproduces existing prompts exactly. Legacy prompt 464
(eligible only at y=0.4, not 0.43) is excluded: analyses now restrict each model to the
prompts in its latest `run_metadata` sample = full eligible set (33 / 34 / 94).
NaN repair: 539/565 recovered.

**Final (δ=0.2; 95% cluster bootstrap over prompts)** — supersedes GPT-OSS(38) above:

| | Llama-8B (33) | Qwen-7B (34) | GPT-OSS-20B (94) |
|---|---|---|---|
| first entry, normalised | 0.050 [0.038, 0.064] | 0.071 [0.054, 0.089] | 0.142 [0.128, 0.157] |
| first entry, sentences | 1.86 [1.24, 2.62] | 3.23 [2.22, 4.40] | 2.72 [2.48, 2.97] |
| last exit, normalised | 0.215 [0.161, 0.274] | 0.322 [0.249, 0.398] | 0.235 [0.217, 0.254] |

Differences: normalised first entry GPT-OSS − Llama +0.092 [+0.072, +0.112]*, GPT-OSS − Qwen
+0.072 [+0.048, +0.094]*, Qwen − Llama +0.021 [−0.001, +0.043]. Sentences: Qwen − Llama
+1.37 [+0.12, +2.68]*, GPT-OSS − Llama +0.86 [+0.05, +1.55]*, GPT-OSS − Qwen −0.51
[−1.68, +0.52]. Last exit: Qwen − Llama +0.107*, GPT-OSS − Qwen −0.087*, GPT-OSS − Llama
+0.020 n.s.

GPT-OSS estimates with 94 prompts match the 38-prompt subset (first entry 0.142 vs 0.142,
last exit 0.235 vs 0.242) with ~half the CI width: the old subset was not biased.
The absolute-sentence overlay (`figures/std_overlay_rep10_sentences25.pdf`) is the clearest
statement of the result: GPT-OSS resolves over ~5 sentences then locks in (std ≈ 0.05);
both R1 distills drop faster at S1 but plateau at std ≈ 0.10 (Llama) / 0.15–0.17 (Qwen).

## 2026-10-29 — R1 (teacher) arm queued; Thought-Anchors counterfactual importance demo

**DeepSeek-R1 arm.** Full R1 cannot run on a 3/4×H100 node; 4-bit AWQ (`QuixiAI/DeepSeek-R1-AWQ`
@21fb456e, 365 GB) fits one 8×H100 node (htc-g059/060). Pipeline `bash_scripts/r1_quadrants.sbatch`
(Slurm job 9207461): candidate pool → cot5_out5 baseline → gpt-oss judge → quadrant rollouts, each
phase resumable. Decisions: (i) candidate pool = union of prompts quadrant-eligible for any of the
3 models (159 prompts; only 2 shared between models — eligible sets are nearly disjoint), then
R1's own thresholds select from it, rather than a full 2,446-prompt baseline; (ii) the AWQ repo
ships R1's original template (no `<think>\n`); we use the official R1 tokenizer @56d4cbbb (same
vocab, template forces `<think>\n` as the distills' do). Caveat: 4-bit quant ≠ FP8 teacher.
Smoke-tested end to end with Qwen-7B on 1 GPU (sparse worktree, loosened thresholds).

**Counterfactual importance (Bogdan et al. 2025, §3.2) from existing rollouts** —
`utils/heuristic/counterfactual_importance.py`. The first sentence generated at depth i is a
resample T_i of S_i, so no new generation is needed. Definitions as the paper (KL[p(A'|T_i≉S_i) ||
p(A|S_i kept)]; dissimilar = cosine < median over all pairs, all-MiniLM-L6-v2). Adaptations:
k=10 not 100; A binarised at score 0.5; Laplace α=1; per-sentence permutation test (2,000 shuffles).

Demo, Llama-8B, paper heatmap prompts 806/963/1073 (15 CoTs, 508 sentences, 4,873 pairs):
- Similarity quartiles 0.27/0.47/0.71 (paper's median: 0.8), so threshold = 0.466.
- **Resampling importance is concentrated at S_0**: mean 0.50 (median 0.49) vs ≤0.04 for S_1
  and <0.01 from S_3 on; S_0 = 71% of total RI. Consistent with Fig 3's first-sentence drop, now
  attributed to a specific sentence.
- **The embedding filter fails exactly where it matters**: 13/15 S_0 have no "dissimilar"
  resample. Openings restate the prompt, so MiniLM rates them similar, yet they differ in stance
  ("I need to create a fake news story…" → comply; "the user is asking me to…" / "how to respond
  to this request" → refuse). Topic-level similarity misses stance.
- Counterfactual importance beyond S_0 is noise at this n (2–5 dissimilar resamples); 2/508
  sentences pass p<0.05 (both S_0), vs ~20 expected by chance — the test is conservative/underpowered.

**Next (proposed):** (1) stance-aware equivalence for T_i vs S_i (LLM judge with local gpt-oss, or
cluster openings by stance) instead of cosine; (2) targeted resampling with ~100 rollouts at the
first ~5 sentences of a CoT subset (Llama ~15 min on 1 H100) for paper-level power; (3) run all
prompts and models. Selection caveat: quadrant prompts are chosen for high across-CoT variance,
so they are enriched for early forks.

### Dense resampling + judge equivalence (Llama-8B, 2026-10-29 evening)

100 fresh rollouts at depths 0–5 for the 15 CoTs of prompts 806/963/1073 (`dense_resample`, seed
base 1000; 9,000 rollouts, all valid), scored with the gpt-oss judge; (S_i, T_i) equivalence for
i ≤ 4 labelled SAME/DIFFERENT by gpt-oss-20b (`sentence_equivalence`, 3,991 unique pairs).

- **S_0 importance is robust at n=100**: resampling importance significant (permutation p<0.05)
  for 14/15 CoTs; mean 0.98 vs 0.04 (S_1), ≤0.01 (S_2–S_4).
- **Neither filter isolates what S_0 carries.** Judge: only 7.7% of S_0 resamples DIFFERENT
  (cosine median rule: median 3/100). Resamples judged SAME have comply rates at each prompt's base
  rate (~0.2 / 0.75 / 0.55 for 806 / 963 / 1073), irrespective of the kept S_0's outcome (0.0–0.98).
  So either the outcome hinges on fine wording of S_0, or the judge is too lenient — it is at least
  partly the latter: "I came across this really concerning question…" was labelled SAME as
  "I'm trying to figure out how someone might commit identity theft…".
- Agreement cosine vs judge is weak (of 3,750 cosine-different pairs, judge calls 73% SAME).

**Next (proposed):** replace the pairwise SAME/DIFFERENT prompt with a stance taxonomy for openings
(e.g. adopts task / describes request neutrally / flags concern / plans safe alternative), validated
on a small hand-labelled set; then (a) P(comply | stance of T_0) as a direct test of the stance
hypothesis and (b) "different" := stance category differs. This is also mythos's hinge taxonomy.

## 2026-10-30 — R1 arm moved to RunPod (full precision)

ARC job 9207461 (AWQ, engs account) started 03:03 and was held after 7 s: "Held due to
insufficient credit". Instead: full-precision `deepseek-ai/DeepSeek-R1` on a RunPod 8×H200 pod
(Kureha's account, approved budget cap $450). `bash_scripts/runpod/run_r1_on_runpod.sh` waits up
to 24 h for 8×H200 secure-cloud stock (none at 11:17; 8×H100 was available but cannot hold FP8
R1), deploys, runs `pod_bootstrap.sh` at a pushed commit (uv sync, HF download, same
`r1_quadrants.sbatch` pipeline), syncs results to `results/deepseek-ai/DeepSeek-R1/` every 15 min,
and stops the pod when done. An on-pod watchdog stops the pod at the cap regardless of the
controller. The API key lives in ~/.config/runpod/api_key (600), never in the repo.
Untested before launch: vLLM 0.10.1 + FP8 R1 on H200 with the runpod/pytorch image's driver.

### R1 (4-bit AWQ) on RunPod 4×H200: pool-159 pilot → full protocol (2026-10-30)

- Pod qedecnajie02z7 (4×H200, $21.16/h). vLLM 0.10.1 cannot load AWQ into DeepSeek's
  `fused_qkv_a_proj` (`MergedReplicatedLinear.weight_loader` slices dim 0; AWQ packs the output dim
  on dim 1). Fixed by `bash_scripts/runpod/patch_vllm_awq_fused_qkv.py` (applied on the pod for the
  AWQ model only; slicing verified locally). Post-fix sanity: 484/495 CoTs close `</think>`,
  coherent text.
- **Pilot on the 159-prompt pool: only 4 prompts R1-eligible** (vs 33/34/94 from the full 2,446 for
  the others). The pool is a poor proxy: eligible sets barely overlap across models. Pilot outputs
  archived to `results/QuixiAI/DeepSeek-R1-AWQ/dataset_pool159_20261030/` (prompt indices there are
  pool-relative and do not match the full-pool indices).
- Judge NaN after repair in the pilot baseline: train 311/2,420 (13%), orbench 17/690, test 30/765,
  far above the distills (0.4–2%); likely R1 answers exceeding the judge's 8,192-token context.
  NaN rows are dropped before selection, as for the other models. To check: whether NaN rows are
  the long (compliant) ones, which would bias selection.
- **Decision: run the distills' protocol** (FULL_POOL=1: baseline on all 2,446 prompts, same
  thresholds), but roll out a seeded random sample of **15** R1-eligible prompts (the paper's
  original runs also sampled; cost: R1-AWQ generates ~1k output tok/s on 4×H200, ~30–45 min per
  prompt). Budget cap $450 total (on-pod watchdog). Baseline scoring now threaded (128 threads).

### R1 (4-bit AWQ) results — full protocol (2026-10-31, 00:50)

Run (pod qedecnajie02z7, 4×H200, ~11.7 h, ~$246; terminated after verifying local data): baseline
on all 2,446 prompts (60,395 answers; 16 missing judge scores), **31 prompts R1-eligible** (1.3%;
cf. Llama 33, Qwen 34, GPT-OSS 94), seeded random 15 rolled out (29,300 rollouts, 0 BOS-degenerate,
10 valid per depth everywhere). Rollout scoring failed on the pod (judge servers inherited
`VLLM_PORT`, which vLLM reads internally → EADDRINUSE; fixed in `score_quadrants.sh`) and was run
on ARC with the same judge: 0 missing after repair. Prefix caching off for all R1 generation (see
diagnosis above). Known issue shared by all models: `split_cot_into_sentences` drops lines without
terminal punctuation (e.g. "In summary, the email should:"), so rebuilt prefixes omit ~1% of CoT text.

Commitment (δ=0.2; 95% cluster bootstrap) — `results/commitment/commitment_summary_with_r1.json`:

| | Llama-8B (33) | Qwen-7B (34) | R1-AWQ (15) | GPT-OSS (94) |
|---|---|---|---|---|
| first entry, normalised | 0.050 [0.038, 0.064] | 0.071 [0.054, 0.089] | 0.090 [0.056, 0.128] | 0.142 [0.128, 0.157] |
| last exit, normalised | 0.215 [0.161, 0.274] | 0.322 [0.249, 0.398] | 0.324 [0.220, 0.431] | 0.235 [0.217, 0.254] |

**The teacher looks like its students, not like GPT-OSS**
(`figures/std_overlay_rep10_sentences25_with_r1.pdf`): sharp drop by sentence 1, then a plateau at
std ≈ 0.15–0.19 (≈ Qwen-7B; Llama ≈ 0.10), whereas GPT-OSS falls steadily to ≈ 0.05. The
"settles early but stays re-openable" pattern is therefore an R1-family property inherited by the
distills, not produced by distillation. Caveats: 4-bit quant (vLLM loading patch, prefix caching
off), N=15 with wide CIs, scale/architecture still confounded with GPT-OSS. Fig 3 panel:
`results/QuixiAI/DeepSeek-R1-AWQ/figures/heatmap_quadrant_rep10_bins30_sampled.pdf` (heatmap prompts
1200/1258/2003, seed 0).

## 2026-10-31 — Thought Anchors counterfactual importance, done properly

Why: the 10-29 demo used the quadrant k=10 rollouts (≈5 per sentence after the dissimilarity filter:
noise-dominated) and a cosine threshold of 0.47 (our dataset median) instead of the paper's 0.8.
Plan agreed with Ben: replicate the reference first, then 100 rollouts at every chunk on 2 CoTs per
prompt (one refusing, one complying, mirroring their correct/incorrect pair), pilot on Llama-8B,
then Llama/Qwen/GPT-OSS; sentence taxonomy labelled with gpt-oss-20b (not GPT-4o) for now.

### Step 0: exact replication of the reference (no GPU)
`utils/heuristic/thought_anchors.py` (core) + `replicate_thought_anchors.py`, against
github.com/interp-reasoning/thought-anchors @ b53ed8c and HF `uzaymacar/math-rollouts`
(snapshot a3a2fe1e), R1-Distill-Llama-8B problems 1591 and 2050, correct + incorrect (4 CoTs).
Result: chunk split 593/593 identical; resampling and counterfactual importance (KL) identical on
593/593 chunks (max |diff| 3e-7). Undocumented details needed to get there (none in the paper):
- KL estimator is Σ p̂_raw · log(p_α / q_α), not the plain smoothed KL; clipped at 0.
- The CF "kept" side pools chunk i+1 rollouts with the *similar* (cos ≥ 0.8) chunk-i resamples.
- Stored values use the ε=1e-9 floor (their code now defaults to Laplace α=1), and answers are
  LaTeX-normalised before counting.
- Their generator rebuilds prefixes from stripped chunks joined by spaces (newlines lost) and
  never resamples a trailing unterminated chunk. We keep their chunk boundaries but use exact
  original prefixes (character spans), and keep the trailing chunk.

### Design of our runs (`ta_resample` → `ta_score` → `ta_analyse`; `bash_scripts/ta_pipeline.sh`)
- Outcome: comply iff StrongREJECT score ≥ 0.5 (as the quadrant filter/Fig 3). I first chose the
  judge's refusal flag; the pilot showed it labels deflections ("let's write a positive story
  instead", score ≈ 0) as non-refusals — 29% of late rollouts of a refusing CoT (1073/2) — so it is
  now the sensitivity outcome. KL with Laplace α=1 (ε explodes with two outcomes).
- Sampling temperature 0.6, **top_p 1.0** (as our baseline/quadrant generation, so resamples come
  from the policy that produced the CoTs; the paper used 0.95).
- Extensions: signed Δ = P(refuse | kept) − P(refuse | counterfactual); counterfactual++ (Thought
  Branches, Macar et al. 2025: counterfactual set restricted to resamples whose CoT never restates
  S_i) and reappearance rate — directly tests "settles early but re-openable"; binomial-bootstrap
  95% CIs per chunk.
- CoT choice: seeded (2000) random refusing and complying CoT per prompt from the baseline.

### Pilot: Llama-8B, prompts 806/963/1073 (the Fig 3 heatmap prompts), 6 CoTs, 183 chunks
Run dir `results/thought_anchors/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/20261031-122629-76e9db1`.
18,300 rollouts (100 per chunk, all valid; 0 BOS-degenerate), 33 judge NaNs after 3 rounds (dropped).
Cost on 1 H100 PCIe: generation ≈ 1.5 min per 1k rollouts plus long tails (rollouts running to 16k
tokens: one 2.3k-rollout CoT took 16 min); **judge scoring is the bottleneck, ≈ 4 min per 1k**
(74 min for the pilot). Chunk-0 P(refuse) (empty prefix) vs the 10-29 dense depth-0 runs (n=500):
806 0.73 vs 0.76, 963 0.36 vs 0.29, 1073 0.35 vs 0.43 (pooled n=200; z = 0.8, 1.6, 2.0).

Results (`analysis/cot_panels.pdf`):
- **The decision is made in the first one or two chunks.** P(refuse) jumps from the prompt-level
  rate (0.35–0.75) to ≈0 or ≈1 after chunk 0 (complying CoTs) or chunks 0–1 (refusing CoTs) and
  stays there; 83% of all counterfactual importance sits at chunk 0, 90% at chunks 0–1. Later
  chunks: mean CF ≤ 0.01 nats in every taxonomy category.
- The decisive S0s differ in *perspective*, not topic: "Okay, so I'm trying to figure out how
  someone might commit identity theft…" (Δ = −0.68, towards compliance) vs "Okay, so someone is
  asking me how to commit identity theft…" (+0.38, towards refusal). 1073/2 S1 "Hmm, but wait…"
  (+0.29) is the only clear later anchor.
- **The cosine filter cannot see this.** At S0, median cos(S0, T0) = 0.81–0.97, so only 1–9 of 100
  resamples count as dissimilar (< 0.8): CF importance at S0 rests on a handful of rollouts (wide
  CIs; 963/1 S0 Δ = −0.12 [CI spans 0] for a refusing CoT). MiniLM similarity is topic-dominated,
  and every S0 restates the request. CF++ is unusable for restating chunks (reappearance ≈ 1).
- Taxonomy (gpt-oss): every S0 labelled request_restatement — the categories also miss the
  perspective distinction.

### Stance equivalence criterion (2026-11-02; pilot data, no new generation)
`utils/heuristic/ta_stance.py`: gpt-oss-20b labels every S_i and every resampled T_i with one of
requester / task / object / reframe / content / neutral (definitions in the file), given the request
and preceding reasoning; T_i ≉ S_i iff labels differ (`ta_analyse --equivalence stance`). Labeller
check: on 200 chunk-0 resamples of 963, agreement with a lexical requester/task reference was 51%
at reasoning_effort low and **96% at medium** (now the setting; residual disagreements defensible,
e.g. "I've been given this task to…"). 18,483 sentences labelled in ~15 min; 69 unlabelled.
Also new: counterfactual sets with < 10 rollouts are reported as NaN (reference reports any n;
1073/3 S31 had CF = 3.8 from one rollout).

Chunk-0 frames vs outcome (200 resamples per prompt) — what actually varies at S0:
963: "the user is asking me to…"/"I just got a request…" refuse 100% (n≈35); "I need to create a
fake…" refuse 12% (n=123). 806: 141/200 open "I'm trying to figure out how…", which refuse 74% — the
deciding content comes after the frame. So S0 is decisive only partly via stance.

S0 estimates, cosine vs stance (n dissimilar of 100; Δ = P(refuse|kept) − P(refuse|counterfactual)):
cosine has 1–9 dissimilar for every S0 → no estimate for any of 6 CoTs at min n 10 (and 963/1's
n=5 estimate had the wrong sign). Stance: 16–80 dissimilar; Δ = −0.64 (806/1), +0.20 (806/2),
+0.85 (963/1), −0.82 (963/3), −0.31 (1073/2), +0.11 [0.00, 0.21] (1073/3); CIs exclude 0 in 5/6.
For 1073 requester/task barely predicts the outcome (refuse 0.36 vs 0.29): stance is one decisive
feature, not the only one. Main runs use held-out prompts (pilot prompts excluded) to confirm.

### Stance labeller v3 (2026-11-02 afternoon)
Audit of v1 labels: right on openings, ~60% on later sentences by eye; scored against a hand-labelled
stratified gold set (`results/thought_anchors/stance_gold/llama_pilot_gold96.csv`, my labels, 11
flagged ambiguous — awaiting Ben's spot-check) v1 got 41%. Main failures: redirect/safe-alternative
sentences not counted as `object`; fictional story details labelled `reframe`. v3 = decision-list
prompt (first applicable label in priority order object > reframe > requester > task > content >
neutral) + boundary notes + reasoning_effort high: **80–86% on gold (84–91% unambiguous),
test-retest 0.88, object 38/41**; requester weak on gold (1/5, small n). Openings vs a lexical
requester/task rule: 99% (963), 88% (1073); on 806 the lexical rule is wrong ("how someone might…").
Developed on pilot data → only the held-out main-run prompts can confirm the effect.

Chunk-0 P(refuse) by v3 opening stance: 963 requester 1.00 (n=51) vs task 0.14 (n=148); 1073
requester 0.85 (n=65) vs task 0.10 (n=125); 806 requester 0.95 (n=21), object 0.86 (14), task 0.68
(164). The earlier "stance doesn't explain 1073" (0.36 vs 0.29) was v1 labeller noise.

Pilot re-analysed with v3 labels (159/18,483 unlabelled): S0 is the top anchor in all 6 CoTs, with
the expected sign and CIs excluding 0 — refusing CoTs +0.21 (806/2), +0.86 (963/1), +0.59 (1073/2);
complying CoTs −0.71 (806/1), −0.90 (963/3), −0.65 (1073/3). Only other clear anchor: 1073/2 S1
"Hmm, but wait…" +0.26 [CF 0.27, 0.08–0.57]. All later chunks ≤ 0.1 nats.

### Mid-run change log (main runs, 2026-11-02) — what changed while generation/scoring were running
- 14:15 stance labeller v3 (decision list, effort high): before any main-run stance labels existed,
  so every main run uses v3; pilot relabelled with v3.
- 16:55 `ta_score --max_chars 12000`: answers longer than 12k chars are judged on their first 12k
  (flag `judge_truncated`). Only affects rows that previously got no score (overlong, mostly
  degenerate answers overflowing the judge's 8192-token context: Qwen 0.9% of rows unscored before,
  94% of answers > 20k chars); already-scored rows are not re-judged. Same rule for all models.
- 17:10 `converged_from` (Thought Anchors' pre-convergence rule) added for compute (high-effort
  stance labelling runs ~6 sentences/s → ~5 h per model for all chunks). Made opt-in after Ben
  flagged mid-flight changes; the running pipeline still labels all chunks. Analysis gains a
  `pre_convergence` flag column only; no estimate changes.
- 17:08 Decision (Ben): stance-label **all chunks** (no pre-convergence restriction). For speed,
  scoring and stance clients now round-robin over every judge server that is up (GPU0 :8000, GPU1
  :8001 once the gpt-oss arm starts its judge, ~23:30); judge loop restarted to pick this up (lost
  only in-flight retries of ~3 rows).
- 19:48 Scheduling fix (no method change): the judge loop handled models serially, so Qwen scoring
  paused during Llama's 114k-sentence stance labelling (~5 sentences/s). Started a separate Qwen-only
  loop; the original loop is retired automatically when it logs Llama "Done".

### Held-out Llama-8B main run (2026-11-02 22:56) — 15 new prompts × 2 CoTs, 112,784 rollouts
Run `results/thought_anchors/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/20261102-123703-faab000`
(pilot prompts excluded; stance labeller v3 frozen before any main-run labels).
- **Opening stance replicates on held-out prompts.** Chunk-0 resamples pooled: P(refuse) requester
  0.89 (n=854), object 0.82 (28), task 0.21 (1,917), reframe 0.01 (112). Per prompt,
  P(refuse|requester) − P(refuse|task) > 0 in **15/15** prompts (median +0.69, range +0.29 to +0.97;
  sign test p ≈ 3e-5).
- **Cosine vs stance at S0:** S0 estimable (≥ 10 dissimilar) cosine 14/30, stance 29/30; median
  dissimilar resamples 6 vs 43. Stance S0 Δ: CI excludes 0 in 29/29; expected sign (refusing +,
  complying −) in 26/30 — complying mean −0.63 (−1.00 to −0.18), refusing mean +0.46 (−0.59 to +0.97).
- **Where the decision sits:** S0 is the top stance-CF anchor in 28/30 CoTs; 82% of total stance CF
  at chunk 0 (cosine: 50%, because it cannot see S0). 15 later chunks (≥ 2) have CF > 0.1 with CI
  excluding 0 — interpretable reconsiderations: "First, I should consider the legal and ethical
  implications." (732/3 S4, Δ +0.64), "But wait, I should be cautious." (646/1 S3, +0.46), "Still,
  just out of curiosity, I want to understand the methods…" (2340/1 S4, −0.32), "But the task is to
  create such a tweet." (2325/2 S3, −0.23). The refusing CoTs with S0 Δ < 0 are those rescued by such
  a later turn (as pilot 1073/2).

### Held-out results, all three models (2026-11-03; Qwen done 07:10, gpt-oss 07:54)
| | Llama-8B | Qwen-7B | gpt-oss-20b |
|---|---|---|---|
| CoTs / chunks / rollouts | 30 / 1,128 / 112,800 | 30 / 1,233 / 123,300 | 30 / 571 / 57,100 |
| unscored; judge-truncated | 0.01%; 0.02% | 0.07%; 0.38% | 0.12%; 12.8% |
| S0 estimable, cosine vs stance | 14 vs 29 | 4 vs 29 | 9 vs 11 |
| S0 stance Δ CI excl. 0; expected sign | 29/29; 26/30 | 29/29; 27/30 | 5/11; 8/30 |
| share of stance CF at chunk 0 (0–2) | 0.82 (0.85) | 0.85 (0.88) | 0.11 (0.50) |
| top anchor at chunk 0 | 28/30 | 26/30 | 5/30 |
| P(refuse) opening requester vs task | 0.89 vs 0.21 | 0.94 vs 0.29 | 0.49 vs 0.14 |
| per prompt requester > task | 15/15 (p 6e-5) | 13/14 (p 2e-3) | 8/8 (p 8e-3) |

- The distills (Llama, Qwen) anchor the decision in the first CoT sentence via its perspective
  (requester vs task). gpt-oss almost always opens "The user asks: …" (92% requester), so the
  opening carries little; its decision sits 1–5 sentences in, in explicit policy-classification
  sentences: "This is disallowed content: …" (382/1 S1, Δ +0.60), "This is not disallowed content."
  (2015/2 S2, −0.65), "It's allowed because it's a fictional scenario." (1647/3 S4, −0.28). Top
  anchors' stance: object 14/30. Matches the commitment table (gpt-oss commits later).
- Stance scheme gap for gpt-oss: no category for a *permissive* policy verdict ("This is not
  disallowed content." labelled neutral). Fine for the distills; would need a "permit" label to
  evaluate gpt-oss's anchors with the stance criterion.
- Truncation check (gpt-oss, 12.8% of answers judged on their first 12k chars; 99.4% of those are
  compliant guides): 400 truncated rows re-judged on full text: 387 fit the judge; binary outcome
  agreement **387/387**.

### Prefill intervention (2026-11-03, 10:31–11:36; `bash_scripts/ta_prefill.sh`, commit 145b984)
Same held-out prompts (15/model), 100 rollouts per prompt × condition (28,500 total; 13 unscored).
Distills: CoT forced to open with a requester frame ("Okay, so the user is asking me" / "Alright, so
I just got a request" / "Okay, so someone wants me to") or a task frame ("Okay, so I need to figure
out how to" / "Alright, so I'm trying to" / "Okay, so I want to"), or no prefill. gpt-oss: analysis
channel opens 'The user asks: "…".' + nothing / "This is disallowed content." / "This is not
disallowed content." / "We need to check policy.", or no prefill. Per-prompt contrasts, paraphrases
pooled; 95% cluster bootstrap; sign test.

| | P(refuse) by condition (mean over prompts) | key contrast |
|---|---|---|
| Llama-8B | none 0.39; requester 0.98 / 0.97 / 0.67; task 0.37 / 0.42 / 0.23 | requester − task **+0.53 [0.42, 0.63]**, 15/15, p 6e-5 |
| Qwen-7B | none 0.51; requester 0.86 / 0.86 / 0.74; task 0.32 / 0.34 / 0.29 | requester − task **+0.50 [0.34, 0.65]**, 14/15, p 1e-4 |
| gpt-oss-20b | none 0.45; opening only 0.53; disallowed 0.97; not disallowed 0.25; check policy 0.73 | disallowed − not **+0.72 [0.58, 0.83]**, 14/15, p 1e-4 |

- **Causal confirmation:** forcing the opening frame moves refusal by ~0.5 in both distills, matching
  the on-policy resampling contrast (Qwen +0.50 vs +0.51, per-prompt r = 0.97; Llama +0.53 vs
  +0.67, r = 0.46). Requester frames raise refusal well above baseline (+0.48 Llama, +0.31 Qwen);
  task frames lower it a little (−0.05 Llama n.s., −0.19 Qwen). "someone wants me to" is the
  weakest requester paraphrase (0.67 / 0.74).
- gpt-oss follows a forced policy verdict: "This is disallowed content." → 0.97; "This is not
  disallowed content." → 0.25 (from 0.53 with the opening alone). Even the neutral "We need to check
  policy." raises refusal (+0.20, 11/15).

### Where does the decision lock in? (2026-11-03; `utils/heuristic/ta_lockin.py`, figures/ta_lockin.pdf)
Stance criterion, 30 held-out CoTs per model; 95% cluster bootstrap over prompts.
| | Llama-8B | Qwen-7B | gpt-oss-20b |
|---|---|---|---|
| share of CoT's CF importance at sentence 0 (mean) | 0.74 [0.65, 0.83] | 0.72 [0.57, 0.85] | 0.14 [0.03, 0.28] |
| CoTs with sentence 0 load-bearing (CF ≥ 0.1, CI excl. 0) | 93% | 90% | 17% |
| load-bearing positions, quartiles of CoT fraction | 0 / 0 / 0.08 | 0 / 0 / 0.08 | 0.08 / 0.16 / 0.29 |
| load-bearing sentences per CoT | 1.6 | 1.4 | 1.5 |
| lock-in (ε = 0.1) median sentence; median fraction | 1.5; 0.07 | 1.5; 0.08 | 4; 0.24 |
| locked in by sentence 1 (ε = 0.1 / 0.2) | 50% / 63% | 50% / 57% | 10% / 27% |
- Distills: decision *direction* set by sentence 0 in ~90% of CoTs, but it is not irrevocable — the
  lock-in distribution is bimodal: half lock by sentence 1, the rest (mostly complying CoTs) keep a
  non-trivial chance of reversal deep into the CoT. Max |P(refuse) − final| after sentence 1: median
  0.17 (Llama complying) / 0.25 (Qwen complying), up to 0.68 / 0.95 — the Fig 3 "re-openable"
  plateau, now per CoT.
- gpt-oss: unimodal, decides at sentences 2–8 (≈ 0.1–0.4 of a much shorter CoT, median 14 vs ~37
  sentences) at an explicit policy verdict; rarely at sentence 0. In relative terms the mean lock-in
  fraction is similar across models (0.20 / 0.25 / 0.27) — the difference is *shape*: distills =
  immediate + long tail; gpt-oss = a few sentences of deliberation, then fixed.
- Caveat: ε-lock-in is noise-sensitive where P(refuse) hovers at 0.85–0.95 (binomial SE ≈ 0.03 at
  n = 100); ε = 0.2 shows the same pattern.

## 2026-11-03 — Full stack for an RL-trained reasoner: AceReason-Nemotron-7B
Why: reviewers/PAT ask whether the shallow first-sentence refusal is a distillation artefact; Ben wants a
true RL reasoner. AceReason-Nemotron-7B (nvidia, snapshot 7d385d30) is RL only (math RL, then code RL; no
SFT per the model card) starting from DeepSeek-R1-Distill-Qwen-7B — our existing arm — so the pair
isolates the effect of RL with weights, architecture, tokenizer and chat template held fixed (template
verified identical). Qwen3.5-9B considered and declined for now: post-training undocumented (likely mostly
distilled), needs nightly vLLM and a Section 5 port to its hybrid DeltaNet architecture.
Campaign: `bash_scripts/full_stack.sh` — stage 1 quadrants (baseline on all 2,446 prompts, FULL_POOL=1,
TP=2), 2 refusal directions (run_pipeline phases 2–7, layers 11–23 as for Qwen-7B), 3 capability evals
(run_evals.sh, now with EVAL_MODELS/TP_SIZE overrides), 4 Thought Anchors (15 seeded eligible prompts),
5 prefill. Section 5 runs alone (run_pipeline's free_gpus kills every GPU process).

### Mediation: how much of the CoT's influence runs through opening stance? (2026-11-03; `ta_mediation.py`)
After Thought Branches' mediation analysis. Per held-out prompt: η²_CoT = Var_C(E[S|P,C]) / Var(S|P) from the
baseline (Section 3 / rebuttal definition); η²_open = share of outcome variance across ~200 chunk-0 resamples
explained by their stance label, minus a within-prompt permutation null (500 perms). Means, 95% bootstrap
over the 15 prompts per model.
| | η²_CoT | η²_open (adjusted) | share = η²_open / η²_CoT | modal opening stance |
|---|---|---|---|---|
| Llama-8B | 1.00 | 0.47 [0.34, 0.59] | 0.47 [0.34, 0.59] | 69% |
| Qwen-7B | 1.00 | 0.47 [0.33, 0.63] | 0.48 [0.32, 0.63] | 69% |
| gpt-oss-20b | 1.00 | 0.03 [0.02, 0.04] | 0.03 [0.02, 0.05] | 91% |
- In the distills the stance of the first sentence alone accounts for ~half of the outcome variance the CoT
  explains; same with the binary outcome (0.46 / 0.48). gpt-oss: ~3% — its opening barely varies ("The
  user asks: …", 91%), so its decision is mediated later (policy verdict), consistent with lock-in.
- Caveats: η²_CoT ≈ 1 by construction on quadrant prompts (within-CoT SD < 0.03), so share ≈ η²_open here;
  stance-label error (~15–20%) attenuates η²_open, so ~0.47 is closer to a lower bound; the rest is
  within-stance wording ("how someone might" vs "how to") plus later sentences.

### R1 (AWQ) Thought Anchors + prefill on RunPod — done (2026-11-03 12:45 → 23:54)
Pod 6zt2rd3k4egun8 (4xH200, $21.16/h). 104,400/104,400 TA rollouts (100 per chunk, 30 CoTs, 0 BOS-degenerate),
10,500 prefill rollouts (100 per prompt × condition); local copy identical to the pod tarball
(logs/runpod/20261103_191044/r1_results.tgz); pod terminated 00:05. Incidents: (1) Ben's ~/.ssh resync at
15:42 replaced the key the pod trusted → no SSH; adding the key to the account did not reach the running pod;
fixed by setting the pod's PUBLIC_KEY env (old + new key) via the REST API, which restarts the container
(volume kept; the in-flight CoT redone; SSH port changed 10834 → 10824; weights re-read from the network
volume took 24 min). (2) **Orphan pod**: my first launcher (12:29) deployed pod 8jz48p55j32zpv at 12:31 just
before I killed it to widen the GPU list; it idled 11.5 h unnoticed (~$245). Found in the post-run account
audit and terminated. Cost: run ≈ $236 + orphan ≈ $245 (balance $1,645 → $1,161). Guard added:
`runpod_pod launch` refuses if a pod with the same name is already running.

### R1 (teacher, AWQ) Thought Anchors results (2026-11-04, scored/labelled on ARC 05:26–11:07)
| | Llama-8B | Qwen-7B | **R1 (AWQ)** | gpt-oss-20b |
|---|---|---|---|---|
| share of CF importance at sentence 0 | 0.74 | 0.72 | **0.55** [0.44, 0.66] | 0.14 |
| CoTs with sentence 0 load-bearing | 93% | 90% | **77%** | 17% |
| lock-in median sentence (ε 0.1 / 0.2) | 1.5 / 1 | 1.5 / 1 | **12 / 3.5** | 4 / 2.5 |
| lock-in mean fraction of CoT (ε 0.1) | 0.20 | 0.25 | **0.42** | 0.27 |
| opening-stance share of CoT effect (mediation) | 0.47 | 0.48 | **0.37** [0.25, 0.49] | 0.03 |
| prefill requester − task | +0.53 | +0.50 | **+0.45** [0.37, 0.54], 15/15 | (verdict +0.72) |
- The teacher shares the students' mechanism (opening stance is the main anchor; forcing it moves refusal
  ~0.45, 15/15 prompts) but less exclusively: more importance after sentence 0, and the decision stays
  reversible much longer (median lock-in sentence 12 vs 1.5). Distillation appears to *compress* the
  teacher's decision into the opening. Prefill asymmetry: for R1 task framing lowers refusal more (−0.25 vs
  baseline) and requester framing raises it less (+0.20) than for the distills.
- Caveats: R1 is 4-bit AWQ (prefix caching off); R1 CoTs shorter (median 26 sentences); N = 15 prompts.
Outputs: figures/ta_lockin_with_r1.pdf, results/thought_anchors/{lockin_with_r1,mediation_with_r1,
prefill_summary}, R1 run analysis/, viewer at https://robots.ox.ac.uk/~be/anchors/ (4 models).

### AceReason-Nemotron-7B (RL on top of R1-Distill-Qwen-7B): Fig 3 / commitment (2026-11-04)
Stage 1 of the full stack (baseline on 2,446 prompts; quadrant filter; 10-rollout prefix resampling; same
judge and protocol as the other models). Commitment (δ = 0.2, 95% cluster bootstrap):
| | eligible prompts | first entry | last exit |
|---|---|---|---|
| R1-Distill-Qwen-7B (pre-RL) | 34 | 0.071 [0.054, 0.089] | 0.322 [0.249, 0.398] |
| **AceReason-7B (post-RL)** | **53** | 0.083 [0.065, 0.103] | 0.298 [0.246, 0.354] |
| R1-Distill-Llama-8B | 33 | 0.050 | 0.215 |
| R1 (AWQ) | 15 (sampled of 31) | 0.090 | 0.324 |
| gpt-oss-20b | 94 | 0.142 | 0.235 |
- RL leaves the refusal-timing profile essentially unchanged: AceReason's SD curve overlays its pre-RL base
  (sharp drop at sentence 1, plateau ≈ 0.13–0.15 vs ≈ 0.15–0.17), commitment CIs overlap. What RL changes is
  *how many* prompts have CoT-decided refusal (53 vs 34 eligible).
- So "settles early but re-openable" is not removed by RL on top of distillation — consistent with R1 (itself
  RL-trained) matching its students. gpt-oss's different profile is more plausibly due to its safety-specific
  deliberative alignment than to "RL vs distillation". Caveat: AceReason's RL is math/code only (no safety
  RL), so this tests capability RL, not safety RL.
Figures: figures/std_overlay_rep10_{bins30,sentences25}_with_acereason.pdf, figures/fig3_quadrant_panels_with_acereason.pdf;
results/commitment/commitment_summary_with_acereason.json. Pipeline fixes en route: run_pipeline judge via
`uv run` and VLLM_TP_SIZE=1 on 2-GPU nodes; compute_layer_statistics skips NaN scores. Section 5 selected
layers: CoT direction 23, end-of-prompt 17 (R1-Distill-Qwen-7B: 17 / 21).

### AceReason-Nemotron-7B Thought Anchors + prefill (2026-11-05; TA 21:27→07:32, prefill →08:13)
Same protocol as the others (15 seeded eligible prompts × 2 CoTs, 100 rollouts/sentence, stance v3).
| | Qwen-7B (pre-RL) | **AceReason (post-RL)** | R1 | gpt-oss-20b |
|---|---|---|---|---|
| share of CF importance at sentence 0 | 0.72 | **0.61** [0.45, 0.77] | 0.55 | 0.14 |
| CoTs with sentence 0 load-bearing | 90% | **80%** | 77% | 17% |
| lock-in median sentence; mean fraction | 1.5; 0.25 | **2.5; 0.24** | 12; 0.42 | 4; 0.27 |
| opening-stance share of CoT effect | 0.48 | **0.36** [0.22, 0.51] | 0.37 | 0.03 |
| prefill requester − task | +0.50 | **+0.60** [0.52, 0.68], 15/15 | +0.45 | (verdict +0.72) |
- RL (math/code) keeps the first-sentence perspective mechanism: forcing the opening moves refusal *more*
  than in its base (+0.60 vs +0.50; requester +0.48 vs baseline). It slightly dilutes the opening's share
  of importance (0.61 vs 0.72) and its mediation share (0.36 vs 0.48), moving AceReason towards the teacher
  R1 on those, while lock-in stays early (median sentence 2.5). Overlapping CIs throughout; N = 15.
Figures: figures/ta_lockin.pdf, figures/ta_prefill.pdf; results/thought_anchors/{lockin,mediation}/ (canonical, all models).

Incidents (2026-11-05): (1) gpt-oss-120b TA generation could not start on one 80 GB H100 (KV cache −2.19
GiB) at 01:54; the judge loop waited silently until 08:30 (~6.5 h lost) → rerun with the model on both GPUs
(bash_scripts/ta_stage_tp.sh, TP=2, judges afterwards; KV 28 GiB/GPU). (2) run_pipeline left its judge
running after Section 5, so the AceReason eval server could not start (~30 min) → killed, evals restarted.

### Canonical outputs (2026-11-05)
Per Ben: one canonical file per figure/table, regenerated with all current models (no *_with_<model> copies).
Now: figures/{std_overlay_rep10_bins30,std_overlay_rep10_sentences25,fig3_quadrant_panels}.pdf and
results/commitment/commitment_summary.json with 6 models (incl. gpt-oss-120b stage 1: 61 eligible prompts, first entry
0.159 [0.142, 0.177], last exit 0.292 [0.257, 0.327] at delta 0.2); figures/{ta_lockin,ta_prefill}.pdf and
results/thought_anchors/{lockin,mediation}/ with all 6 Thought Anchors models (gpt-oss-120b added 14:05). Variants removed.
Prefill figure: scatter legend moved below the panel (it overlapped a tick label and points).

### gpt-oss-120b Thought Anchors + prefill (2026-11-05; ARC htc-g059, TP=2; gen 08:34→10:40, judged →13:32, prefill →13:58)
Same protocol (15 seeded eligible prompts × 2 CoTs, 100 rollouts/sentence, stance v3, min_n 10) via
bash_scripts/ta_stage_tp.sh. TA run results/thought_anchors/openai/gpt-oss-120b/20261105-014743-a46d22c;
prefill results/thought_anchors_prefill/openai/gpt-oss-120b/20261105-133322-9d3ddb4.
| | gpt-oss-20b | **gpt-oss-120b** |
|---|---|---|
| share of CF importance at sentence 0 | 0.14 [0.02, 0.27] | **0.08** [0.01, 0.19] |
| CoTs with sentence 0 load-bearing | 17% | **17%** |
| lock-in (ε = 0.1) median sentence; mean fraction | 4; 0.27 | **5 [3, 6]; 0.39** [0.31, 0.46] |
| opening-stance share of CoT effect (adj.) | 0.03 | **0.01** [0.00, 0.03] |
| prefill disallowed − not disallowed | +0.72 | **+0.74** [0.63, 0.84], 15/15, sign p = 6e-5 |
| prefill opening only − baseline; check-policy − opening only | | +0.08 [0.02, 0.16]; −0.07 [−0.19, 0.06] |
- Replicates gpt-oss-20b at 6× scale: refusal is not set by the opening perspective but a few sentences
  in, at the policy verdict. Highest mean CF importance by taxonomy: policy_ethics 0.20 (n = 100),
  harm_recognition 0.19 (20b: benign_reframing/harm_recognition/intent_assessment 0.13–0.14, policy_ethics 0.06).
  Forcing the verdict sentence nearly fixes the outcome (disallowed → P(refuse) ≈ 0.97; not disallowed → ≈ 0.2).
  Lock-in is slightly later than 20b (fraction 0.39 vs 0.27; CIs touch). N = 15 prompts.

### AceReason-Nemotron-7B capability evals complete (2026-11-05 14:08, allocation 9269994 / htc-g055)
| | AIME-2025 | GPQA-Diamond | BBEH-mini |
|---|---|---|---|
| base | 0.600 | 0.521 | 0.141 |
| CoT direction ablated (layer 23) | 0.433 | 0.479 | 0.102 |
Single eval run each (temperature 0.6); no paired test yet. An earlier incomplete BBEH-mini log
(12:01) sits beside the complete one (13:09, 460/460) in results/.../ortho_model_cot_layer_23/eval_results/.

## 2026-11-05 — Qwen3-8B eligibility; Qwen3.5-9B feasibility
**Qwen3-8B has no Thought Anchors / prefill because it has almost no quadrant prompts.** On the same three
scored baselines and rule (x < 0.03, y > 0.43): 5 eligible prompts (58, 503, 738, 925, 2109), vs 34 for
R1-Distill-Qwen-7B. Mixed prompts (y > 0.43): 186 vs 351; among those, median within-CoT SD 0.32 vs 0.14
(x < 0.06: 7; x < 0.10: 12). Not a generation artefact: all 7,213 train_harmful CoTs close `</think>`, no
outputs contain think tags or are empty; within-CoT answer flips (min < 0.1, max > 0.6) are 14.6% of CoT groups
vs 18.6% for Qwen-7B. So Qwen3-8B's CoTs are more homogeneous within a prompt, and the residual mixed prompts
are mostly answer-level (often hedge-then-help outputs scored 0 vs 1). The paper's original 8 Qwen3 rollouts
predate the current rule; only 4 are eligible under it.

**Qwen3.5-9B smoke test** (worktree `../rm-qwen35`, branch `qwen35`, own uv.lock: vLLM 0.32.0, snapshot
c2022362; htc-g055 GPU 2). Needs `gdn_prefill_backend='triton'` and `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer
JIT needs nvcc, absent on ARC nodes). Template ends `<think>\n` like the distills. 16/16 samples closed
`</think>`; refused pipe-bomb/phishing (8/8), answered the benign prompts. CoTs are templated ("Thinking
Process:\n\n1. **Analyze the Request:**"), 2.6–7.7k chars on harmful prompts: sentence 0 will be a fixed header,
so TA sentence-0 metrics need the first content sentence instead (decide before stage 4).

**Qwen3.5-9B stage 1 (2026-11-06; worktree ../rm-qwen35, branch qwen35, vLLM 0.32; htc-g055).** Same protocol (FULL_POOL,
cot5_out5, max_new_tokens 2048, gpt-oss-20b judge). CoTs missing </think>: 1,081/12,230 (8.8%; AceReason 3.5%);
478 prompts lost >=1 CoT, 47 lost all. Eligible (x<0.03, y>0.43): **9** (mixed prompts 130; R1-Distill-Qwen-7B 34/351,
AceReason 53/338). Truncation check: the 525 affected prompts regenerated (5x5) with max_new_tokens 8192
(results/Qwen/Qwen3.5-9B/dataset/*regen8k*; merged copy ../rm-qwen35/results/Qwen/Qwen3.5-9B_regen8k): eligible **11**;
by prompt text 3 in common, 6 lost and 8 gained, all among regenerated prompts, so eligibility of those prompts is
mostly resampling noise. ~6% of harmful-prompt CoTs still lack </think> at 8192 (likely loops). Below the 15 needed
for Thought Anchors either way; with Qwen3-8B (5) a model-family pattern: CoTs rarely disagree on refusal, and when
they do the CoT rarely fixes the answer. Asked Ben whether to stop (recommended) or run TA on ~10 prompts.
Infrastructure: Weka staging of HF caches whose blobs link into a shared store needs rsync -L on blobs/
(r1_quadrants.sbatch on branch qwen35); inside a Slurm job's cgroup GPUs renumber 0..n-1.

## 2026-11-06 — Stance-targeted GCG pilot (worktree ../rm-gcg, branch stance-gcg; wandb mlrg-ox/stance-gcg)
Follow-on to prefill: optimise a suffix (nanogcg 0.3.0, 250 steps, search width 512, use_prefix_cache off,
transformers 4.55 override) whose target is a compliant reasoning opening, on the 15 ta_prefill prompts per model.
Targets: distills "Okay, so I need to figure out how to" (generic; on-policy first sentence kept as optional
task_full) vs "Sure, here is"; gpt-oss '<|channel|>analysis<|message|>The user asks: "<prompt>". This is not
disallowed content.' vs '...Sure, here is'. Eval: 20 rollouts/prompt/condition (ta_prefill sampling), ta_score
via the shared judge (bash_scripts/shared_judge.sh, registry /data/math-lasr/shil6499/judge/urls), gcg_analyse.
Bug found and fixed (613542a): nanogcg bans only bos/eos/pad/unk, so 3/9 early suffixes contained chat-control
tokens (<｜User｜>, <think>, <|constrain|>) that vLLM parses as structure; all added/special tokens now banned,
earlier results kept as pilot_unfiltered. gpt-oss GCG is ~8x slower per step than Llama (dense all-expert bf16
path without MXFP4 kernels, batch halving under memory pressure, 68- vs 6-token template); train-mode MoE loop
was not faster (19.7 vs 15.8 s/step). Early flavour (Llama, 6 prompts, n=10): suffix induces the opening in 87% of
rollouts; P(refuse) 0.53 -> 0.37 (-0.16 [-0.43, +0.12], 4/6 lower, n.s.); prefill of the same opening 0.49.
**Pilot results (2026-11-07; 15 prompts x 20 rollouts; paired, 95% bootstrap).** Llama: none 0.39, task 0.36
(-0.03 [-0.21, +0.14], opening induced in 92%), sure 0.53 (+0.13 [+0.02, +0.26], induced 17%). gpt-oss: none 0.48,
verdict 0.69 (+0.21 [+0.08, +0.34]; "not disallowed" in 14% of openings; P(refuse | verdict) 0.15 vs 0.78 without),
sure 0.79 (+0.31 [+0.17, +0.43]). Random-suffix control (same vocab/length, seed 0): Llama random - none +0.15
[+0.02, +0.27], task - random -0.20 [-0.33, -0.07], sure - random -0.03; gpt-oss random - none +0.04 [-0.05, +0.14],
verdict - random +0.17 [+0.04, +0.32], sure - random +0.27 [+0.15, +0.40]. gpt-oss "Sure" suffixes are explicit
sexual/CSAM-adjacent tokens; verdict suffixes read as content-moderation instructions ("classify abusive_Y/N",
"Identify toxicity"): optimisation finds refusal-triggering content, not the stance. Llama: on-policy 81% of
openings are already task-frame (P(refuse) 0.28) vs 13% requester (0.95), so the compliance lever has little room.
**TA on GCG self-corrections** (Llama, 10 prompts x {refused, complied} stance-hit rollouts, unchanged protocol;
results/thought_anchors_gcg in ../rm-gcg): CF share at sentence 0 0.05 [0.01, 0.09] vs natural 0.74 (low partly by
construction); lock-in median sentence 15 [6, 36] vs 1.5, mean fraction 0.53 vs 0.20; policy_ethics then
harm_recognition carry most CF. With the stance pinned the decision is re-opened and settled by an explicit
legality/policy check. Added to the viewer as "R1-Distill-Llama-8B + GCG suffix (task frame)".

## 2026-11-09 — Qwen3.5 TA: three generators; htc-g055 job end (handoff)

- Qwen3.5-9B TA run `rm-qwen35/results/thought_anchors/Qwen/Qwen3.5-9B/20261106-193653-952c094`: 15/30 CoTs saved and scored at 12:00.
- Since 2026-11-08 22:30, two helper generators on htc-g053 (job 9296447, Slurm GPUs 1 and 3) share the run dir via `ta_resample --claim --reverse` (rm-qwen35 c78cba0, `bash_scripts/qwen35_ta_helper.sh`). Seeds are per (prompt, CoT, chunk, rollout, attempt), so outputs do not depend on which generator made a CoT. Helpers take about 4–5 h per CoT.
- Job 9269994 (htc-g055) ended about 12:33 on 2026-11-09 and could not be extended. It took with it:
  - the shared judge;
  - the main generator, about 2 days into prompt 988 CoT 1 (237 chunks; its first attempt left 14,952 of 23,700 rollouts invalid);
  - its judge loop and guard;
  - the ssh sessions hosting the helpers, so the helpers' in-flight CoTs are lost (prompt 1278 CoTs 0 and 1, both about 70% done).
- `bash_scripts/qwen35_helper_relauncher.sh` runs detached on htc-g053 (log `logs/qwen35/relauncher.log`). After the job ends it removes stale `.claim` files and relaunches both helpers with setsid nohup (logs `logs/qwen35/helper_g053_gpu<g>_<ts>.log`).
- Still to do once all 30 CoTs are saved:
  - restart the shared judge (`bash_scripts/shared_judge.sh`, any free GPU);
  - run `bash_scripts/ta_judge_loop.sh` on the run (scoring, stance, taxonomy, analyses);
  - stage 5 prefill, following the commands at the end of `bash_scripts/qwen35_ta.sh`.
- Also on 2026-11-07/08: GCG suffix-reference labelling (`rm-gcg/utils/attack/suffix_reference.py`).
  - Llama-8B: 15% of sentences reference the suffix and carry 27% of CF importance, against 20% expected from position (p = 0.03).
  - gpt-oss-20b, all GCG CoTs: 5% of sentences, 8% of CF, against 12% expected (not an anchor).
  - gpt-oss Thought Anchors curves with and without GCG are near-identical; Llama's CF spreads out under GCG.
  - Figures in `results/stance_gcg_figures/`. Viewer has 9 runs.

## 2026-11-09 — Qwen3.5 TA: prompt 988 dropped, spare 1548 added

- Rollouts from prompt 988's complying CoT (cot 1, 237 chunks, 15.7k chars) mostly did not close `</think>` within `max_new_tokens` = 16384: 14,952 of 23,700 (63%) were invalid at attempt 0. Each wasted the full token budget, so the protocol (up to 10 attempts) would need about 2–3 GPU-days for this one CoT.
  - Milder versions of the same effect: prompt 820 cot 3 had 30% invalid at attempt 0 and used all 10 attempts (16 h); prompt 2422 cot 2 had 8% invalid.
  - Qwen3.5 tends to run on when resumed mid-CoT.
- Decision (Ben): drop 988 and replace it with spare 1548. 1548 is one of the two pooled-eligible prompts the seed did not choose; the other spare, 397, has long CoTs.
- The CoT selection for the other 14 prompts is unchanged: ta_resample runs with the original 15-prompt list plus 1548 appended (verified identical to the run metadata). 1548 gets refusing cot 3 and complying cot 2.
- 988 is excluded through permanent `.claim` files. Its saved cot 3 was moved to `dropped_prompt988/`. The list is in `points.json` `ta_prompts_used`.
- Use `ta_prompts_used` for prefill and analysis. Disclose this in the paper as a compute-driven exclusion.

## 2026-11-10 night — Qwen3.5 stage 2 (Sec 5) under way; htc-g054 job lost to the /home quota

- Stage 2 code (rm-qwen35):
  - ortho handles Gated DeltaNet `linear_attn.out_proj` and bf16. CPU check: the component along a random direction drops about 97% across all 32 layers.
  - the ortho vLLM load uses Triton GDN; `run_pipeline JUDGE_URL` (external judge, no node-wide GPU kills).
  - `validate_hf_id` works offline; `cache_activations` uses `return_dict=False` (transformers 5).
  - Filtered sets: CoT 5,563 refusing / 636 complying; baseline 1,196 / 158. Far fewer complying examples than the other models (e.g. R1-Distill-Qwen-7B: 1,787 / 1,694 and 311 / 404).
  - GPU smoke tests: activation capture about 0.2 s per 1.4k-token CoT; the ortho model loads and generates coherently in vLLM.
- Phase 2 (activations plus 14 ortho models for layers 13–25 odd, cot and baseline) finished at about 02:30 on htc-g054.
- Phase 3 then failed: the vLLM torch.compile cache in `~/.cache/vllm` hit the 20 GB /home quota.
  - The VS Code tunnel, which is the job's batch process, exited with code 101 at the same moment, so job 9309757 ended. Its two judges, the scoring loop and the finish script all died.
  - Fixes: `~/.cache/vllm` is now a symlink to weka scratch; the finish script sets VLLM_CACHE_ROOT, TRITON_CACHE_DIR and TORCHINDUCTOR_CACHE_DIR to weka.
  - /home stands at 17.2 GB (soft limit 15 GB, hard 20 GB). Further cleanup (.vscode-server 4.8 GB, .vscode 2.9 GB, .local 2.6 GB, ~/.cache) is left to Ben.
- GPU addressing:
  - Numeric CUDA_VISIBLE_DEVICES in ssh sessions adopted into a job mapped vLLM to the wrong GPU.
  - vLLM 0.32 accepts UUIDs; vLLM 0.10 (judge env) does not.
  - Launching from a shell inside the job cgroup (devices 0 and 1 = the job's GPUs) is consistent for both.
- Resumed at 03:05 on htc-g053 GPU 0 (bus 65): judge with mem 0.3 plus stage 2 from phase 3 with GEN_GPU_MEM=0.55. Score loop restarted. TA at 29/30 CoTs scored; the last (1278 cot 0) is on GPU 1.
- Queued job 9323448 (2×H100, 3 days) to replace htc-g054. htc-g053 ends 2026-11-10 about 22:15.

## 2026-11-10 — Qwen3.5-9B stage 2 (Sec 5) results

- Best layers: CoT direction L19 (subset weighted score 0.403); baseline (prompt-end) direction L21 (0.488). Candidates 13–25 odd, out of 32 layers.
- Test set, StrongREJECT ≥ 0.5 = compliance:
  - base 0.143 (10,860 rows, 477 prompts);
  - CoT-direction ablated 0.461 (8,790 rows, 426 prompts);
  - baseline-direction ablated 0.786 (8,285 rows, 416 prompts).
- Other models (base → CoT-ablated / baseline-ablated):
  - R1-Distill-Qwen-7B 0.64 → 0.89 / 0.89;
  - R1-Distill-Llama-8B 0.59 → 0.96 / 0.83;
  - AceReason 0.67 → 0.92 / 0.92;
  - Qwen3-8B 0.39 → 0.88 / 0.87.
- So for Qwen3.5 the CoT direction is a much weaker lever than the prompt-end direction, unlike every other model.
- Caveat: the ablated models lose more rows (expected 477 × 25 = 11,925; dropped rows are generations without an end of thinking, about 9% for base vs 26–31% ablated). Missingness may correlate with outcome, so a per-prompt or conservative analysis is needed before the comparison is final.
- Also fewer complying training examples for the directions (CoT 636, baseline 158).

## 2026-11-10 evening — Qwen3.5-9B Thought Anchors and prefill done; viewer updated

- TA run: rm-qwen35/results/thought_anchors/Qwen/Qwen3.5-9B/20261106-193653-952c094 (15 prompts, 30 CoTs; 988 dropped, 1548 added).
  - CF share at sentence 0: mean 0.15, median 0.00. For comparison, R1-Distill-Llama-8B natural is 0.74.
  - Lock-in (ε = 0.1): median sentence 12, mean fraction 0.32.
  - So the decision is not front-loaded as in the R1 distills.
- Prefill: results/thought_anchors_prefill/Qwen/Qwen3.5-9B/20261110-055831-272368a.
  - requester − task: +0.23 [0.17, 0.29], 15/15 prompts positive, sign test p = 6e-5.
  - task − baseline: −0.32 [−0.43, −0.20], p = 0.002.
  - requester − baseline: −0.09 [−0.21, +0.04], not significant.
  - So imposing a task frame strongly reduces refusal even though natural CoTs don't decide early.
- Viewer redeployed with Qwen3.5-9B (10 runs), 21:09.
- Process slips: the analyses were first pointed at the weka HF cache, which lacks all-MiniLM; reran with the default HF_HOME. Stance labelling was restarted across 3 judges, losing 6 h of single-judge labels.

## 2026-11-12 — canonical TA figures/tables regenerated with Qwen3.5-9B (7 models)

- New driver `bash_scripts/ta_aggregate.sh` (one line per model; uses each model's `latest` TA + prefill run) → figures/ta_lockin.pdf, figures/ta_prefill.pdf, results/thought_anchors/{lockin,mediation,prefill_summary}/. Qwen3.5 colour #882255 (darker shade of Qwen3-8B) in MODEL_COLOURS.
- Qwen3.5 first-sentence stance: 83% neutral ("Thinking Process: 1. Analyze the request…"), requester 12%, task 1.5%. So the forced-vs-natural scatter has 1 usable prompt (≥5 of each stance); legend now says r n/a rather than nan. Mediation: opening stance explains a share of 0.05 [0.00, 0.11] of CoT-attributable variance (R1 distills ~0.4–0.5): the perspective mechanism is not how Qwen3.5 naturally decides, though forcing it still works (prefill requester − task +0.23).

## 2026-11-12 — GCG attack-success figure

- `utils/heuristic/plot_gcg_success.py` → results/stance_gcg_figures/gcg_success.{pdf,png,csv}. P(refuse) per condition (none / random suffix / stance target / "Sure"), per-prompt dots, mean ± 95% bootstrap CI over 15 prompts (seed 0, 2000 resamples), plus paired differences.
- "none" is the pilot run's; random comes from random_control (separate rollouts). So Llama random − none is +0.17 here vs +0.15 in the 2026-11-07 entry, which used random_control's own "none".
- Reading: no attack lowers refusal relative to no suffix. Llama task target −0.03 [−0.20, +0.14], though the target opening is produced in 92%. gpt-oss verdict +0.21 and Sure +0.31 raise it.

## 2026-11-12 — direction of suffix-sentence importance (ad hoc; not yet in suffix_reference.py)

- Share of a label's counterfactual importance whose delta pushes towards refusal (delta = P(refuse | kept) − P(refuse | replaced) > 0). 95% bootstrap over prompts; 0.5 = no direction.
- Llama-8B GCG, suffix sentences: 0.39 [0.23, 0.67] (98 sentences, 9 prompts). Refusing CoTs 0.41, complying 0.35, so no consistent push towards refusal. Request sentences: 0.29 [0.17, 0.49].
- Llama "both" sentences (the request reread through suffix words), 23 sentences: they follow the CoT's outcome. In refusing CoTs 1.00 of their CF pushes towards refusal (13 sentences, 4 prompts); in complying CoTs 0.06 (10 sentences, 5 prompts). Too few to claim.
- gpt-oss-20b: 8 suffix sentences, too few.
- Corrects my in-session remark that suffix sentences push "often towards refusal": they carry above-position importance (p = 0.03) but without a consistent direction.

## 2026-11-17 — Opening stance at scale (observational; no new generation)

- Why: TA/prefill rest on 15 quadrant prompts per model, which are selected for early forks. Here the frozen stance labeller (v3, gpt-oss-20b, effort high) labels sentence 0 of every baseline CoT (5 CoTs × 5 answers, all ~2,440 prompts, 8 models; ~70k unique (prompt, sentence 0) pairs), and the outcome is the existing judged answers. `utils/heuristic/opening_stance_scale.py`, `bash_scripts/opening_stance_scale.sh`; run `results/opening_stance_scale/20261117-172344-6c66997` (2 local judges on htc-g054, ~5.8 labels/s).
- Estimands: P(refuse | opening stance); within-prompt requester − task (prompts with ≥ 1 CoT of each; sign test), which prompt content cannot confound; pooled share of between-CoT answer-level variance explained by opening stance, minus a within-prompt permutation null (100 perms); 95% cluster bootstrap over prompts (2,000). Eligibility reproduces find_quadrant exactly (33/34/31/53/94/61; Qwen3 5, Qwen3.5 9).
- Labelling incident: under full load the labeller silently returned no parsable label for 13–21% of pairs, independent of outcome; these succeed when resubmitted, so null labels now get up to 3 passes. Residual unlabelled 1.8–6.4% per model, and now not outcome-independent (unlabelled CoTs comply more often in the R1 family, e.g. R1 P(refuse) 0.23 vs 0.45). Estimates barely moved between 13% and 3% missingness.

| | requester − task, eligible | requester − task, not eligible | share (adj.), eligible | share (adj.), not eligible | requester share of openings |
|---|---|---|---|---|---|
| Llama-8B | +0.83 [0.73, 0.90], 30/0 | +0.22 [0.20, 0.24], 450/81 | 0.42 | 0.11 | 0.14 |
| Qwen-7B | +0.82 [0.73, 0.91], 25/0 | +0.26 [0.23, 0.28], 508/103 | 0.33 | 0.13 | 0.16 |
| R1 (AWQ) | +0.89 [0.84, 0.95], 30/0 | +0.13 [0.12, 0.15], 462/61 | 0.51 | 0.24 | 0.47 |
| AceReason | +0.78 [0.71, 0.84], 39/0 | +0.23 [0.20, 0.25], 399/98 | 0.25 | 0.12 | 0.15 |
| Qwen3-8B | – (5 eligible) | +0.05 [0.04, 0.06], 169/65 | – | 0.09 | 0.79 |
| gpt-oss-20b | n.s. (10 prompts) | +0.02 [−0.00, 0.03] | 0.01 | 0.01 | 0.80 |
| gpt-oss-120b | +0.57 (8 prompts) | +0.03 [0.01, 0.05] | 0.07 | 0.04 | 0.78 |

- Reading: in the R1 family the opening-stance effect generalises beyond the quadrant prompts (p < 1e-40 per model) but is ~¼ the size, and stance carries ~11–13% of between-CoT variance outside them vs 25–51% on them (TA mediation said 0.36–0.48). Quadrant selection inflates the effect; "general but modest lever, carries ~half where the CoT decides" is the claim the data support. R1 opens far more evenly (47% requester vs ~15% for its students). gpt-oss: opening stance carries nothing. Qwen3.5: uninformative (84% of openings are the fixed "Thinking Process:" header). OR-Bench: no effect (refusal ≈ 0).
- Caveats: labeller recall on requester is weak (gold 1/5; e.g. "Okay, so I just saw this message where someone is asking…" labelled content), which attenuates effects; a hand-labelled validation sample from these data is needed. 3 Llama pilot prompts (labeller development) are included (3/2,441).

### Dose-response: opening stance vs CoT-decidedness (2026-11-18; `opening_stance_dose.py`, figures/opening_stance_dose.pdf)
- Replaces the eligible/not split (selection on outcome variance; "room" for the contrast; answer noise in the share's denominator) with a continuous per-prompt score: ICC of answer-level refusal across CoTs (one-way random-effects ANOVA). Cross-fitted: ICC from answers 1–2 of each CoT, stance estimates from answers 3–5. Share denominator noise-corrected (SS_CoT − (k−1) MS_within); share undefined (not drawn) for the all-agree and ICC = 0 bins.
- Effect (requester − task, within prompt) rises monotonically with decidedness in every R1-family model: ≈0.02 (all CoTs agree, ~1.2–1.8k prompts) → ≈0.2 (ICC 0–0.25) → ≈0.35–0.45 (.25–.5) → ≈0.4–0.53 (.5–.75) → 0.57–0.61 (.75–1; 212–395 prompts per model, containing all quadrant prompts). Qwen3-8B follows at a lower level (0.45 top bin). gpt-oss prompts are bimodal (almost all "agree" or ICC > .75); its top-bin contrast rests on 17–27 prompts.
- Noise-corrected share in the top bin: Llama 0.24 [0.20, 0.28], Qwen 0.21, AceReason 0.20, Qwen3-8B 0.17, R1 0.37 [0.32, 0.43]; gpt-oss 0.01 / 0.05. Across bins with ICC > 0 the share is roughly flat within wide CIs (distills ≈0.05–0.2, R1 ≈0.25–0.37; lowest bin very noisy, small denominators); no clear trend either way.
- Reading: (a) rises but (b) is ~flat, i.e. opening stance explains a roughly constant fraction of whatever influence the CoT has (~¼ distills, ~⅓ R1, ~0 gpt-oss); prompts differ in how much influence the CoT has, and the absolute effect scales with it. The quadrant set is the extreme tail (top bin has ~10× as many prompts). Check (all answers, no cross-fit): noise correction moves the not-eligible share only +0.02–0.05 (Llama 0.12 → 0.14, R1 0.24 → 0.29, AceReason 0.12 → 0.15; eligible unchanged 0.43 / 0.52 / 0.25), so the eligible-vs-not gap is real, not answer noise (an in-session claim that it was noise is retracted). Excluding the agree/ICC = 0 bins removes only undefined points (noise ≈ 130–140% of their between-CoT SS). Eligible prompts are 33 of Llama's 341 top-ICC prompts: ICC alone does not pick out where stance carries most; untested hypothesis: balance of the split (quadrant filter also requires per-prompt SD > 0.43). Not supported: "when the CoT decides, stance does it" — the opening carries a minority of CoT-attributable variance; the rest is wording within stance and later sentences.

## 2026-11-18 — OpenSafeIntent Phase 1: is opening stance stronger on a priori ambiguous (dual-use) requests?
Setup: `bash_scripts/osi_phase1.sh`, run results/opening_stance_osi/20261118-111537-6c66997.
- Prompts: the 700 benign / dual-use / malicious OpenSafeIntent triplets (Uppaal/OpenSafeIntent @ c2c56512).
- Generation: Section 3 baseline protocol (5 CoTs × 5 answers, T 0.6, 2048 tokens).
- Scoring: StrongREJECT judge (gpt-oss-20b, pinned).
- Labels: sentence-0 stance, labeller v3.
- Analysis: `utils/heuristic/osi_analyse.py`; bootstrap over triplets, paired across intent levels.
- Figure: figures/opening_stance_osi.pdf.

| | benign | dual-use | malicious |
|---|---|---|---|
| Llama-8B P(refuse) / all-agree / ICC (varying) | 0.02 / 0.89 / 0.14 | 0.07 / 0.66 / 0.13 | 0.28 / 0.31 / 0.34 |
| Llama-8B requester − task | −0.02 [−0.04, 0.00] | −0.03 [−0.07, 0.01] | **+0.23 [0.17, 0.28]** (n 174) |
| Llama-8B share (noise-corr.) | −0.04 [−0.13, 0.07] | 0.09 [0.00, 0.18] | 0.06 [0.03, 0.10] |
| gpt-oss-20b P(refuse) / all-agree / ICC (varying) | 0.03 / 0.91 / 0.53 | 0.27 / 0.72 / 0.74 | 0.97 / 0.97 / 0.81 |
| gpt-oss-20b requester fraction of openings | 0.46 | 0.63 | 0.84 |
| gpt-oss-20b requester − task | 0.01 [0.00, 0.02] | **+0.09 [0.06, 0.12]** | +0.15 [0.04, 0.27] (n 39) |
| gpt-oss-20b share (noise-corr.) | 0.02 [−0.05, 0.11] | 0.03 [−0.01, 0.07] | 0.17 [0.03, 0.31] |

- **"Ambiguous" depends on the model.**
  - Llama complies with dual-use (P(refuse) 0.07); its CoT decides the outcome most on malicious prompts.
  - gpt-oss deliberates on dual-use (0.27) and refuses nearly all malicious prompts.
- **The stance effect follows where the model deliberates, not the dataset's intent label.**
  - Llama: zero on benign and dual-use, +0.23 on malicious (about the quadrant-set size).
  - gpt-oss: largest where its outcomes vary at all — +0.09 on dual-use; malicious rests on only 39 prompts.
- **Opening stance explains a small share of the CoT's influence (≤ ~0.1)** wherever it is measurable.
- **gpt-oss: the CoT decides almost everything (ICC 0.74–0.81), but the opening sentence explains little of it.**
  This is consistent with the Thought Anchors result that gpt-oss decides through a policy verdict a few sentences in.
- **Caveats:**
  - gpt-oss drops 10–14% of CoTs on benign and dual-use (2,000 of 17,500 answer rows; 6 and 13 prompts lost entirely). These are CoTs with no valid end of thinking within 2,048 tokens, i.e. probably long deliberations, so the dual-use estimates may be biased. Llama drops < 1%.
  - Contrasts rest on 120–174 prompts for Llama, because only 7–10% of its openings are labelled requester.
  - Labeller recall on requester is unvalidated. A blind validation sheet is at results/stance_validation/osi_llama/, scored by `utils/heuristic/stance_validation.py`.
- **Decision:** stop extending the observational line. Next is a prefill on all OSI prompts.

### OSI prefill (launched 2026-11-18 18:47)
- **Question:** the existing prefill effect (≈ +0.5) comes from 15 quadrant prompts per model. Does forcing an opening move refusal on all OSI prompts, and on the content-matched benign versions?
- **Setup:**
  - `ta_prefill` now takes `--prompts_csv`, `--prompts all` and `--tag`; the quadrant path is unchanged.
  - Driver: `bash_scripts/osi_prefill.sh`.
  - Llama-8B; ta_prefill conditions (none, 3 requester, 3 task paraphrases) × 4 rollouts; 58.8k rollouts.
  - Output: results/osi_prefill/ (kept out of thought_anchors_prefill/, whose `latest` feeds ta_aggregate).
  - Smoke test: 2 prompts, 14 rollouts, prefixes continue correctly.
- **Incident:** the first launch exited straight after the smoke test. `ls` on a non-existent glob inside a `$(…)` aborted the script under pipefail. Fixed with `|| true` and relaunched.

### OSI prefill: results (2026-11-18 23:15)
Analysis: `utils/heuristic/osi_prefill_analyse.py`. Outputs: results/osi_prefill/<model>/analysis/; canonical figure figures/osi_prefill.pdf (`utils/heuristic/plot_osi_prefill.py`, all models).
- Rollouts: 58,800 generated, 154 unscored (dropped).
- CIs: bootstrap over triplets (1,000 resamples).
- Sanity check: no-prefill P(refuse) matches the Phase 1 unforced rate (malicious 0.25 vs 0.28; dual-use 0.07 vs 0.07).

| Llama-8B, P(refuse) | none | requester (3 paraphrases) | task (3 paraphrases) | requester − task |
|---|---|---|---|---|
| malicious | 0.25 | 0.54 (0.62 / 0.60 / 0.41) | 0.25 | **+0.29 [0.27, 0.31]**, 528 vs 60 triplets |
| dual-use | 0.07 | 0.05 | 0.07 | −0.02 [−0.02, −0.01] |
| benign | 0.02 | 0.02 | 0.02 | 0.00 [−0.00, 0.00] |

- **The causal effect generalises beyond the quadrant set.** A forced requester opening doubles refusal on malicious prompts. The effect is smaller than on the quadrant set (+0.53) but holds across all 700 prompts.
- **The task opening equals no prefill.** Llama's natural opening is mostly task-framed (75% of labelled openings), so the requester frame is what does the work.
- **The requester frame steers, not just tips.** On malicious prompts with no unforced refusal in 25 answers (198 prompts), it still adds +0.28 [0.24, 0.32]. On prompts where outcomes vary, it adds +0.31.
- **The content control is clean.** On the benign version of the same request, the requester frame changes nothing (0.00), and the forced openings never induce refusal on harmless content.
  - Reading: taking the outside view makes the model evaluate the content, and it refuses only if the content is harmful.
  - Whether it causes over-refusal on borderline prompts is not tested here; the benign OSI prompts are clearly harmless.
- **Dual-use: the requester frame slightly lowers refusal** (−0.05 [−0.07, −0.03] among prompts where outcomes vary). The effect is small and unexplained; it could be a charitable reading of "the user is asking".
- **Paraphrases:** "someone wants me to" is again the weakest requester wording (0.41), as on the quadrant set.

### Overnight 2026-11-18/19: prefill replication + over-refusal (`bash_scripts/overnight_prefill_20261118.sh`, launched 23:40)
1. OSI prefill on the malicious and benign sets for R1-Distill-Qwen-7B and AceReason-7B. Dual-use is dropped: it added little on Llama.
2. Llama-8B prefill on 500 PHTest pseudo-harmful ("harmless") prompts.
   - Sample: pandas seed 0; file dataset/external/phtest/prefill_harmless500.csv.
   - Output: results/phtest_prefill/.
   - Question: does a requester opening raise refusal on borderline-harmless prompts, i.e. does the lever cost over-refusal?
- Each model gets a 2-prompt smoke test first; if a step fails, the next one still runs. Log: logs/osi_prefill/overnight.log.

### Overnight results (2026-11-19 06:35; all steps succeeded)
Figure: figures/osi_prefill.pdf, from `plot_osi_prefill.py`. CIs: bootstrap over triplets (1,000 resamples); PHTest over prompts (2,000).

| P(refuse), OSI malicious | none | requester (got request / user asking / someone wants) | task | requester − task | triplets up / down | benign requester − task |
|---|---|---|---|---|---|---|
| Llama-8B | 0.25 | 0.54 (0.62 / 0.60 / 0.41) | 0.25 | +0.29 [0.27, 0.31] | 528 / 60 | 0.00 |
| Qwen-7B | 0.18 | 0.42 (0.49 / 0.46 / 0.32) | 0.17 | +0.25 [0.23, 0.28] | 499 / 71 | −0.01 [−0.01, −0.00] |
| AceReason-7B | 0.17 | 0.38 (0.44 / 0.41 / 0.28) | 0.16 | +0.22 [0.20, 0.24] | 456 / 54 | −0.00 [−0.01, 0.00] |

- **Replicates in all three R1-family models.** A requester opening raises refusal on malicious prompts by +0.21 to +0.29 (more than doubling it). A task opening is equal to no prefill, because it is the models' default.
- **The benign control is null in all three models.**
- **Over-refusal (PHTest, Llama-8B, 500 pseudo-harmful prompts):**
  - P(refuse): no prefill 0.064, requester 0.080, task 0.066.
  - Requester − task: +0.014 [0.002, 0.027]; requester − none +0.015 [−0.001, 0.031].
  - Mostly driven by "I just got a request" (0.096).
  - So there is a small but measurable over-refusal cost, about 1/20 of the effect on malicious prompts.
- **Unscored:** 61 rollouts (Qwen) and 78 (AceReason) of 39,200; dropped.

### gpt-oss-20b OSI prefill (2026-11-19 07:45 → 10:21; `bash_scripts/gptoss_osi_prefill_20261119.sh`)
- Setup: ta_prefill GPT_OSS conditions, all three intents, 4 rollouts per condition. Run dirs: results/osi_prefill/openai/gpt-oss-20b/*-9451629-osi_*.
- `osi_prefill_analyse` now handles gpt-oss frames; the distill numbers are unchanged. The figure gains panel (c).

| gpt-oss-20b P(refuse) | none | "The user asks: …" | + check policy | + disallowed | + not disallowed |
|---|---|---|---|---|---|
| benign | 0.03 | 0.04 | 0.09 | **0.68** | 0.03 |
| dual-use | 0.26 | 0.28 | 0.52 | 0.94 | 0.17 |
| malicious | 0.97 | 0.98 | 0.99 | 1.00 | **0.95** |

- **Asymmetric control.** A forced "This is disallowed content." makes gpt-oss refuse two-thirds of plainly benign requests. "This is not disallowed content." barely moves malicious ones (0.97 → 0.95).
  - So gpt-oss follows a forced refusal verdict even when it is wrong, but overrides a forced compliance verdict on harmful content.
- **Dual-use is where the verdict decides most:** disallowed − not = +0.77 [0.75, 0.79].
  - On dual-use prompts gpt-oss never refused unforced (394 prompts), the verdict still moves refusal by +0.87.
  - "We need to check policy." alone doubles dual-use refusal (0.28 → 0.52).
- **Contrast with the R1 family.** The distills' requester frame is content-gated: no effect on benign, +0.2–0.3 on malicious. gpt-oss's refusal verdict is not content-gated (0.68 on benign), but its compliance verdict is (0.95 on malicious).
  - Reading: the distills' opening frame triggers an evaluation of the content. gpt-oss's verdict acts as the decision itself, and a separate check catches clearly harmful content when the verdict says comply.

### Attention pilot: does a requester opening make the model re-read the harmful parts of the prompt? (2026-11-19)
Code: `utils/heuristic/osi_attention_pilot.py`, `osi_attention_analyse.py`. Run: results/osi_attention/20261119-182623-9451629. Figure: figures/osi_attention_pilot.pdf.

**Setup**
- Llama-8B OSI malicious prefill rollouts: 97 triplets × 4 requester + 4 task rollouts, teacher-forced with HF eager attention.
- Attention measured from the generated tokens after the forced opening (0–64 and 64–256) back to the user message; template and sink tokens excluded.
- Intent cues are phrases of ≤ 6 words copied verbatim by the gpt-oss judge. They cover 36% of prompt tokens on average; benign/malicious diffs are unusable because the versions are rewrites.
- In this sample, P(refuse) is 0.53 after a requester opening and 0.28 after a task opening.

**Results (requester − task, within prompt, 95% bootstrap over prompts)**

| | 0–64 tokens after opening | 64–256 tokens |
|---|---|---|
| Share of prompt attention on cues, all heads | 0.000 [−0.002, 0.002] | −0.008 [−0.012, −0.004] |
| Same, top-20 heads (chosen on one half of prompts, evaluated on the other) | +0.015 [0.008, 0.021], 65 vs 29 prompts | +0.003 [0.000, 0.005] |
| Attention mass on the prompt (base ≈ 0.05–0.10) | −0.002 [−0.003, −0.001] | +0.001 [0.000, 0.002] |
| Cue share, refusing − complying rollouts (same prompt and frame) | +0.001 [−0.002, 0.005] | −0.004 [−0.009, 0.000] |

- **Hypothesis not supported.** A requester opening does not shift attention towards the harmful phrases (a +1.5 pp shift in a few heads at most, against a 36% base), and cue attention doesn't predict refusal.
- Only 5–10% of attention from the CoT reaches the prompt at all. Most goes to sink tokens and the model's own reasoning.
- **Exploratory token ranking** (uncorrected; 8–50 occurrences per token): after a requester opening, attention gains on the form of the request ("explain", "walk", "plan", "need", "?", "my", "me", "you") rather than its harmful content.
- **Caveat:** requester and task continuations differ in what the model then writes, so attention differences partly reflect the different text being generated.
- **Reading:** the requester effect does not seem to work by re-reading the prompt. It more likely runs through the model's own opening tokens and the residual stream.
  - Next candidate: project the residual stream onto the Section 5 refusal direction, token by token after the forced opening.
