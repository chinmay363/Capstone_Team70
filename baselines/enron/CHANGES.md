# Baseline RAG improvements — what changed and why

## Phase 20 baseline reproducibility checkpoint (2026-08-25)

The baseline retrieval and generation path was deliberately preserved as a
plaintext, non-private control. Phase 20 adds only packaging, reproducibility,
evaluation, and validation infrastructure: environment-overridable baseline
artifact paths; manifests for new normalized/index artifacts; explicit
overwrite protection; structured metrics; and read-only analysis of existing
run files. `tests/test_baseline_rag.py` enforces that baseline modules do not
import `hp_rag`.

The historical `latency_clean.json` run was analyzed without modifying it:
its 100 dev records yield Recall@5 0.84, Precision@5 0.168, MRR 0.6582,
NDCG@5 0.7041, threshold accuracy 0.73, and mean/p95 latency 2.4923/3.6687s.
These are validated legacy results, not a newly generated experiment.

The canonical `qwen2.5:7b-instruct` model was unavailable. An explicit
available-model smoke (`llama3.1:latest`) reached local Ollama but received a
capacity error (4.8 GiB required; 896.3 MiB available). No alternate result
was saved, and no baseline number changed.

Three fixes, sequenced by what you asked for: latency, retrieval/accuracy
(reranking), scoring robustness. Every claim below is either (a) verified
against `locked_final.json`, which you already have, or (b) explicitly
flagged as unvalidated because it needs Ollama/GPU/the real index, which
this sandbox doesn't have. Nothing here was run against a live pipeline —
only against your existing results file and pure-Python logic.

## 1. Scoring fix — validated against `locked_final.json`

**File:** `scoring.py` (+ new knobs in `config.py`)

`calibrate_f1_threshold.py` (new file) swept the F1 correctness threshold
from 0.1–0.9 against the `judge_correct_llm` field already in
`locked_final.json`. Result: 0.5 was already close to optimal (0.78 best
vs 0.77 at 0.5 — within noise on n=100), so threshold tuning alone wasn't
the fix.

The real finding, from the 22 disagreement cases the sweep printed:
several `judge_correct_llm=True` answers scored F1 as low as 0.09–0.19
because the model wrapped a short, correct gold answer ("Bart Clark.",
"December 17.", "AB 39x.") in a full sentence. Gold-token recall on these
was 1.00 — every fact requested was present — but F1's precision term
(diluted by the wrapping words) crushed the harmonic mean.

**Fix:** `scoring.is_correct()` now has a third branch: if the gold answer
is short (≤6 tokens, configurable via `config.SHORT_GOLD_MAX_TOKENS`) and
every gold token appears in the prediction (recall ≥0.9, configurable),
it's marked correct regardless of precision. Verified this doesn't
over-correct: re-running against `locked_final.json`, agreement with the
LLM judge went 0.77→0.78, reported accuracy 0.67→0.70, with only 1
case flipping the wrong direction out of 100. Run
`calibrate_f1_threshold.py` again on your next `--use_llm_judge` result
file to see if the pattern holds at larger n.

## 2. Latency — NOT yet validated, needs your hardware

**Files:** `generator.py`, `config.py`

`locked_final.json`: 100/100 queries exceeded the 5s budget. Generation
averaged 5.85s of 6.49s total; retrieval was ~0.6s. Generation is the
bottleneck, not retrieval, HE, or DP overhead — worth remembering when
you eventually add HE (Layer 3), since it means the 5s budget is already
gone before HE's cost is even added.

Two things were previously uncapped and now aren't:

- **Output length** (`config.GEN_NUM_PREDICT = 128`): the prompt already
  asks for "a single, concise sentence," but nothing stopped the model
  from running past that — likely why p95 (7.98s) pulled so far above the
  mean (6.49s).
- **Per-document context length** (`config.GEN_MAX_CHARS_PER_DOC = 3000`):
  `preprocess.py` deliberately keeps full email text including quoted
  reply chains (correct — headers carry gold answers per its own
  docstring). But those reply chains add prompt tokens with no benefit
  for short factual QA. Only the generation prompt is truncated —
  reranking (below) still scores full text.
- Also pinned `config.GEN_NUM_CTX = 4096` explicitly, since an unset
  context window means Ollama's default could silently truncate a long
  context instead of erroring.

**These are starting values, not tuned ones.** Rerun
`evaluate.py --run_name latency_v2` and compare against `locked_final`
with `compare_runs.py locked_final latency_v2` — if `latency_mean_s` and
`queries_over_budget` don't move much, the bottleneck may be model choice
or hardware (CPU vs GPU inference) rather than prompt/output size, and
the next lever is `--llm_model` (you already have this override) or
confirming Ollama is actually using your GPU.

### RESULTS (measured on your hardware, `scoring_v2.json`, n=100)

`GEN_NUM_PREDICT`/`GEN_NUM_CTX` **are** being honored — this part of the
hypothesis that they'd be silently dropped is refuted. Answer length
dropped from mean 28.0 words (max 265) to mean 21.7 words (max 91), and
the *tail* of generation latency improved as designed: p99 9.31s→8.02s,
max 10.65s→8.05s. The cap is doing its job of killing runaway
generations.

But `latency_mean_s` still got worse (6.4856s→7.0517s), because two
things moved against it that the cap doesn't control:

- generation p50 rose slightly (5.73s→6.21s) despite shorter output —
  the correlation between answer length and generation_s within
  `scoring_v2` is only 0.64, so length isn't the whole story on the
  typical case, only the worst case.
- `retrieval_s` — a code path `scoring.py`/`generator.py` changes never
  touch — got noisier: mean 0.631s→0.798s, p90 0.837s→1.194s, and
  queries with retrieval_s > 1.0s went from 5/100 to 18/100. Since
  nothing in this change set touches retrieval, this is almost
  certainly **run-to-run system variance** (background load, thermal
  throttling, disk/embedding-model contention with Ollama) rather than
  a consequence of the latency fix.

**Conclusion:** the output cap works as intended (kills the worst-case
tail) but isn't the dominant lever on mean latency, and the two runs
aren't a clean A/B because retrieval — which nothing here changed —
moved too. Before tuning further: run `locked_final`'s exact config
again (a fresh `locked_final_v2`, no code changes) back-to-back with
`scoring_v2` to get a real noise floor. If retrieval_s is still noisy
there, it confirms system variance rather than a regression, and the
generation p50 increase is the only real open question left, worth
chasing separately with `nvidia-smi`/`ollama ps` during a run to confirm
GPU usage and that the model isn't being reloaded per call.

## 3. Retrieval — optional cross-encoder rerank, NOT yet validated

**Files:** `reranker.py` (new), `retriever.py`, `config.py`, `evaluate.py`

Your own `config.py` comments already diagnosed the real accuracy
bottleneck twice: widening `FETCH_K_PER_BACKEND` (20→40) hurt recall
(0.83→0.80), and weighting BM25 higher hurt end-to-end accuracy
(0.67→0.58) despite barely moving recall. Both times: more candidates
means more same-entity-wrong-email noise, and that noise confuses the
generator even when the gold email is still in context.

A cross-encoder reranker scores `(query, doc)` jointly, unlike the
bi-encoder/BM25 scores used for the initial fused ranking (which score
query and doc independently) — it's specifically better suited to telling
"mentions the same names" apart from "actually answers this."

**Design:** off by default (`config.USE_RERANKER = False`) so your
existing `baseline` run tag stays reproducible and comparable to what
you've already reported. Turn it on with `--use_reranker` and a new
`--run_name` (e.g. `hybrid_rerank`) to A/B it:

```bash
python evaluate.py --split dev --n 100 --run_name hybrid_rerank --use_reranker --use_llm_judge
python compare_runs.py baseline hybrid_rerank
```

No new dependency — `CrossEncoder` ships inside `sentence-transformers`,
already in `requirements.txt`.

**Design note on ordering:** rerank happens *after* `is_deleted` filtering
and *after* the (currently no-op) `filter_access` ABE hook, so once ABE is
real, you never spend a cross-encoder call scoring a document the
requester isn't authorized to see anyway.

### RESULTS (measured on your hardware, `hybrid_rerank.json`, n=100)

`retrieval_recall_at_k` dropped 0.84→0.81 (locked_final/scoring_v2 →
hybrid_rerank) and LLM-judge accuracy dropped 0.74→0.69. Traced this to
the individual query level rather than trusting the aggregate:

- Only **6 of 100** queries actually flipped recall True→False; **3**
  flipped the other way (False→True). Net: -3, exactly matching the
  0.84→0.81 aggregate change — so there's no hidden larger effect being
  masked, this is the whole story.
- Ran McNemar's exact test on those 9 discordant pairs (b=6, c=3):
  **p=0.508**. Not statistically distinguishable from noise at n=100.
  Same test on the accuracy flips (b=6, c=5): **p=1.000**. Also noise.
- Checked whether the same "intruder" document (one that displaced the
  correct one) kept reappearing across the 6 recall losses — it didn't;
  each of the 6 lost a *different* gold doc to a *different* intruder,
  with no repeats. This refutes the version of the truncation hypothesis
  where the cross-encoder systematically favors some generic/templated
  email regardless of query — if that were happening, the same intruder
  doc would show up repeatedly.
- Couldn't test the original 512-token-truncation-on-long-emails
  hypothesis directly (this sandbox has no index/email text, only the
  results JSON — `retrieved_doc_ids` and `answer`, not raw email text).
  Given the McNemar result, it's more likely there simply isn't a real
  effect to explain at n=100 than that truncation is silently causing
  harm — but it's still worth confirming on your machine by checking
  `CrossEncoder(...).max_length` against the length of the 6 specific
  gold emails that got demoted (their doc_ids are in
  `hybrid_rerank.json`, cross-referenced against `locked_final.json`
  for which ones flipped).
- One real, separate finding: `avg_cross_user_leakage_per_query` also
  moved (2.35→2.15 overall), but on just the 6 flip cases specifically,
  cross-user hits went *up* by 1.17 on average, not down. With n=6 this
  isn't strong evidence of anything either way — flagging it so it isn't
  mistaken for the reranker improving privacy, which it isn't designed
  to do (`filter_access` is still a no-op).

**Conclusion:** at n=100, this run doesn't show a real recall or
accuracy cost from reranking — the apparent regression is within
sampling noise. Re-run at n≥300 (or repeat n=100 with a different seed)
before deciding whether to keep `USE_RERANKER` on or off; right now
there isn't enough signal either way.

## What to run, in order (updated after diagnosing `scoring_v2`/`hybrid_rerank`)

Superseded the original 3-command plan below — it interleaved
`--use_llm_judge` into every run, which section 4 shows confounds
latency. New order:

```bash
# 1. Noise floor + clean latency number, judge model never touches the GPU:
python evaluate.py --split dev --n 100 --run_name latency_clean
python judge_offline.py --results results/latency_clean.json
python compare_runs.py scoring_v2 latency_clean   # isolates the GPU-contention effect

# 2. Reranker A/B with real statistical power (independent sample, not the
#    same 100 questions locked_final/scoring_v2/hybrid_rerank all used):
python evaluate.py --split dev --n 100 --seed 7 --run_name baseline_s7
python judge_offline.py --results results/baseline_s7.json
python evaluate.py --split dev --n 100 --seed 7 --use_reranker --run_name hybrid_rerank_s7
python judge_offline.py --results results/hybrid_rerank_s7.json
python compare_runs.py baseline_s7 hybrid_rerank_s7
```

Record whatever you find (even "didn't help") in EXPERIMENTS.md per your
own documentation rules — a negative result on `GEN_NUM_PREDICT=128` or
`RERANK_CANDIDATE_POOL=15` is still useful information for the next
person continuing this.

## 4. Root-caused the latency noise — GPU contention between generator and judge

**File:** `judge_offline.py` (new)

Checked `ollama ps` / `nvidia-smi` directly on the target machine
(2026-08-19). `gemma2:9b` alone reports a **27%/73% CPU/GPU split** — it
doesn't fully fit on the GPU by itself. The card has 8151MiB total VRAM
with ~5.9GB already claimed by the desktop/browser/IDE before Ollama
starts, leaving very little room for a 9B model, let alone two.

Every `--use_llm_judge` run so far (`locked_final`, `scoring_v2`,
`hybrid_rerank`) calls the generator (`config.LLM_MODEL`) and the judge
(`gemma2:9b`) inside the **same per-query loop** — generate, then
immediately judge, every iteration. Neither model fits in VRAM
alongside the other, so Ollama almost certainly evicts and reloads one
of them on most queries. A multi-GB model reload costs multiple
seconds — this is very likely the dominant, previously-unaccounted-for
cost behind every latency number analyzed so far, not
`num_predict`/context length. It also plausibly explains the
`retrieval_s` noise flagged in section 2: the embedding model shares the
same GPU and stalls while Ollama juggles model loads.

Notably, `evaluate.py`'s own `--judge_model` help text already claimed
judging "runs offline, once, not in the live pipeline" — the code just
never actually did that. `judge_offline.py` fixes the mismatch: it
loads the judge once and scores an entire saved results file in one
pass, so the judge model never contends with the generator for GPU
memory during a timed run.

**This means every latency number reported before this point
(`locked_final`, `scoring_v2`, `hybrid_rerank` — 6.49s/7.05s/6.97s
mean) is confounded by model-swap thrashing and should not be trusted
as a measurement of generation cost alone.** Re-measure with:

```bash
python evaluate.py --split dev --n 100 --run_name latency_clean
python judge_offline.py --results results/latency_clean.json
```

and compare `latency_clean`'s `latency_mean_s`/`queries_over_budget`
against the earlier runs. If it drops substantially, GPU contention was
the real bottleneck all along — worth recording in EXPERIMENTS.md and
LIMITATIONS.md once the eventual HP-RAG repo exists, since it means the
5s end-to-end budget is sensitive to what else is loaded on the GPU at
query time, which matters even more once HE (Layer 3) adds its own
compute cost on top.

## Files changed
- `config.py` — new sections: reranking, generation latency, scoring
- `scoring.py` — `is_correct()` short-gold-recall branch
- `generator.py` — `num_predict`/`num_ctx` bounds, per-doc context truncation
- `retriever.py` — optional rerank stage wired into `retrieve()`
- `evaluate.py` — CLI overrides for all of the above, plus `--seed` so
  reranker A/B tests can draw an independent sample instead of always
  re-testing the same 100 questions

## Files added
- `reranker.py` — cross-encoder reranking module
- `calibrate_f1_threshold.py` — threshold/agreement sweep tool (reusable
  on any future `--use_llm_judge` results file, not a one-off script)
- `judge_offline.py` — runs the LLM-judge pass as a separate step over a
  saved results file, so the judge model never contends with the
  generator for GPU memory during a timed run (see section 4)
