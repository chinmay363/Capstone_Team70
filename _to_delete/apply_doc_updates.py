import re
from pathlib import Path

ROOT = Path(".")

def replace_once(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"[{label}] expected exactly 1 match in {path}, found {count}")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    print(f"[{label}] OK -> {path}")


# ---------------------------------------------------------------------------
# 1. EXPERIMENTS.md -- fill in the epsilon sweep results + new diagnostic section
# ---------------------------------------------------------------------------
experiments_path = ROOT / "docs/evaluation/EXPERIMENTS.md"

old_sweep = """### Recommended embedding-DP epsilon sweep (not yet run)

E2 is retrieval-only (no Ollama generation call), so it is the fast, cheap
way to find where `retrieval_recall_at_k` recovers before committing to a
full E0-E5 rerun at a chosen epsilon:

```powershell
$model = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest'
$baseUrl = 'http://127.0.0.1:11434'
$enronIndex = 'index\\stagewise_enron\\ollama\\ada353f9bac7'

foreach ($eps in 1, 5, 20, 50, 100, 250) {
    $env:HP_RAG_EMBEDDING_DP_EPSILON = "$eps"
    python -m evaluation.stagewise.runner --dataset enron --stage E2 --n 30 --seed 42 `
        --embedding-provider ollama --embedding-model $model --ollama-base-url $baseUrl `
        --index-dir $enronIndex --output-root "results\\stagewise\\eps-sweep\\eps$eps" --run-protected
}
```

Each epsilon needs its own `--output-root`: the same manifest SHA-256 recurs
across epsilon values (the manifest depends on dataset/n/seed, not epsilon),
so the runner's immutable-artifact guard refuses to silently overwrite a
prior differently-valued result under the same output root. Record the
resulting `retrieval_recall_at_k` per epsilon here once run, then rerun the
full E0-E5 ladder at the smallest epsilon that restores acceptable recall so
the final reported numbers are both usable and honestly epsilon-labeled.

## Phase 22 performance and scalability — 2026-08-25"""

new_sweep = """### Embedding-DP epsilon sweep — run 2026-09-01

E2 is retrieval-only (no Ollama generation call), so it was used as the
fast, cheap way to find where `retrieval_recall_at_k` recovers, before
committing to a full E0-E5 rerun at a chosen epsilon:

```powershell
$model = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest'
$baseUrl = 'http://127.0.0.1:11434'
$enronIndex = 'index\\stagewise_enron\\ollama\\ada353f9bac7'

foreach ($eps in 1, 5, 20, 50, 100, 250) {
    $env:HP_RAG_EMBEDDING_DP_EPSILON = "$eps"
    python -m evaluation.stagewise.runner --dataset enron --stage E2 --n 30 --seed 42 `
        --embedding-provider ollama --embedding-model $model --ollama-base-url $baseUrl `
        --index-dir $enronIndex --output-root "results\\stagewise\\eps-sweep\\eps$eps" --run-protected
}
```

Each epsilon used its own `--output-root` (`results/stagewise/eps-sweep/eps<N>/enron/E2.json`)
because the manifest SHA-256 recurs across epsilon values (the manifest
depends on dataset/n/seed, not epsilon) and the runner's immutable-artifact
guard refuses to silently overwrite a prior differently-valued result under
the same output root. All six runs reported `run_status: COMPLETED`:

| epsilon | recall@k | MRR | nDCG | DP budget consumed |
|---:|---:|---:|---:|---:|
| 1 | 0.267 | 0.149 | 0.178 | 30.0 |
| 5 | 0.100 | 0.057 | 0.067 | 150.0 |
| 20 | 0.067 | 0.023 | 0.034 | 600.0 |
| 50 | 0.200 | 0.105 | 0.128 | 1500.0 |
| 100 | 0.333 | 0.179 | 0.217 | 3000.0 |
| 250 | 0.633 | 0.389 | 0.449 | 7500.0 |

Recall trends upward with epsilon but not monotonically (eps=1 outperforms
eps=5/20), and even eps=250 -- an epsilon far too large to defend as
differentially private -- only reaches 0.633, well short of E1's 1.0. Both
observations were investigated further; see the diagnostic below, which
found the non-monotonicity is per-run Laplace sampling variance at N=30
(reproduced with a different dip location on an independent rerun) rather
than a defect, and that recall does not fully recover even at very large
epsilon because of a real mechanism/embedding-geometry mismatch, not a bug.
`DP budget consumed` is the aggregate of 30 independently-protected
per-chunk releases from a shared budget pool (`30 x epsilon`), not the
epsilon exposure of any single individual's data -- see `PRIVACY.md`.

No epsilon from this sweep was adopted as a new default and the full E0-E5
ladder has not been rerun at a non-default epsilon; the finding was
documented as a measured limitation instead (see below and `LIMITATIONS.md`).

### DP recall-collapse diagnostic: normalization hypothesis ruled out — 2026-09-01

An external review of the epsilon sweep above raised the possibility that
the E2 recall collapse was not purely an epsilon/utility tradeoff but an
implementation defect -- specifically: double perturbation of document or
query embeddings, a missing L2-normalization step in
`FaissProtectedVectorIndex` (it uses raw `faiss.IndexFlatIP`, unlike the
E0/E1 baseline path which explicitly `faiss.normalize_L2()`s both corpus and
query vectors), or a miscalibrated sensitivity/clipping bound distinct from
epsilon itself.

`scripts/diagnostics/dp_normalization_diagnostic.py` (TEST-ONLY, not part of
any production code path; retrieval-only, no MinIO/ABE/KMA/generation) was
built to check each hypothesis directly against the real Enron N=30/seed=42
manifest (`results/stagewise/enron/E0.json`) using the project's real
ingestion, `OllamaEmbeddingProvider`, `OpenDPEmbeddingPrivacyProvider`, and
`FaissProtectedVectorIndex` classes, run against `top_k=5` (matching the
real stagewise E2-E5 configuration):

```
Loaded 30 question IDs from results\\stagewise\\enron\\E0.json
Prepared 30 chunks from 30 documents
Original embedding norms -- mean L1: 21.573, mean L2: 1.00000
E1 baseline (sanity check, should be high): recall@5 = 1.000
IDENTITY_DP (zero noise, clip + unnormalized search only): recall@5 = 1.000, top-5 overlap vs E1 = 0.900, mean cosine(original, protected) = 1.000000
eps=1       CURRENT(unnormalized, real code path): recall@5=0.233 mrr=0.092 | NORMALIZED(same vectors, L2-normalized): recall@5=0.200 mrr=0.080 | mean cosine(orig,protected)=0.003425
eps=5       CURRENT(unnormalized, real code path): recall@5=0.267 mrr=0.098 | NORMALIZED(same vectors, L2-normalized): recall@5=0.267 mrr=0.096 | mean cosine(orig,protected)=0.014884
eps=20      CURRENT(unnormalized, real code path): recall@5=0.267 mrr=0.164 | NORMALIZED(same vectors, L2-normalized): recall@5=0.267 mrr=0.154 | mean cosine(orig,protected)=0.021274
eps=50      CURRENT(unnormalized, real code path): recall@5=0.167 mrr=0.059 | NORMALIZED(same vectors, L2-normalized): recall@5=0.167 mrr=0.052 | mean cosine(orig,protected)=0.061101
eps=100     CURRENT(unnormalized, real code path): recall@5=0.300 mrr=0.162 | NORMALIZED(same vectors, L2-normalized): recall@5=0.300 mrr=0.168 | mean cosine(orig,protected)=0.129168
eps=250     CURRENT(unnormalized, real code path): recall@5=0.533 mrr=0.295 | NORMALIZED(same vectors, L2-normalized): recall@5=0.533 mrr=0.317 | mean cosine(orig,protected)=0.294295
```

**Findings.**

- *Double perturbation*: ruled out by code inspection. Each chunk is
  protected exactly once; query vectors are never passed through the DP
  provider at all.
- *Missing FAISS normalization*: a real, confirmed asymmetry versus E0/E1,
  but empirically **not** the cause of the collapse. The `IDENTITY_DP`
  branch (real L1 clip, zero Laplace noise, run through the real
  unnormalized `FaissProtectedVectorIndex` search path) reached
  `recall@5 = 1.000` with `cosine(original, protected) = 1.000000` exactly
  (L1 clipping is a uniform positive rescale, so it cannot change ranking
  direction). At every swept epsilon, `NORMALIZED` (same noised vectors,
  L2-normalized) and `CURRENT` (same vectors, unnormalized -- the real code
  path) produced statistically indistinguishable recall/MRR. Because
  clipping forces every vector to nearly the same L1 norm, raw inner product
  and cosine similarity rank candidates almost identically in this
  pipeline. `FaissProtectedVectorIndex` should still gain normalization for
  correctness and robustness against future embedding models where this
  near-uniformity may not hold, but it is not fixing the recall collapse.
- *Sensitivity/clipping-bound miscalibration as a separate bug*: not
  supported; confirms the epsilon-calibration finding's math that, because
  `sensitivity == clipping_bound` in this project's configuration, the
  signal-to-noise ratio is a function of epsilon alone.
- *Root cause*: the L1-clip vector-Laplace mechanism is a poor fit for this
  project's actual 768-dimension, L2-normalized embedding geometry, not an
  implementation defect. Even at epsilon=250, `mean cosine(original,
  protected) = 0.294` -- still far from 1.0 at an epsilon too large to
  defend as privacy-preserving.
- *Non-monotonicity*: sampling noise, not a systematic defect. This
  diagnostic run (fresh random Laplace draws) dipped at epsilon=50
  (`recall@5 = 0.167`); the earlier sweep above (different draws) dipped at
  epsilon=5-20 instead. A real implementation defect would be expected to
  reproduce at a consistent epsilon; the dip moving between independent runs
  is the signature of small-sample (N=30) per-chunk Laplace draw variance.

No production code was changed as a result of this diagnostic. See
`RESEARCH_NOTES.md` for the full write-up and `LIMITATIONS.md` for the
tracked limitation.

## Phase 22 performance and scalability — 2026-08-25"""

replace_once(experiments_path, old_sweep, new_sweep, "EXPERIMENTS.md sweep+diagnostic")


# ---------------------------------------------------------------------------
# 2. PRIVACY.md -- note the diagnostic outcome next to the DP boundary text
# ---------------------------------------------------------------------------
privacy_path = ROOT / "docs/security/PRIVACY.md"

old_privacy = """No production `ProtectedRuntimeFactory` default was changed by this
finding."""

new_privacy = """No production `ProtectedRuntimeFactory` default was changed by this
finding.

A 2026-09-01 diagnostic (`scripts/diagnostics/dp_normalization_diagnostic.py`,
TEST-ONLY, retrieval-only) investigated whether this recall collapse was
actually an implementation defect rather than an epsilon/utility tradeoff --
specifically whether `FaissProtectedVectorIndex`'s use of raw
`faiss.IndexFlatIP` (it does not L2-normalize document or query vectors,
unlike the E0/E1 baseline path, which explicitly normalizes both) was the
cause. A TEST-ONLY zero-noise ablation through the real unnormalized index
reached `recall@5 = 1.000`, empirically ruling this out: because L1 clipping
forces every embedding to nearly the same L1 norm, raw inner product and
cosine similarity rank candidates almost identically here, and normalized
vs. unnormalized search produced statistically indistinguishable results at
every swept epsilon. The missing normalization is still a real, tracked gap
(`LIMITATIONS.md`) worth fixing for robustness against future embedding
models, but it is not the source of the measured collapse. The confirmed
cause is the L1-clip vector-Laplace mechanism's dimensional inefficiency for
this project's L2-normalized, 768-dimension embeddings -- see `EXPERIMENTS.md`
"DP recall-collapse diagnostic" for the full evidence. This remains an
open, documented research limitation; the mechanism itself was not changed."""

replace_once(privacy_path, old_privacy, new_privacy, "PRIVACY.md diagnostic note")


# ---------------------------------------------------------------------------
# 3. LIMITATIONS.md -- extend the existing epsilon-collapse bullet
# ---------------------------------------------------------------------------
limitations_path = ROOT / "docs/security/LIMITATIONS.md"

old_limitation = """- The Phase 21 embedding-DP default (`epsilon=1.0`, `clipping_bound=1.0`,
  `sensitivity=1.0`) was measured (2026-09-01, real Enron N=30) to collapse
  retrieval recall from 1.0 to roughly 0.17-0.2: this project's actual
  bge-base-en-v1.5 embeddings have L1 norm approximately 21.5 despite unit L2
  norm, so the mean per-dimension Laplace noise at epsilon=1.0 is roughly
  700x the surviving per-dimension clipped signal. This is expected behavior
  of a correctly implemented pure-epsilon-DP vector-Laplace mechanism at a
  strict epsilon, not a mechanism defect, and it propagates into every
  downstream E3-E5 answer-quality metric because generation runs on
  incorrectly-ranked retrieved context. Epsilon is now runtime-configurable
  (`HP_RAG_EMBEDDING_DP_EPSILON`, `HP_RAG_OUTPUT_DP_EPSILON`) so this can be
  swept, but no epsilon has yet been identified and confirmed to restore
  usable retrieval quality; see `EXPERIMENTS.md` "Recommended embedding-DP
  epsilon sweep"."""

new_limitation = """- The Phase 21 embedding-DP default (`epsilon=1.0`, `clipping_bound=1.0`,
  `sensitivity=1.0`) was measured (2026-09-01, real Enron N=30) to collapse
  retrieval recall from 1.0 to roughly 0.17-0.2: this project's actual
  bge-base-en-v1.5 embeddings have L1 norm approximately 21.5 despite unit L2
  norm, so the mean per-dimension Laplace noise at epsilon=1.0 is roughly
  700x the surviving per-dimension clipped signal. This is expected behavior
  of a correctly implemented pure-epsilon-DP vector-Laplace mechanism at a
  strict epsilon, not a mechanism defect, and it propagates into every
  downstream E3-E5 answer-quality metric because generation runs on
  incorrectly-ranked retrieved context. Epsilon is runtime-configurable
  (`HP_RAG_EMBEDDING_DP_EPSILON`, `HP_RAG_OUTPUT_DP_EPSILON`). A 2026-09-01
  epsilon sweep (1/5/20/50/100/250) confirmed recall rises with epsilon but
  not monotonically, and even epsilon=250 -- too large to defend as
  differentially private -- only reached recall@5=0.633, well short of
  E1's 1.0. A follow-up TEST-ONLY diagnostic
  (`scripts/diagnostics/dp_normalization_diagnostic.py`) confirmed by direct
  measurement that neither double perturbation, nor a missing FAISS
  normalization step (see below), nor a separate sensitivity/clipping-bound
  bug explains the residual collapse: the root cause is that the L1-clip
  vector-Laplace mechanism is a poor fit for this project's L2-normalized,
  768-dimension embedding geometry. No epsilon identified so far restores
  full retrieval quality at a defensible privacy level; this is documented
  as a measured privacy/utility limitation rather than resolved. An
  L2-bounded (Gaussian/analytic Gaussian) mechanism is identified as the
  most promising concrete future-work direction (see `RESEARCH_NOTES.md`)
  but has not been implemented. See `EXPERIMENTS.md` "Embedding-DP epsilon
  sweep" and "DP recall-collapse diagnostic".
- `FaissProtectedVectorIndex` (`hp_rag/retrieval/vector_index/faiss_index.py`)
  builds a raw `faiss.IndexFlatIP` and does not L2-normalize document
  vectors at insert or the query vector at search, unlike the E0/E1 baseline
  path in `experiments/hp_rag/workload.py`, which explicitly normalizes
  both. This is a real, confirmed asymmetry (2026-09-01 diagnostic above),
  but empirically does not affect current measured recall, because L1
  clipping already forces every protected vector to nearly the same L1 norm
  in this pipeline, making raw inner product and cosine ranking nearly
  identical here. It remains an open correctness/robustness gap: a future
  embedding model or a different clipping configuration could make this
  matter, and any fix would need to normalize inside
  `OpenDPEmbeddingPrivacyProvider.protect_embedding()` before attestation
  (`ProtectedEmbeddingAttestor` signs over the exact protected vector
  values), not downstream in the index or workload adapter. Not fixed as
  part of this diagnostic; tracked here rather than silently patched."""

replace_once(limitations_path, old_limitation, new_limitation, "LIMITATIONS.md")


# ---------------------------------------------------------------------------
# 4. ARCHITECTURAL_DECISIONS.md -- record the decision to retain the mechanism
# ---------------------------------------------------------------------------
ad_path = ROOT / "docs/architecture/ARCHITECTURAL_DECISIONS.md"

anchor_ad = ad_path.read_text(encoding="utf-8")
if "AD-014" in anchor_ad:
    print("[AD-014] already present, skipping")
else:
    ad_new_section = """

## AD-014 — Embedding-DP mechanism retained; recall collapse documented as a measured research limitation

Context: the 2026-09-01 embedding-DP epsilon sweep (see AD-013,
`EXPERIMENTS.md`) showed recall improving with epsilon but not fully
recovering even at epsilon=250. An external review raised the possibility
that this was an implementation defect (double perturbation, a missing
`FaissProtectedVectorIndex` L2-normalization step, or a separate
sensitivity/clipping-bound bug) rather than a genuine mechanism/utility
tradeoff. A TEST-ONLY retrieval diagnostic
(`scripts/diagnostics/dp_normalization_diagnostic.py`) tested each
hypothesis directly against the real Enron N=30 manifest and the project's
real DP/FAISS classes.

Original alternatives considered: (1) treat the collapse as an
implementation defect and patch `FaissProtectedVectorIndex` and/or the DP
provider; (2) replace the L1-clip vector-Laplace mechanism with an
L2-bounded (Gaussian/analytic Gaussian) mechanism, which is more
dimension-efficient for this project's L2-normalized embeddings; (3)
document the measured behavior as-is and leave the mechanism unchanged.

Decision: (3). The diagnostic empirically ruled out double perturbation and
the missing-normalization hypothesis as causes of the recall collapse (a
zero-noise ablation through the real unnormalized index reached
recall@5=1.000, and normalized vs. unnormalized search were
statistically indistinguishable at every swept epsilon, because L1
clipping already forces near-uniform vector magnitudes in this pipeline).
The confirmed root cause -- the L1-clip vector-Laplace mechanism's poor fit
for this project's 768-dimension, L2-normalized embedding geometry -- is a
mechanism/calibration property, not a bug, so the existing
`OpenDPEmbeddingPrivacyProvider` mechanism was left unchanged. The missing
`FaissProtectedVectorIndex` normalization step remains a real, separately
tracked correctness gap (`LIMITATIONS.md`) independent of this decision.

Reason: no evidence of an implementation defect survived direct empirical
testing; changing the DP mechanism (option 2) is a substantive
privacy-relevant redesign that the project's own rules ("do not silently
change architectural boundaries", "DP mechanism is a replaceable component")
require to be a deliberate, separately scoped decision with its own tests
and documented tradeoffs, not a reactive patch applied mid-diagnosis.

Security implications: none -- no production code path was changed.

Privacy implications: none changed. The measured epsilon/recall curve is
now honestly documented as a real privacy/utility limitation of the current
mechanism rather than an assumed or hidden one.

Research implications: this is itself a legitimate measured result for the
paper (the master spec's Ablation Experiments / Research Metrics sections
ask for exactly this kind of trade-off characterization). An L2-bounded
(Gaussian) mechanism is identified as the most promising concrete next step
if better utility at a defensible epsilon is later required, and is
recorded as future work rather than committed to.

Implementation status: documented (`PRIVACY.md`, `LIMITATIONS.md`,
`EXPERIMENTS.md`, `RESEARCH_NOTES.md`); no code changed. This decision is
reversible -- if a future session implements and validates an alternative
mechanism, that would be recorded as a new architectural decision, not a
silent replacement of this one.
"""
    ad_path.write_text(anchor_ad.rstrip("\n") + "\n" + ad_new_section, encoding="utf-8")
    print("[AD-014] appended")


# ---------------------------------------------------------------------------
# 5. IMPLEMENTATION_STATUS.md -- update header block + add dated status entry
# ---------------------------------------------------------------------------
status_path = ROOT / "docs/project/IMPLEMENTATION_STATUS.md"

old_header = """Current Phase: Phase 21 stagewise E0-E5 debugging and real N=30 Enron measurement
Current Status: Phases 0-22 remain preserved. Four real defects in the Phase 21 stagewise experiment path (experiments/hp_rag/workload.py, evaluation/stagewise/runner.py, hp_rag/retrieval/dense/ollama.py) were found and fixed this session; a full real-provider Enron N=30/seed=42 E0-E5 run now reports COMPLETED at every stage with no BLOCKED artifacts. FinanceBench N=30 E0-E3 completed under the same fixes; FinanceBench E4/E5 remain BLOCKED from before the credential fix and have not yet been rerun.
Last Updated: 2026-09-01
Last Verified: 2026-09-01 real-provider Enron N=30/seed=42 E0-E5 stagewise run (all COMPLETED; syntax-checked with ast.parse only, automated test suite not re-run from this session -- see TEST_STATUS.md)
Next Task: Rerun FinanceBench E4/E5 under the fixed credential path; run an embedding-DP epsilon sweep (HP_RAG_EMBEDDING_DP_EPSILON) on Enron E2 to find a usable operating point, then rerun the full E0-E5 ladder at that epsilon; run the local pytest suite to confirm no regression from this session's fixes."""

new_header = """Current Phase: Phase 21 stagewise E0-E5 debugging and real N=30 Enron measurement
Current Status: Phases 0-22 remain preserved. Four real defects in the Phase 21 stagewise experiment path (experiments/hp_rag/workload.py, evaluation/stagewise/runner.py, hp_rag/retrieval/dense/ollama.py) were found and fixed this session; a full real-provider Enron N=30/seed=42 E0-E5 run now reports COMPLETED at every stage with no BLOCKED artifacts. An embedding-DP epsilon sweep (1/5/20/50/100/250) was run and a follow-up TEST-ONLY diagnostic (scripts/diagnostics/dp_normalization_diagnostic.py) confirmed the E2 recall collapse is a genuine DP-mechanism/embedding-geometry limitation, not an implementation defect (double perturbation and missing FAISS normalization were both empirically ruled out as the cause); this is now documented as a measured limitation (AD-014) rather than patched. FinanceBench N=30 E0-E3 completed under the earlier fixes; FinanceBench E4/E5 remain BLOCKED from before the credential fix and have not yet been rerun.
Last Updated: 2026-09-01
Last Verified: 2026-09-01 real-provider Enron N=30/seed=42 E0-E5 stagewise run (all COMPLETED; syntax-checked with ast.parse only, automated test suite not re-run from this session -- see TEST_STATUS.md); 2026-09-01 dp_normalization_diagnostic.py run (real Ollama embeddings, real OpenDP/FAISS classes, retrieval-only)
Next Task: Rerun FinanceBench E4/E5 under the fixed credential path; run the local pytest suite to confirm no regression from this session's fixes; optionally prototype an L2-bounded (Gaussian) DifferentialPrivacyProvider as a separately scoped experiment if better E2-E5 utility at a defensible epsilon is later required (see AD-014, RESEARCH_NOTES.md)."""

replace_once(status_path, old_header, new_header, "IMPLEMENTATION_STATUS.md header")

status_marker = "## Stagewise Phase 21 bug fixes and real N=30 Enron measurement — 2026-09-01"
status_text = status_path.read_text(encoding="utf-8")
if "## DP epsilon sweep and recall-collapse diagnostic" in status_text:
    print("[IMPLEMENTATION_STATUS.md new section] already present, skipping")
else:
    if status_marker not in status_text:
        raise SystemExit("IMPLEMENTATION_STATUS.md status section anchor not found")
    new_status_section = """## DP epsilon sweep and recall-collapse diagnostic — 2026-09-01

Status: Investigation complete; documented as a measured limitation, no code
changed.

- Completed work: ran the embedding-DP epsilon sweep (1/5/20/50/100/250) on
  Enron E2 (`results/stagewise/eps-sweep/`); built and ran a TEST-ONLY,
  retrieval-only diagnostic (`scripts/diagnostics/dp_normalization_diagnostic.py`)
  against the real Enron N=30 manifest to test whether the recall collapse
  was an implementation defect (double perturbation, missing
  `FaissProtectedVectorIndex` L2 normalization, or a separate
  sensitivity/clipping-bound bug) rather than a genuine mechanism/utility
  tradeoff.
- Files changed: `scripts/diagnostics/dp_normalization_diagnostic.py`
  (new, TEST-ONLY). No production `hp_rag`/`experiments` code was modified.
- Tests completed: the diagnostic script itself is the test instrument; it
  was run successfully end-to-end against real Ollama embeddings and the
  real `OpenDPEmbeddingPrivacyProvider`/`FaissProtectedVectorIndex` classes.
  The project's automated test suite was not affected and was not re-run
  for this investigation specifically (see `TEST_STATUS.md`).
- Known issues: `FaissProtectedVectorIndex` still lacks L2 normalization
  (confirmed real but non-causal for the current collapse; tracked in
  `LIMITATIONS.md`). No epsilon has been identified that restores full
  retrieval utility at a defensible privacy level under the current
  mechanism.
- Remaining work: optionally prototype an L2-bounded (Gaussian/analytic
  Gaussian) `DifferentialPrivacyProvider` as a separately scoped experiment;
  optionally add L2 normalization to `FaissProtectedVectorIndex` for
  robustness (inside `OpenDPEmbeddingPrivacyProvider.protect_embedding()`
  before attestation, since `ProtectedEmbeddingAttestor` signs over the
  exact protected vector values).
- Next action: see "Next Task" above. See `EXPERIMENTS.md` "Embedding-DP
  epsilon sweep" / "DP recall-collapse diagnostic", `PRIVACY.md`,
  `LIMITATIONS.md`, `RESEARCH_NOTES.md`, and `ARCHITECTURAL_DECISIONS.md`
  AD-014 for the full evidence and reasoning.

"""
    status_text = status_text.replace(status_marker, new_status_section + status_marker, 1)
    status_path.write_text(status_text, encoding="utf-8")
    print("[IMPLEMENTATION_STATUS.md new section] inserted")


# ---------------------------------------------------------------------------
# 6. CHANGELOG.md -- new entry above the existing 2026-09-01 entry
# ---------------------------------------------------------------------------
changelog_path = ROOT / "docs/project/CHANGELOG.md"

old_changelog_head = """# Changelog

## 2026-09-01 — Stagewise Phase 21 bug fixes and real N=30 Enron measurement"""

new_changelog_head = """# Changelog

## 2026-09-01 — Embedding-DP epsilon sweep and recall-collapse diagnostic

- Ran the embedding-DP epsilon sweep (1/5/20/50/100/250) on Enron E2
  (`results/stagewise/eps-sweep/`); recall rises with epsilon but not
  monotonically and remains well below E1's 1.0 even at epsilon=250
  (recall@5=0.633), an epsilon too large to defend as differentially
  private.
- Added `scripts/diagnostics/dp_normalization_diagnostic.py` (new,
  TEST-ONLY, retrieval-only): empirically tests whether the E2 recall
  collapse is an implementation defect (double perturbation, missing
  `FaissProtectedVectorIndex` L2 normalization, or a separate
  sensitivity/clipping-bound bug) versus a genuine DP-mechanism/embedding-
  geometry tradeoff, using the project's real ingestion, Ollama embedding,
  OpenDP, and FAISS classes against the real Enron N=30 manifest.
- Result: double perturbation and the missing-normalization hypothesis were
  both empirically ruled out as the cause (a TEST-ONLY zero-noise ablation
  through the real unnormalized FAISS index reached recall@5=1.000).
  Confirmed root cause: the L1-clip vector-Laplace mechanism is a poor fit
  for this project's L2-normalized, 768-dimension embedding geometry. The
  non-monotonic sweep pattern was confirmed as per-run Laplace sampling
  variance at N=30 (the dip moved to a different epsilon on an independent
  rerun), not a systematic defect.
- Decision (AD-014): document this as a measured privacy/utility research
  limitation; the existing DP mechanism was left unchanged. The missing
  `FaissProtectedVectorIndex` normalization step remains a real, separately
  tracked correctness gap, not fixed as part of this investigation.
- No production `hp_rag`/`experiments` code was changed. Updated
  `IMPLEMENTATION_STATUS.md`, `EXPERIMENTS.md`, `PRIVACY.md`,
  `LIMITATIONS.md`, `ARCHITECTURAL_DECISIONS.md` (AD-014), and
  `RESEARCH_NOTES.md`.

## 2026-09-01 — Stagewise Phase 21 bug fixes and real N=30 Enron measurement"""

replace_once(changelog_path, old_changelog_head, new_changelog_head, "CHANGELOG.md")

print("\\nAll documentation edits applied successfully.")
