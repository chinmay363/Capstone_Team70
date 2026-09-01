# Research Notes

## Foundation observation — 2026-08-23

The existing Enron baseline already separated retrieval and generation. It is
retained as a benchmark rather than treated as an HP-RAG implementation. The
new provider boundaries make it possible to add and compare protections
without rewriting the benchmark first.

## Final audit clarification — 2026-08-26

The former baseline no-op privacy seam was removed because it was stale and
could be misread as a protected runtime path. This did not change baseline
retrieval or generation behavior; historical baseline result artifacts remain
read-only. Protected comparisons continue to use the separate `hp_rag`
experiment harness.

## Future study questions

- Measure chunk size and overlap against access granularity, PII exposure, and
  answer utility.
- Quantify embedding, query, and output privacy budgets separately.
- Measure the cost of HE refinement on an ANN candidate set rather than the
  full corpus.
- Verify deletion across encrypted storage, vectors, HE references, caches,
  and continual-learning buffers.

## Phase 15 output privacy scope — 2026-08-24

Phase 15 keeps output budgeting independent from embedding budgeting. The
implemented OpenDP mechanism is Boolean Randomized Response on a final
release/abstain decision after bounded PPRG checks; it is not a claim of
semantic DP for unrestricted text. The Enron baseline was not changed, so its
prior metrics remain the non-private comparison control. The later final audit
removed only stale no-op baseline scaffolding without changing retrieval or
generation behavior or historical artifacts.

## Phase 7 provider evaluation — 2026-08-24

Charm-Crypto v0.63 was evaluated from its official source after package-index
variants were unavailable. The Windows build failed during metadata generation
before its native components could build. The host has no detectable PBC, GMP,
or OpenSSL development packages, and WSL2 access is denied. The next provider
evaluation is OpenABE CP-ABE under Ubuntu once WSL2 service access is restored.

## Phase 7 and Phase 8 verification — 2026-08-24

OpenABE CP-ABE was subsequently built and exercised in WSL Ubuntu for real
setup, attribute-key generation, authorized DEK recovery, and unauthorized
denial. The integration retains AES-GCM for chunk bodies and uses CP-ABE only
for the per-chunk DEK envelope. Phase 8 adds Ollama semantic embedding only on
the separate trusted plaintext indexing branch. The returned raw vectors are
not yet a research result or a persistent representation; Phase 9 must add
and measure DP protection before indexing.

## Embedding-DP epsilon calibration observation — 2026-09-01

The Phase 21 stagewise default epsilon of 1.0 (inherited unchanged from the
original hardcoded configuration) turns out to be far too strict for this
project's actual embedding space. Measuring the real bge-base-en-v1.5 output
(500 vectors, `index/stagewise_enron_e0/enron_embeddings.npy`) shows unit L2
norm but L1 norm approximately 21.5; the L1-clipped vector-Laplace mechanism's
per-dimension noise at epsilon=1.0 is therefore roughly 700x the surviving
per-dimension signal. Real Enron N=30 measurement: retrieval recall@k drops
from 1.0 (E0/E1) to 0.167-0.2 (E2-E5), and E4/E5 answer exact-match drops to
0.0 as a direct downstream consequence, not from any generation-side defect.
Because `sensitivity` is configured equal to `clipping_bound` in this
project, only `epsilon` changes the noise-to-signal ratio -- raising
`clipping_bound` alone would not help. This is now a swept, configurable
parameter (`HP_RAG_EMBEDDING_DP_EPSILON`) rather than a fixed constant; the
open research question is where the recall-vs-epsilon curve inflects, i.e.
the smallest epsilon that restores usable retrieval quality, which has not
yet been measured. That curve would itself be a legitimate privacy/utility
result for the paper (Ablation Experiments / Research Metrics sections of the
master spec ask for exactly this kind of measured trade-off rather than an
assumed one).

## Future study questions (added 2026-09-01)

- Sweep `HP_RAG_EMBEDDING_DP_EPSILON` (e.g. 1, 5, 20, 50, 100, 250) against
  Enron E2 `retrieval_recall_at_k` to find the recall-vs-epsilon inflection
  point, then confirm the same epsilon on FinanceBench.
- Once a usable epsilon is identified, re-run the full E0-E5 ladder and
  compare E4/E5 answer quality against the epsilon=1.0 baseline recorded
  2026-09-01 to quantify how much of the answer-quality loss was retrieval
  degradation versus a genuine generation-side privacy cost.
- Consider whether an L2-bounded (Gaussian) mechanism, rather than the
  current L1-bounded vector Laplace mechanism, would need a smaller absolute
  epsilon to reach the same retrieval utility, given this project's
  embeddings are naturally L2-normalized rather than L1-normalized.
