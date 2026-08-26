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
