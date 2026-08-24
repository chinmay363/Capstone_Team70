# Research Notes

## Foundation observation — 2026-08-23

The existing Enron baseline already separates retrieval, generation, and a
no-op privacy hook. It is retained as a benchmark rather than treated as an
HP-RAG implementation. The new provider boundaries make it possible to add
and compare protections incrementally without rewriting the benchmark first.

## Future study questions

- Measure chunk size and overlap against access granularity, PII exposure, and
  answer utility.
- Quantify embedding, query, and output privacy budgets separately.
- Measure the cost of HE refinement on an ANN candidate set rather than the
  full corpus.
- Verify deletion across encrypted storage, vectors, HE references, caches,
  and continual-learning buffers.

## Phase 7 provider evaluation — 2026-08-24

Charm-Crypto v0.63 was evaluated from its official source after package-index
variants were unavailable. The Windows build failed during metadata generation
before its native components could build. The host has no detectable PBC, GMP,
or OpenSSL development packages, and WSL2 access is denied. The next provider
evaluation is OpenABE CP-ABE under Ubuntu once WSL2 service access is restored.
