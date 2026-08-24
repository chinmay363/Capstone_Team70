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
