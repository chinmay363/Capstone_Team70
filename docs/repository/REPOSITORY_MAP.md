# Repository Map

## Top-level directories

- `baselines/` contains a dataset-neutral plaintext layer in `common/`, with
  isolated `enron/` and `financebench/` implementations. FinanceBench owns its
  own evidence/PDF adaptation, chunking, FAISS/BM25 index artifacts, hybrid
  retrieval, optional plaintext reranking, Ollama generation, and prediction
  artifacts. Neither baseline depends on HP-RAG security, privacy, policy, KMA,
  or protected storage.
- `hp_rag/` is the protected application. Its tree separates core types,
  ingestion, datasets, retrieval, generation, identity, policy, key management,
  security, privacy, audit, lifecycle, orchestration, API, and configuration.
- `evaluation/` owns reproducible Enron and FinanceBench benchmark formulas and
  runners. `evaluation/stagewise/` adds evaluation-only E0--E5 manifests,
  status-bearing normalized result artifacts, fairness checks, and presentation
  reports; it never changes production runtime composition. It depends on the
  systems it evaluates, never the reverse.
- `experiments/` contains append-only HP-RAG ablation and performance harnesses.
- `tests/` contains all automated verification, grouped by unit, security,
  integration, datasets, evaluation, and regression responsibility.
- `docs/` contains topical project material; `docs/repository/` records this
  refactor and the current repository navigation.
- `frontend/` is the standalone Next.js user interface.

## Protected dependency direction

```text
datasets -> core
ingestion -> core, policy
retrieval -> core, privacy, security abstractions
generation -> authorized retrieval context
identity -> policy -> key_management -> security/encryption
orchestration -> all protected services
evaluation/tests/experiments -> production APIs
```

OpenABE provides CP-ABE operations under `hp_rag/security/encryption/`; it does
not authenticate principals or reason about policy. IAM, PIP, PDP, PEP, and KMA
remain in their separate architectural homes.
