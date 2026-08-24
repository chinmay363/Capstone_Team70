# Limitations

- Ollama embeddings and generation, and MinIO are verified against the existing
  Windows-host services.
- The WSL Python environment used for OpenABE verification does not currently
  have TenSEAL, OpenDP, or FAISS for a complete WSL regression run.
- The local KMA root-key provider and in-process authorization capability are
  development boundaries, not enterprise HSM/KMS or service isolation.
- Embedding DP guarantees depend on configured clipping/sensitivity. Output DP
  is limited to the separately budgeted randomized release/abstain decision;
  it does not make arbitrary natural-language semantics private or eliminate
  all model inference/hallucination risks. Query DP is not implemented.
- CKKS performance and approximation error have not been measured on realistic
  embeddings or candidate sets.
- Continual learning is protected corpus/index evolution, not LLM fine-tuning.
  The FAISS implementation is in-process; after an unexpected process restart,
  a pending operation remains fail-closed and requires an explicit protected
  retry/reindex. Phase 17 removes protected document representations and
  destroys their per-chunk key material, but cannot claim source-dataset
  deletion, immutable audit storage, or model-weight/mathematical unlearning.
  PPRG detects structured PII/secrets and extraction patterns but
  cannot guarantee recognition of every sensitive disclosure. The injected
  in-memory policy
  repository is suitable only for tests/local demonstrations; a production
  deployment needs durable policy persistence and service identity.
- Phase 19 frontend source and backend API contracts are implemented, but the
  local npm installer stalled and left `frontend/node_modules` without the
  `next`, `tsc`, and `eslint` executable shims. Frontend typecheck, lint, and
  production-build verification must be rerun after a successful clean npm
  installation; the backend remains fail-closed if no API/login/audit adapter
  is composed.
