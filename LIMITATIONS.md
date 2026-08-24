# Limitations

- Ollama embeddings and generation, and MinIO are verified against the existing
  Windows-host services.
- The WSL Python environment used for OpenABE verification does not currently
  have TenSEAL, OpenDP, or FAISS for a complete WSL regression run.
- The local KMA root-key provider and in-process authorization capability are
  development boundaries, not enterprise HSM/KMS or service isolation.
- DP guarantees depend on configured clipping/sensitivity and do not provide
  query or output DP.
- CKKS performance and approximation error have not been measured on realistic
  embeddings or candidate sets.
- Audit-chain persistence, output privacy, continual learning, APIs, and
  frontend are not implemented. Phase 14 generation is context-bound but does
  not provide output DP or response sanitization; that remains Phase 15 work.
  The injected in-memory policy
  repository is suitable only for tests/local demonstrations; a production
  deployment needs durable policy persistence and service identity.
