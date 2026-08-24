# Limitations

- No local Ollama embedding service/model or MinIO server is configured for
  live integration verification.
- The WSL Python environment used for OpenABE verification does not currently
  have TenSEAL, OpenDP, or FAISS for a complete WSL regression run.
- The local KMA root-key provider and in-process authorization capability are
  development boundaries, not enterprise HSM/KMS or service isolation.
- DP guarantees depend on configured clipping/sensitivity and do not provide
  query or output DP.
- CKKS performance and approximation error have not been measured on realistic
  embeddings or candidate sets.
- Deletion, audit-chain persistence, context reconstruction, generation,
  output privacy, continual learning, APIs, and frontend are not implemented.
