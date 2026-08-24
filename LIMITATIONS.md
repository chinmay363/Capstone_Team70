# Limitations

- Ollama is verified against the existing Windows-host service. Live MinIO
  verification is blocked because Docker's `com.docker.service` is stopped and
  the current user cannot start it; no standalone MinIO server is installed.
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
