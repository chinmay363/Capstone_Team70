# Limitations

- The repository has active IAM, PIP/PDP/PEP, KMA prototype, chunk
  classification, and AES-GCM encrypted storage modules, but is not a full
  HP-RAG deployment.
- The preserved baseline processes plaintext and is not a secure deployment.
- PII detection is active but limited to deterministic patterns and a
  conservative heuristic; it can produce false positives and false negatives
  and does not establish legal status.
- The OpenDP embedding mechanism is limited to vector-Laplace noise after L1
  clipping. Its guarantee depends on the configured sensitivity and adjacency
  assumptions; query/output DP and empirical utility measurements remain open.
- The Ollama embedding service requires a locally provisioned compatible
  model. It is exercised with a local HTTP fake in tests, not an end-to-end
  model inference benchmark.
- CKKS refinement is active only for small FAISS candidate sets through
  TenSEAL. Approximation error, key/context lifecycle, and performance require
  measurement at realistic dimensions and candidate-set sizes.
- The KMA uses a local development root-key provider, not an HSM or production
  key-custody system.
- CP-ABE is available only when a verified OpenABE build is configured in WSL
  Ubuntu. An unavailable provider fails closed; KMA root-key wrapping is not
  a substitute for ciphertext-policy ABE.
- The verified OpenABE build required compatibility adjustments for its legacy
  bundled dependencies on Ubuntu 24.04. Rebuilding or deploying it requires
  repeatable provider-build validation and an OpenABE AGPL-3.0 license review.
- No deletion, audit chain, frontend, or continual-learning implementation is
  active.
- Dataset licensing, governance, retention, and legal compliance require
  separate review.
