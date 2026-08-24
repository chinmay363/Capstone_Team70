# Limitations

- The repository has active IAM, PIP/PDP/PEP, KMA prototype, chunk
  classification, and AES-GCM encrypted storage modules, but is not a full
  HP-RAG deployment.
- The preserved baseline processes plaintext and is not a secure deployment.
- PII detection is active but limited to deterministic patterns and a
  conservative heuristic; it can produce false positives and false negatives
  and does not establish legal status.
- No DP mechanism is active; future parameters must be measured for utility
  and privacy trade-offs.
- No HE implementation is active; future CKKS refinement will introduce
  computational and numerical-precision constraints.
- The KMA uses a local development root-key provider, not an HSM or production
  key-custody system.
- CP-ABE is unavailable in this environment; KMA root-key wrapping is not a
  substitute for ciphertext-policy ABE.
- No deletion, audit chain, frontend, or continual-learning implementation is
  active.
- Dataset licensing, governance, retention, and legal compliance require
  separate review.
