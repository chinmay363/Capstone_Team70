# Limitations

- Phase 0 contains contracts and domain structures, not active HP-RAG
  controls.
- The preserved baseline processes plaintext and is not a secure deployment.
- PII detection is active but limited to deterministic patterns and a
  conservative heuristic; it can produce false positives and false negatives
  and does not establish legal status.
- No DP mechanism is active; future parameters must be measured for utility
  and privacy trade-offs.
- No HE implementation is active; future CKKS refinement will introduce
  computational and numerical-precision constraints.
- No KMA or HSM integration is active; local configuration is not equivalent
  to production key custody.
- No deletion, audit chain, frontend, or continual-learning implementation is
  active.
- Dataset licensing, governance, retention, and legal compliance require
  separate review.
