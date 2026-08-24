# Test Status

## Current suite

- Foundation unit tests: 5 passed on 2026-08-23
- IAM tests: 5 passed on 2026-08-23 (valid authentication, attributes,
  tampering, expiry, inactive identity, and unknown subject)
- Policy tests: 9 passed on 2026-08-23 (allow path, clearance, role,
  department, purpose, dataset, lifecycle, missing policy, unavailable PDP)
- KMA tests: 6 passed on 2026-08-23 (wrapped DEK, authorized release, policy
  mismatch, rotation, revocation, and destruction)
- Privacy/classification tests: 5 passed on 2026-08-24 (structured PII,
  conservative person finding, false-positive exclusion, and chunk variation)
- Dataset tests: 3 passed on 2026-08-24 (common-model mapping, registry
  selection, and deliberate absence of DocVQA)
- Ingestion tests: 2 passed on 2026-08-24 (chunking before classification and
  independently assigned per-chunk policies)
- Encrypted storage tests: 4 passed on 2026-08-24 (no plaintext record,
  PDP-gated decryption, authenticated tamper failure, and file persistence)
- Real OpenABE CP-ABE envelope tests: 5 passed on 2026-08-24 (authority
  setup material, authorized recovery, unauthorized denial, AES-GCM envelope
  round trip, independent DEKs, KMA authorization, and revoked/destroyed
  key blocking)
- Embedding tests: 4 passed on 2026-08-24 (Ollama batch request and provenance
  record, transient association, inactive-chunk rejection, and malformed
  vector denial)
- DP embedding tests: 4 passed on 2026-08-24 (real OpenDP vector-Laplace,
  clipping metadata, separate accounting, budget exhaustion, and fail-closed
  unimplemented query/output methods)
- Protected FAISS tests: 3 passed on 2026-08-24 (DP-only insertion, top-k,
  dimension/lifecycle rejection, update/delete filtering, and metadata limits)
- Query protection tests: 4 passed on 2026-08-24 (keyed references, no raw
  query metadata, separate budget exhaustion, candidate handoff, and audit minimization)
- Real CKKS tests: 2 passed on 2026-08-24 (TenSEAL context/key creation,
  encrypted dot product, trusted score decryption, reranking, and invalid input denial)
- Retrieval tests: legacy baseline has no project-level test suite
- Deletion tests: not implemented
- Frontend tests: frontend not implemented

Last run: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HP_RAG_OPENABE_ROOT=/home/chinmay/hp-rag-provider-build/openabe python -m pytest` on 2026-08-24
— 62 passed in 11.60 seconds. `python -m compileall -q hp_rag tests` and
`python -m hp_rag` also passed. The real-provider tests deliberately skip
when `HP_RAG_OPENABE_ROOT` is not configured; no mock substitutes for them.
