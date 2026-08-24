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
- Retrieval tests: legacy baseline has no project-level test suite
- Deletion tests: not implemented
- Frontend tests: frontend not implemented

Last run: `python -m pytest` on 2026-08-24 — 35 passed in 2.28 seconds.
`python -m compileall -q hp_rag tests` and `python -m hp_rag` also passed.
