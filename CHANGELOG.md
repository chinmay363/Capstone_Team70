# Changelog

## 2026-08-24 — Phase 12 TenSEAL CKKS candidate refinement

- Added real Microsoft SEAL-backed TenSEAL CKKS vector encryption, encrypted
  dot-product scoring, trusted score decryption, and candidate reranking.
- Verified locally at degree 8192 with coefficient modulus `[60,40,40,60]`:
  9.175 ms for two-vector encryption, 5.620 ms encrypted dot product, and
  0.765 ms score decryption for one two-value candidate.

## 2026-08-24 — Phase 11 query protection

- Added keyed opaque query references, separate query-budget gating,
  candidate-only FAISS handoff, and minimized audit-event metadata.

## 2026-08-24 — Phase 10 protected FAISS index

- Added a separate FAISS index for Phase 9 DP-protected embeddings only.
- Added non-content metadata, update/delete rebuild behavior, candidate-only
  retrieval, and tests for the protected boundary.

## 2026-08-24 — Phase 9 OpenDP embedding protection

- Added OpenDP vector-Laplace protection after explicit L1 clipping.
- Added adaptive privacy-level configuration, named independent privacy
  budgets, accounting, structured operation metadata, and fail-closed budget
  handling. Query and output DP remain deliberately unavailable.
- Added four Phase 9 tests.

## 2026-08-24 — Phase 8 Ollama embedding service

- Added a replaceable Ollama embedding provider and trusted embedding service.
- Externalized the embedding model, URL, and optional vector dimension.
- Added model, dimension, dataset, timestamp, and configuration provenance to
  embedding metadata; raw vectors remain transient until Phase 9 DP protection.
- Added four embedding tests. The project suite reached 49 passing tests with
  the real OpenABE provider configured.

## 2026-08-24 — Phase 7 real OpenABE CP-ABE envelope encryption

- Integrated the replaceable `OpenABECommandProvider` through the ABE provider
  boundary using the real OpenABE CP-ABE command tools in WSL Ubuntu.
- Preserved AES-GCM for each chunk body and protected each unique 256-bit DEK
  with a CP-ABE ciphertext-policy envelope.
- Kept OpenABE authority master material and issued attribute secret keys in a
  protected WSL Linux directory, outside normal application storage.
- Added integration tests for authority setup, authorized recovery,
  unauthorized denial, AES-GCM envelope recovery, independent DEKs, KMA
  authorization enforcement, revocation, and destruction. The full project
  suite reached 44 passing tests with the real provider configured.

## 2026-08-24 — Phase 7 Charm-Crypto evaluation

- Evaluated Charm-Crypto v0.63 official source after package-index variants
  were unavailable. Windows metadata generation failed before native modules
  could build.
- Confirmed missing native development tooling and WSL2 service denial.
- Retained OpenABE on WSL2/Ubuntu as the next provider investigation; no
  provider switch, mock, or CP-ABE completion claim was made.

## 2026-08-24 — Phase 7 partial AES-GCM encrypted storage

- Added per-chunk AES-GCM encrypted storage with KMA-gated unique DEKs,
  metadata AAD, and in-memory/file repositories that do not persist plaintext
  content.
- Added four encrypted-storage tests; project suite reached 39 passing tests.
- CP-ABE remains blocked because no compatible binding or service is available;
  this entry does not mark Phase 7 complete.

## 2026-08-24 — Phase 6 ingestion and chunking

- Added trusted document preparation, deterministic chunking, and
  classification-driven independent chunk policy assignment.
- Added two ingestion tests; project suite reached 35 passing tests.

## 2026-08-24 — Phase 5 Enron dataset adapter

- Added a dataset adapter registry and local JSON/JSONL Enron adapter.
- Added three dataset tests; project suite reached 33 passing tests.

## 2026-08-24 — Phase 4 data classification and PII detection

- Added deterministic per-chunk PII detection, evidence aggregation, and
  separate configurable sensitivity/privacy classification.
- Added five classification/privacy tests; project suite reached 30 passing
  tests.

## 2026-08-23 — Phase 3 KMA and key hierarchy

- Added KMA-specific master-key and protected-DEK persistence boundaries.
- Added authenticated AES-GCM wrapping, PDP-gated release, rotation,
  revocation, and destruction for per-chunk DEKs.
- Added six KMA tests; project suite reached 25 passing tests.

## 2026-08-23 — Phase 2 PIP/PDP/PEP

- Added an explicit policy information point, rule-based policy decision
  point, and fail-closed enforcement point.
- Added policy tests for access attributes and unavailable PDP behavior;
  project suite reached 19 passing tests.

## 2026-08-23 — Phase 1 IAM

- Added a fail-closed signed bearer-token IAM implementation with explicit
  user repository and IAM service boundaries.
- Added IAM issuer, TTL, and signing-key-reference configuration. Actual key
  material remains external to ordinary configuration.
- Added five IAM security tests; project suite reached 10 passing tests.

## 2026-08-23 — Phase 0 foundation

- Added the modular `hp_rag` package, domain model, provider contracts,
  environment-backed configuration, startup check, and foundation tests.
- Preserved the existing Enron baseline without altering its retrieval or
  generation behavior.
- Added project-level architecture, security, privacy, dataset, development,
  API, experiment, limitation, decision, and status documentation.
- No active encryption, IAM, policy enforcement, differential privacy, HE,
  audit persistence, or deletion behavior was introduced.
- Verified with 5 passing foundation tests, bytecode compilation, and the
  local startup check.
