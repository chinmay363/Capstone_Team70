# Architectural Decisions

## AD-001 — Chunk before fine-grained classification

- Date: 2026-08-23
- Status: adopted; implementation pending Phase 6
- Context: Email documents can contain portions with materially different
  sensitivity, PII, access, and retention requirements.
- Decision: Normalize and chunk a document before PII detection,
  classification, policy assignment, and encryption. Chunk identity remains
  linked to its dataset and source document.
- Reason: Authorization and deletion must apply to the smallest protected
  resource represented by the retrieval pipeline.
- Security and privacy implications: Prevents copying one broad document
  classification across all chunks. Detection quality remains subject to
  false positives and false negatives.
- Research implications: Enables chunk-level utility, privacy, and access
  measurements.

## AD-002 — Provider contracts precede security implementations

- Date: 2026-08-23
- Status: implemented in Phase 0
- Context: The project needs replaceable cryptographic, privacy, retrieval,
  and external-service implementations without scattering dependencies.
- Decision: Use abstract provider contracts for IAM, policy, KMA,
  encryption, embeddings, LLM, DP, HE, audit, and datasets.
- Reason: The contracts preserve explicit security boundaries and enable
  independent workstreams.
- Security and privacy implications: An unimplemented provider cannot be
  mistaken for an active control. Implementations must fail closed.
- Research implications: Enables controlled ablation by replacing one
  provider while leaving orchestration unchanged.

## AD-003 — Preserve the Enron baseline as a separate benchmark

- Date: 2026-08-23
- Status: adopted
- Context: A functional Enron RAG baseline already existed before HP-RAG
  refactoring.
- Decision: Retain `enron_rag/` and build the new modular backend beside it.
- Reason: Existing baseline metrics remain comparable while HP-RAG is built
  incrementally.
- Security and privacy implications: The baseline is explicitly unprotected
  and must not be used to claim HP-RAG protections.
- Research implications: It provides the baseline condition for later
  privacy/utility/performance experiments.

## AD-004 — Development KMA wraps DEKs independently of storage

- Date: 2026-08-23
- Status: implemented in Phase 3; CP-ABE extension pending Phase 7
- Context: The KMA must be distinct from document storage and must not expose
  root material to application configuration.
- Decision: Generate a unique 256-bit DEK per chunk and persist only the DEK
  wrapped by AES-GCM under a root key supplied by the KMA provider. Key records
  live behind a KMA-specific repository and are policy-bound by ID.
- Reason: This provides a real, testable per-key lifecycle now while retaining
  the CP-ABE wrapping seam for the later encryption phase.
- Security and privacy implications: An allow decision matching the recorded
  policy is required before transient DEK release. The local file root-key
  provider is not an HSM/KMS and has platform-specific file-permission limits.
- Research implications: Rotation, revocation, and destruction can be measured
  separately from CP-ABE overhead once the provider is added.

## AD-005 — Trusted preparation retains plaintext only transiently

- Date: 2026-08-24
- Status: implemented in Phase 6
- Context: Embedding, classification, and encryption require normalized
  plaintext, while persisted chunks must not.
- Decision: `DocumentIngestionService` produces transient prepared documents
  only. It normalizes, chunks, classifies, and assigns policy in memory;
  persistent representation is deferred to encrypted storage.
- Reason: This makes the required chunk-first order explicit and avoids a new
  plaintext persistence layer.
- Security and privacy implications: The trusted indexing process remains a
  sensitive boundary; protection at rest begins only once Phase 7 succeeds.
- Research implications: Per-chunk attributes and policy decisions are
  available for later access-granularity evaluation.

## AD-006 — Do not substitute KMA wrapping for CP-ABE

- Date: 2026-08-24
- Status: Phase 7 blocked
- Context: AES-GCM encrypted chunk storage is available through the existing
  KMA, but no compatible CP-ABE binding is installed or available through the
  package index in this environment.
- Decision: Keep the real AES-GCM/KMA implementation as a partial Phase 7
  result and stop before claiming CP-ABE completion.
- Reason: A root-key-wrapped DEK does not provide the required
  ciphertext-policy ABE semantics.
- Security and privacy implications: Stored chunk content is authenticated and
  encrypted at rest, but attribute-based cryptographic DEK protection is
  absent. Policy enforcement remains an application/KMA boundary.
- Research implications: No ABE performance, security, or ablation claim can
  be made until a real provider is integrated.

## AD-007 — CP-ABE provider evaluation remains reversible

- Date: 2026-08-24
- Status: no provider selected; Phase 7 blocked
- Context: OpenABE was the original planned CP-ABE provider. Charm-Crypto was
  evaluated as a Python-native alternative because the project backend is
  Python.
- Decision: Do not switch providers. Charm-Crypto v0.63 source installation
  fails during Windows package metadata generation and required native
  dependencies are unavailable. Retain OpenABE on WSL2/Ubuntu as the next
  investigated option once WSL service access is restored.
- Reason: A provider change requires successful setup, CP-ABE key generation,
  authorized recovery, unauthorized failure, and envelope integration—not
  merely an advertised feature list.
- Security implications: CP-ABE semantics and the envelope-encryption
  architecture remain required; no fallback is accepted. The provider remains
  replaceable behind the encryption/provider boundary.
- Research implications: No OpenABE-versus-Charm result is reported. A future
  evaluation may compare providers only after both are actually operational.
