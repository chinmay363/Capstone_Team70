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
- Status: superseded by AD-008
- Context: OpenABE was the original planned CP-ABE provider. Charm-Crypto was
  evaluated as a Python-native alternative because the project backend is
  Python.
- Decision: Do not switch providers to Charm-Crypto. Its Windows source build
  failed during metadata generation and required native dependencies were
  unavailable. Continue with the originally planned OpenABE provider in WSL.
- Reason: A provider change requires successful setup, CP-ABE key generation,
  authorized recovery, unauthorized failure, and envelope integration—not
  merely an advertised feature list.
- Security implications: CP-ABE semantics and the envelope-encryption
  architecture remain required; no fallback is accepted.
- Research implications: No OpenABE-versus-Charm result is reported.

## AD-008 — OpenABE CP-ABE provider in WSL Ubuntu

- Date: 2026-08-24
- Status: adopted and implemented in Phase 7
- Context: The original planned provider was OpenABE. A Windows-native
  Charm-Crypto evaluation failed before a usable CP-ABE provider could be
  produced. WSL2 Ubuntu provided the supported native toolchain path.
- Decision: Select OpenABE's real CP-ABE CLI provider through
  `OpenABECommandProvider`. Keep AES-GCM as the chunk-content cipher and use
  CP-ABE exclusively to protect each random per-chunk DEK.
- Reason: This preserves ciphertext-policy semantics while avoiding direct ABE
  encryption of large document content.
- Security implications: Authority master material and issued attribute keys
  stay in a protected WSL Linux directory rather than the normal application
  database. KMA authorization is required before an applicable attribute key
  can be issued or reused. The local provider fails closed on WSL, command, or
  native-library failure. OpenABE is AGPL-3.0, which requires license review
  for any deployment beyond this research prototype.
- Research implications: Phase 7 can now measure real CP-ABE envelope overhead
  and authorization behavior. The current WSL build required documented
  compatibility adjustments for OpenABE's bundled dependencies, so results
  must state the provider build environment.
- Replaceability: The provider remains replaceable through
  `AttributeBasedEncryptionProvider`; storage orchestration does not depend on
  OpenABE types.

## AD-009 — TenSEAL-backed CKKS candidate refinement

- Date: 2026-08-24
- Status: adopted and implemented in Phase 12
- Context: Direct Microsoft SEAL has no maintained Python application binding
  in this repository. Phase 12 requires actual CKKS, not plaintext reranking.
- Decision: Use TenSEAL 0.3.17, backed by Microsoft SEAL, behind a dedicated
  trusted provider for the FAISS candidate set only.
- Security implications: FAISS receives no CKKS context or secret material.
  The provider decrypts only approximate CKKS scores inside the trusted
  boundary. CKKS is not used as a replacement for the FAISS candidate index.
- Research implications: Parameters and measured latency must accompany any
  reported result because precision and performance depend on them.
