# Implementation Status

Current Phase: 7–12 remediation
Current Status: Phase 7 and Phase 8 remain externally blocked; Phases 9–12 are remediated and verified by local integration tests.
Last Updated: 2026-08-24
Next Task: Review the remediation checkpoint and provide OpenABE, MinIO, and Ollama prerequisites before Phase 13 is considered.

## Remediation state

The protected runtime composes IAM, PIP/PDP/PEP, signed authorization
capabilities, KMA, mandatory CP-ABE storage, Ollama embeddings, OpenDP,
attested FAISS vectors, query minimization, and TenSEAL CKKS refinement.
`ProtectedRuntimeFactory` rejects protected mode unless MinIO, OpenABE,
Ollama, TenSEAL, injected secret material, and an embedding dimension are
configured. The ordinary startup check refuses protected mode rather than
reporting it ready without those controls.

### Phase 7 — ABE, AES-GCM, and encrypted storage

Status: BLOCKED — implementation complete; real-provider verification unavailable.

- AES-GCM uses one random 256-bit DEK per chunk. KMA accepts only a short-lived,
  signed PEP authorization capability, never a caller-created `PolicyDecision`.
- CP-ABE is mandatory in protected mode. The storage service derives OpenABE
  policy expressions and user attributes from policy-assigned chunk attributes
  and the signed IAM/PEP capability.
- `MinioEncryptedChunkRepository` persists encrypted records only; in-memory
  and file repositories remain development/test implementations.
- Current blocker: WSL returns `E_ACCESS_DENIED`; therefore the five real
  OpenABE tests skipped. No MinIO server is configured for a live smoke test.

### Phase 8 — Ollama embeddings

Status: PARTIAL — runtime composition and unit coverage are complete; live Ollama verification is unavailable.

- `OllamaEmbeddingProvider` is selected by protected runtime composition.
- The deterministic HTTP-fake tests remain, and `test_ollama_integration.py`
  is an explicitly marked real-service smoke test.
- Current blocker: no configured local embedding model/service; the smoke test skipped.

### Phase 9 — OpenDP embedding protection

Status: IMPLEMENTED.

- Privacy-level configuration now controls each operation's clipping bound,
  sensitivity, and epsilon. The pure OpenDP Laplace mechanism reports and
  consumes delta `0.0` even if a budget has delta capacity.
- The privacy service creates the canonical operation metadata and produces a
  signed `ProtectedEmbedding` attestation for the vector-index boundary.

### Phase 10 — protected FAISS candidate retrieval

Status: IMPLEMENTED.

- FAISS accepts only a `ProtectedEmbedding` whose privacy-service attestation
  verifies; a raw embedding with a caller-supplied metadata marker is denied.
- Version replacement and explicit lifecycle synchronization remove inactive
  vectors from the active index.

### Phase 11 — query protection

Status: IMPLEMENTED with a constrained threat boundary.

- The HMAC query reference is used for correlation and minimized audit data.
  It is not query encryption, semantic confidentiality, or differential privacy.
- Raw query text and its embedding remain transient in the trusted retrieval
  process. The transient query vector reaches FAISS and then CKKS refinement;
  no raw query text is persisted by these services. Query budgets remain
  independent and are used only when a query-DP mechanism is configured.

### Phase 12 — CKKS candidate refinement

Status: IMPLEMENTED.

- `TenSEALCKKSProvider` conforms to `HomomorphicEncryptionProvider`.
  `SecureRetrievalService` sends FAISS candidate IDs and their DP-protected
  vectors through encrypted CKKS dot-product refinement before returning ranked
  candidate IDs. FAISS has no CKKS context or secret-key material.
- CKKS representations are ephemeral for the candidate set; they are not
  persisted. Index lifecycle removal excludes them on subsequent retrieval.

## Verification

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`: 68 passed, 6 skipped.
- `python -m compileall -q hp_rag tests`: passed.
- `python -m hp_rag`: passed in non-protected development mode.
- Installed/imported providers: FAISS 1.15.0, OpenDP, TenSEAL 0.3.17, and
  MinIO 7.2.20.

## Known limitations

- OpenABE and Ollama real-service tests need their external local prerequisites.
- MinIO repository behavior is covered by a deterministic client double, not a
  live MinIO server in this environment.
- There is no HTTP API, generation, audit-chain, deletion, or frontend phase.
- The local KMA root-key provider remains a development-only provider.

Phase 13 must not start until the Phase 7 and Phase 8 external validations are
performed and reviewed.
