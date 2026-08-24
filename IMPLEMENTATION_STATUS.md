# Implementation Status

Current Phase: 7–12 remediation
Current Status: Phase 7 is blocked on a live MinIO server; Phase 8 is implemented and real-provider verified. Phases 9–12 are remediated and verified by local integration tests.
Last Updated: 2026-08-24
Next Task: Start the installed Docker service with Windows administrator permission, run the live MinIO test, and review the resulting checkpoint before Phase 13 is considered.

## Remediation state

The protected runtime composes IAM, PIP/PDP/PEP, signed authorization
capabilities, KMA, mandatory CP-ABE storage, Ollama embeddings, OpenDP,
attested FAISS vectors, query minimization, and TenSEAL CKKS refinement.
`ProtectedRuntimeFactory` rejects protected mode unless MinIO, OpenABE,
Ollama, TenSEAL, injected secret material, and an embedding dimension are
configured. The ordinary startup check refuses protected mode rather than
reporting it ready without those controls.

### Phase 7 — ABE, AES-GCM, and encrypted storage

Status: BLOCKED — OpenABE is verified; live MinIO validation is blocked by the local Docker service.

- AES-GCM uses one random 256-bit DEK per chunk. KMA accepts only a short-lived,
  signed PEP authorization capability, never a caller-created `PolicyDecision`.
- CP-ABE is mandatory in protected mode. The storage service derives OpenABE
  policy expressions and user attributes from policy-assigned chunk attributes
  and the signed IAM/PEP capability.
- `MinioEncryptedChunkRepository` persists encrypted records only; in-memory
  and file repositories remain development/test implementations.
- Real-provider verification: the Ubuntu/WSL suite passed all five OpenABE
  tests with `HP_RAG_OPENABE_ROOT=/home/chinmay/hp-rag-provider-build/openabe`.
  Native Linux dispatch invokes `bash` directly; Windows-hosted Python still
  dispatches through `wsl.exe`.
- `test_minio_integration.py` is a separate opt-in real-server test. It writes
  and reads a real object, verifies opaque CP-ABE DEK preservation plus
  lifecycle/version metadata, and inspects the object to reject plaintext
  content, a plaintext DEK, ABE root material, and KMA root material.
- Current blocker: Docker Desktop is installed but `com.docker.service` is
  stopped. Windows denied starting that service for the current user, and no
  standalone MinIO server is installed or running. No in-memory substitution
  was used.

### Phase 8 — Ollama embeddings

Status: IMPLEMENTED — runtime composition, unit coverage, and real Windows-host Ollama verification pass.

- `OllamaEmbeddingProvider` is selected by protected runtime composition.
- The deterministic HTTP-fake tests remain. `test_ollama_integration.py` is an
  explicitly marked real-service smoke test; `test_composition.py` verifies
  protected runtime composition selects `OllamaEmbeddingProvider`.
- The Windows-host verification used the already-installed, explicitly
  configured `llama3.2:1b` model. `/api/tags` confirmed that model, `/api/embed`
  returned one finite 2048-dimensional vector, and the provider test passed.
  No model was downloaded or changed, and WSL was not used for Ollama.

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

- Windows regression: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`:
  70 passed, 7 skipped.
- Windows Ollama integration: `tests/test_ollama_integration.py`: 1 passed.
- Ubuntu/WSL OpenABE suite: 5 passed.
- `python -m compileall -q hp_rag tests`: passed.
- `python -m hp_rag`: passed in non-protected development mode.
- Installed/imported providers: FAISS 1.15.0, OpenDP, TenSEAL 0.3.17, and
  MinIO 7.2.20.

## Known limitations

- Live MinIO verification is blocked only by the stopped Docker Windows
  service and unavailable standalone MinIO executable described above.
- The full Ubuntu/WSL suite is not installed: its Python environment lacks
  TenSEAL, OpenDP, and FAISS. This does not affect the separately verified
  OpenABE suite.
- There is no HTTP API, generation, audit-chain, deletion, or frontend phase.
- The local KMA root-key provider remains a development-only provider.

Phase 13 must not start until the Phase 7 MinIO validation is performed and
reviewed.
