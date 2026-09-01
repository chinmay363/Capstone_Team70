# Implementation Status

Current Phase: Phase 21 stagewise E0-E5 debugging and real N=30 Enron measurement
Current Status: Phases 0-22 remain preserved. Four real defects in the Phase 21 stagewise experiment path (experiments/hp_rag/workload.py, evaluation/stagewise/runner.py, hp_rag/retrieval/dense/ollama.py) were found and fixed this session; a full real-provider Enron N=30/seed=42 E0-E5 run now reports COMPLETED at every stage with no BLOCKED artifacts. An embedding-DP epsilon sweep (1/5/20/50/100/250) was run and a follow-up TEST-ONLY diagnostic (scripts/diagnostics/dp_normalization_diagnostic.py) confirmed the E2 recall collapse is a genuine DP-mechanism/embedding-geometry limitation, not an implementation defect (double perturbation and missing FAISS normalization were both empirically ruled out as the cause); this is now documented as a measured limitation (AD-014) rather than patched. FinanceBench N=30 E0-E3 completed under the earlier fixes; FinanceBench E4/E5 remain BLOCKED from before the credential fix and have not yet been rerun.
Last Updated: 2026-09-01
Last Verified: 2026-09-01 real-provider Enron N=30/seed=42 E0-E5 stagewise run (all COMPLETED; syntax-checked with ast.parse only, automated test suite not re-run from this session -- see TEST_STATUS.md); 2026-09-01 dp_normalization_diagnostic.py run (real Ollama embeddings, real OpenDP/FAISS classes, retrieval-only)
Next Task: Rerun FinanceBench E4/E5 under the fixed credential path; run the local pytest suite to confirm no regression from this session's fixes; optionally prototype an L2-bounded (Gaussian) DifferentialPrivacyProvider as a separately scoped experiment if better E2-E5 utility at a defensible epsilon is later required (see AD-014, RESEARCH_NOTES.md).

## DP epsilon sweep and recall-collapse diagnostic — 2026-09-01

Status: Investigation complete; documented as a measured limitation, no code
changed.

- Completed work: ran the embedding-DP epsilon sweep (1/5/20/50/100/250) on
  Enron E2 (`results/stagewise/eps-sweep/`); built and ran a TEST-ONLY,
  retrieval-only diagnostic (`scripts/diagnostics/dp_normalization_diagnostic.py`)
  against the real Enron N=30 manifest to test whether the recall collapse
  was an implementation defect (double perturbation, missing
  `FaissProtectedVectorIndex` L2 normalization, or a separate
  sensitivity/clipping-bound bug) rather than a genuine mechanism/utility
  tradeoff.
- Files changed: `scripts/diagnostics/dp_normalization_diagnostic.py`
  (new, TEST-ONLY). No production `hp_rag`/`experiments` code was modified.
- Tests completed: the diagnostic script itself is the test instrument; it
  was run successfully end-to-end against real Ollama embeddings and the
  real `OpenDPEmbeddingPrivacyProvider`/`FaissProtectedVectorIndex` classes.
  The project's automated test suite was not affected and was not re-run
  for this investigation specifically (see `TEST_STATUS.md`).
- Known issues: `FaissProtectedVectorIndex` still lacks L2 normalization
  (confirmed real but non-causal for the current collapse; tracked in
  `LIMITATIONS.md`). No epsilon has been identified that restores full
  retrieval utility at a defensible privacy level under the current
  mechanism.
- Remaining work: optionally prototype an L2-bounded (Gaussian/analytic
  Gaussian) `DifferentialPrivacyProvider` as a separately scoped experiment;
  optionally add L2 normalization to `FaissProtectedVectorIndex` for
  robustness (inside `OpenDPEmbeddingPrivacyProvider.protect_embedding()`
  before attestation, since `ProtectedEmbeddingAttestor` signs over the
  exact protected vector values).
- Next action: see "Next Task" above. See `EXPERIMENTS.md` "Embedding-DP
  epsilon sweep" / "DP recall-collapse diagnostic", `PRIVACY.md`,
  `LIMITATIONS.md`, `RESEARCH_NOTES.md`, and `ARCHITECTURAL_DECISIONS.md`
  AD-014 for the full evidence and reasoning.

## Stagewise Phase 21 bug fixes and real N=30 Enron measurement — 2026-09-01

Status: Four real defects found and fixed in the Phase 21 stagewise experiment
path. No security or privacy layer was disabled, mocked, or bypassed to work
around any of them. Enron N=30/seed=42 E0-E5 all now report `COMPLETED` with
real provider measurements (previously only E0-E3 could complete; E4/E5 were
BLOCKED). FinanceBench N=30 E0-E3 also completed under the same fixes; E4/E5
for FinanceBench were still BLOCKED (pre-fix) as of the last observed run and
have not yet been rerun.

- **Ollama embedding truncation bug**: `hp_rag/retrieval/dense/ollama.py` sent
  `"truncate": false` to the `/api/embed` request, which silently rejected any
  input exceeding the model's context window instead of truncating it.
  Corrected to `"truncate": true` (payload and recorded metadata string).
  `baselines/common/embeddings.py` had the same defect and was corrected the
  same way. `tests/unit/test_embeddings.py` was updated to assert `true`.
- **Reporting glob bug**: `evaluation/stagewise/runner.py`'s
  `refresh_reports()` globbed `E*.json`, which also matched sibling files such
  as `E1_provider_measurements.json` and crashed `reporting._row()` (it
  requires a `dataset` key on every matched artifact). Narrowed the glob to
  `E[0-5].json`.
- **Hardcoded DP privacy budgets sized for an earlier small smoke test**:
  `experiments/hp_rag/workload.py` created both the embedding-DP and
  output-DP `PrivacyBudgetManager`s with a fixed total of `10.0`. One
  `protect()` call consumes `epsilon` per chunk/answer, so any workload above
  10 items exhausted the budget mid-run (observed as
  `PrivacyBudgetExhaustedError` at N=30). Both totals are now sized to the
  actual workload: `len(chunks) * epsilon` for embedding,
  `len(workload) * epsilon` for output.
- **Single IAM token issued before the entire N-item protected loop**:
  `run_real_variant()` issued one `HMACTokenCodec` bearer token (5-minute TTL)
  before iterating the workload, then reused that same token for every item's
  `context.reconstruct()`/`generation.generate()` call. E1-E3 never generate,
  so this defect was invisible until E4/E5 (which add real Ollama generation,
  observed at roughly 13-19 s/item) ran long enough for the original token to
  expire partway through a 30-item loop, surfacing as `AuthenticationError:
  Credential has expired.` and a `BLOCKED` artifact for the entire stage.
  Fixed by re-issuing a fresh token immediately before each protected-path
  item, mirroring how a real client refreshes an expiring credential. This
  fix is scoped to the Phase 21 stagewise experiment adapter only; it does
  not change production `HMACTokenCodec`/IAM TTL configuration or behavior.
- **Embedding-DP epsilon hardcoded and miscalibrated for this embedding
  space**: `EmbeddingPrivacyConfiguration(1.0, 0.0, 1.0, 1.0)` was hardcoded
  in `experiments/hp_rag/workload.py`, which both violates the project's own
  configuration rule (never hard-code epsilon; DEVELOPMENT.md/SECURITY.md
  Section 53 of the master spec) and hid a measured miscalibration. Measuring
  this project's actual bge-base-en-v1.5 output
  (`index/stagewise_enron_e0/enron_embeddings.npy`, 500 vectors, 768
  dimensions) found L2 norm exactly 1.0 (the model normalizes it) but L1 norm
  approximately 21.5. With `clipping_bound=1.0`, every embedding was L1-clipped
  to roughly 1/21.5 of its true magnitude before Laplace noise of scale
  `sensitivity / epsilon = 1.0` was added independently to each of the 768
  dimensions -- mean per-dimension noise magnitude approximately 700x the mean
  per-dimension clipped-signal magnitude. This is the measured cause of the E2
  retrieval collapse (recall@k 1.0 -> 0.167) and its propagation into E3-E5;
  the DP mechanism itself is applying pure epsilon-DP correctly, epsilon=1.0 is
  simply far too strict for a 768-dimension vector-Laplace release at this
  embedding scale. Because `sensitivity` is kept equal to `clipping_bound` in
  this configuration, only `epsilon` changes the noise-to-signal ratio;
  `clipping_bound` alone does not. `HP_RAG_EMBEDDING_DP_EPSILON` and
  `HP_RAG_OUTPUT_DP_EPSILON` environment variables now override the epsilon
  defaults (still `1.0` unless set) so an epsilon sweep can be run without
  editing code. These are distinct from the existing production
  `HP_RAG_DP_OUTPUT_EPSILON`/`HP_RAG_DP_OUTPUT_BUDGET_EPSILON` variables that
  configure `ProtectedRuntimeFactory`'s generation path -- see DEVELOPMENT.md.
  See `PRIVACY.md` and `EXPERIMENTS.md` for the full derivation and a
  recommended sweep procedure.

Real Enron N=30/seed=42 stagewise measurements (Windows host,
`qwen2.5:7b-instruct` generation, `bge-base-en-v1.5-gguf` embeddings via
Ollama, real OpenABE/MinIO/TenSEAL/OpenDP providers,
`HP_RAG_EMBEDDING_DP_EPSILON`/`HP_RAG_OUTPUT_DP_EPSILON` left at the pre-fix
default of `1.0`):

| Stage | recall@k | MRR | nDCG | answer EM | answer token F1 | DP budget consumed | mean end-to-end latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 1.0 | 0.967 | 0.975 | 0.133 | 0.648 | n/a | 2.06 s |
| E1 | 1.0 | 0.967 | 0.975 | n/a (no generation) | n/a | n/a | n/a |
| E2 | 0.167 | 0.091 | 0.109 | n/a | n/a | 30.0 | n/a |
| E3 | 0.2 | 0.065 | 0.098 | n/a | n/a | 30.0 | n/a |
| E4 | 0.133 | 0.073 | 0.088 | 0.0 | 0.052 | 60.0 | 14.12 s |
| E5 | 0.2 | 0.064 | 0.097 | 0.0 | 0.074 | 60.0 | 13.37 s |

E1-E3 never invoke generation by design (only `baseline_abe_dp_he_pprg`/E4 and
`full_hp_rag`/E5 do), so their answer metrics are correctly `NOT_MEASURED`,
not zero. The DP budget figures match the fix above exactly: E2/E3 consumed
30.0 (30 chunks x epsilon 1.0 embedding budget); E4/E5 consumed 60.0 (the same
30.0 embedding budget plus a separate 30.0 output-privacy budget for the 30
generated answers).

Files changed: `hp_rag/retrieval/dense/ollama.py`,
`baselines/common/embeddings.py`, `tests/unit/test_embeddings.py`,
`evaluation/stagewise/runner.py`, `experiments/hp_rag/workload.py`.

Verification: **no automated test suite was run against these fixes from this
session's environment** -- the shell used to inspect and patch the repository
in this session does not carry the project's Python virtual environment, so
each fix was syntax-checked with `ast.parse` only, and correctness was
confirmed operationally by the real Enron N=30 E0-E5 run completing without
errors and with internally consistent DP-budget arithmetic. This entry does
**not** claim the pytest suite passes. The user should run (at minimum)
`python -m pytest tests/evaluation/test_enron_and_workload_branches.py
tests/evaluation/test_ablations.py -q`, and ideally the full suite, before
treating this as a stable checkpoint. See `TEST_STATUS.md`.

Known issues / remaining work:

- FinanceBench E4/E5 have not been rerun under the credential fix (the fix is
  dataset-agnostic, applying to both datasets through the same
  `run_real_variant()`, but no confirming FinanceBench E4/E5 run has been
  observed yet).
- The embedding-DP epsilon=1.0 default still collapses retrieval recall for
  both datasets; no epsilon-sweep result has been recorded yet to identify a
  usable operating point. See `EXPERIMENTS.md` "Recommended embedding-DP
  epsilon sweep".
- The module-benchmark live mode (`evaluation.stagewise.module_benchmark
  --mode live`) still has no `--live-adapter` factory implemented anywhere in
  the repository; it remains unusable beyond `--mode fixture`.

## Dataset-agnostic retrieval and FinanceBench upgrade — 2026-08-30

Status: IMPLEMENTED and ordinary-regression verified; no FinanceBench generation accuracy is claimed.

- Added a richer `DatasetAdapter` contract, descriptive-versus-security source
  metadata separation, `FinanceBenchDatasetAdapter`, evidence-page ingestion,
  optional `pypdf` page extraction, adapter-specific citations, and a stable
  adapter-driven handoff to the existing protected continual-ingestion path.
- `TextChunker` now preserves paragraph blocks where source text supplies
  them, while retaining configurable word windows/overlap and copying source
  metadata to protected chunks without mixing it with policy/key fields.
- Added `BM25LexicalIndex`, backed by the already-present `rank_bm25`
  dependency. It holds tokenized content in the trusted process only, exposes
  no persistence/restore API, and is removed on protected deletion or document
  supersession. It is rebuilt by controlled ingestion after a restart.
- Added generic `RetrievalScope`/`MetadataPredicate`, RRF fusion with dense,
  lexical, and fused ranks, and a second RRF after existing TenSEAL CKKS
  refinement. CKKS still receives only DP-attested dense vectors.
- `ContextReconstructionService` still performs the only authorization and
  KMA-mediated decryption handoff. `AuthorizationSafeReranker` and
  `AuthorizationSafeCalculator` reject any input that is not exactly the
  authorization-approved chunk sequence. The cross-encoder is optional,
  local-files-only, and has explicit strict/fallback behavior. The calculator
  service is feature-flagged; no automatic LLM planner is currently enabled.
- Added FinanceBench global/document-scoped scoring and seven retrieval
  ablation configurations. Metrics artifacts omit question text, answers,
  context, tokens, vectors, and secrets.
- Added `REVISED_ARCHITECTURE.md`, `DATASET_ADAPTERS.md`,
  `HYBRID_RETRIEVAL.md`, and `FINANCEBENCH_EVALUATION.md`.
- Verification: targeted new/affected tests **50 passed** before the provider
  replacement; the real `NyuB/openABE-tools` CP-ABE envelope suite **5 passed
  in 45.04s**; full regression with that image enabled: **159 passed, 3
  expected MinIO/Ollama provider opt-in skips**. No plaintext or mock fallback
  was used. MinIO/Ollama live tests remain opt-in and were not run in this
  session.
- FinanceBench local smoke: supplied-evidence-page corpus (`168` documents),
  global BM25-only retrieval, `N=2`, no embedding model or generator invoked:
  Recall@10 **0.0**. This is a wiring smoke only, not a benchmark result and
  not an answer-accuracy measurement.

## Local protected demo bootstrap — 2026-08-26

Status: IMPLEMENTED and locally integration-tested.

- Added `python -m hp_rag.api bootstrap`, `bootstrap-users`, and `serve`.
  The launcher requires `HP_RAG_LOCAL_DEMO=true` and development/local-demo
  environment, binds only to loopback, loads/generates ignored local secrets,
  composes the existing real-provider `ProtectedRuntimeFactory`, and starts
  `FrontendHttpApplication` with graceful Ctrl+C shutdown.
- Added atomic local prototype persistence for non-password IAM attributes and
  assigned policies, existing lifecycle journals, and an optional snapshot of
  only DP-protected FAISS vectors plus non-content vector metadata. Passwords are supplied interactively and stored only as
  PBKDF2-HMAC verifiers with random salts; runtime keys are cryptographically
  random ignored files and are never printed. MinIO credentials remain injected
  through process environment, not these files.
- The local demo uses the existing IAM bearer codec, PIP/PDP/PEP capability
  path, KMA, CP-ABE/AES-GCM MinIO storage, OpenDP, FAISS, TenSEAL, context
  reconstruction, generation/PPRG, deletion, continual-learning, and audit
  abstractions. No local login success conveys content authorization.
- New HTTP integration coverage exercises bootstrap, login/token issuance,
  admin ingest, authorized query/citation, PEP-backed restricted-user denial,
  admin deletion, post-delete safe response, and authorized minimized audit
  access. External cryptographic/provider boundaries retain their existing
  separate real-provider tests.

## Final compliance audit — 2026-08-26

`COMPLIANCE_AUDIT.md` is the authoritative final requirement trace. It verifies
the integrated protected path, all Phase 0–22 statuses, provider authenticity,
experiment integrity, privacy/security claim boundaries, and repository hygiene.

- The HTTP adapter now treats only `POST /auth/login` as unauthenticated;
  every other allow-listed route still requires a bearer credential. A focused
  test verifies that login can reach the injected verifier without creating an
  unauthenticated protected route.
- The preserved plaintext baseline no longer carries an unused no-op privacy
  hook or claims that HP-RAG layers can be enabled within its retrieval path.
  Its historical artifacts were not altered and its core retrieval/generation
  behavior remains non-private.
- Final ordinary Windows regression: **134 passed, 8 expected opt-in skips**.
  Final live provider checks: MinIO **1 passed**, Ollama embedding/generation
  **2 passed**, and Windows-host Python through WSL OpenABE **5 passed**.
  Python compilation and normal startup passed; frontend typecheck, lint, and
  production build passed.

## Remediation state

The protected runtime composes IAM, PIP/PDP/PEP, signed authorization
capabilities, KMA, mandatory CP-ABE storage, Ollama embeddings, OpenDP,
attested FAISS vectors, query minimization, and TenSEAL CKKS refinement.
`ProtectedRuntimeFactory` rejects protected mode unless MinIO, OpenABE,
Ollama embedding and generation models, independently configured output-DP
budgeting, TenSEAL, injected secret material, and an embedding dimension are
configured. The ordinary startup check refuses protected mode rather than
reporting it ready without those controls.

### Phase 7 — ABE, AES-GCM, and encrypted storage

Status: IMPLEMENTED — OpenABE and the live MinIO encrypted-record repository are verified.

- AES-GCM uses one random 256-bit DEK per chunk. KMA accepts only a short-lived,
  signed PEP authorization capability, never a caller-created `PolicyDecision`.
- CP-ABE is mandatory in protected mode. The storage service derives OpenABE
  policy expressions and user attributes from policy-assigned chunk attributes
  and the signed IAM/PEP capability.
- `MinioEncryptedChunkRepository` persists encrypted records only; in-memory
  and file repositories remain development/test implementations.
- Real-provider verification: the Ubuntu/WSL suite passed all five OpenABE
  tests with `HP_RAG_OPENABE_IMAGE=hp-rag-openabe-tool:local`.
  Native Linux dispatch invokes `bash` directly; Windows-hosted Python still
  dispatches through `wsl.exe`.
- `test_minio_integration.py` is a separate opt-in real-server test. It writes
  and reads a real object, verifies opaque CP-ABE DEK preservation plus
  lifecycle/version metadata, and inspects the object to reject plaintext
  content, a plaintext DEK, ABE root material, and KMA root material.
- Real MinIO verification passed against the Windows local `hp-rag-minio`
  container: **1 passed**. The test used environment configuration and a
  dedicated test bucket, then removed its unique test object.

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

### Phase 13 — chunk-level authorization and context reconstruction

Status: IMPLEMENTED.

- `ContextReconstructionService` authenticates the supplied credential with
  IAM, rejects a request whose supplied user differs from the authenticated
  identity, and consumes only CKKS-refined candidates.
- For every candidate it resolves non-content encrypted-record metadata,
  resolves the assigned policy from an injected repository, executes
  PIP/PDP/PEP, and decrypts only after the resulting signed grant reaches KMA.
  Candidate retrieval itself conveys no authorization.
- Missing metadata/policy, policy denial, wrong dataset scope/purpose/role/
  department/clearance, and inactive lifecycle status produce no context for
  that candidate. KMA, CP-ABE, and authenticated-decryption failures propagate
  rather than falling back to plaintext.
- `ProtectedRuntimeFactory` now fails closed without an injected
  `PolicyRepository`; it exposes `context_reconstruction` alongside protected
  retrieval.

### Phase 14 — Ollama generation

Status: IMPLEMENTED.

- `GenerationService` has no raw-context entry point. It calls the existing
  context-reconstruction boundary with the IAM credential and query vector, so
  Ollama receives only chunks that independently passed PIP/PDP/PEP and
  KMA-backed decryption.
- `OllamaLLMProvider` calls local `/api/generate` with a non-streaming request,
  validates configuration and response shape, and fails closed on service,
  model, transport, or decoding errors. It neither persists nor logs context
  plaintext or secrets.
- Each generated result carries citations containing dataset, document ID,
  chunk ID, chunk index, and version from the authorized chunks actually sent.
  An empty authorized context returns the safe `I don't know.` response without
  invoking the model.
- The explicitly opt-in Windows-host test used the existing `llama3.2:1b`
  service and passed (`test_ollama_generation_integration.py`: **1 passed**).

### Phase 15 — privacy-preserving response generation and output privacy

Status: IMPLEMENTED.

- `GenerationService` now passes every model result through
  `ResponsePrivacyService` before it can return. The service verifies that its
  citations exactly match active chunks reconstructed by Phase 13, so neither
  caller data nor unauthorized/deleted provenance can enter the final result.
- `OutputSanitizer` runs bounded iterative checks. It redacts PII indicators,
  removes reflected source labels, and blocks secret-value disclosures,
  extraction-style output, malformed responses, and outputs exceeding the
  configured maximum. Failures contain no generated plaintext.
- `OpenDPOutputPrivacyProvider` implements the separate output-DP mechanism:
  Boolean randomized response on the final release/abstain decision. The output
  budget and epsilon are distinct from embedding accounting; a DP abstention
  clears citations. This mechanism is documented as a disclosure-decision
  guarantee, not DP for arbitrary response semantics.
- `HP_RAG_OUTPUT_PRIVACY_MAX_ITERATIONS`,
  `HP_RAG_OUTPUT_PRIVACY_MAX_RESPONSE_CHARACTERS`,
  `HP_RAG_DP_OUTPUT_EPSILON`, and `HP_RAG_DP_OUTPUT_BUDGET_EPSILON` configure
  the bounded mechanism. Protected composition refuses an output budget that
  cannot fund one configured operation.
- The opt-in Windows-host Ollama smoke exercised `/api/generate` plus PPRG and
  the OpenDP output release gate using the existing `llama3.2:1b` model:
  **1 passed**.

### Phase 16 — monitoring and audit

Status: IMPLEMENTED.

- `AuditService` admits only structured, privacy-minimized scalar metadata and
  HMAC-pseudonymizes actors and resource identifiers. It rejects content,
  prompts, responses, credentials, DEKs, key material, embeddings, vectors,
  and other secret-bearing fields before persistence.
- `AuditIntegrityService` appends canonical SHA-256 hash-chain records to the
  configured audit repository. It validates the entire existing chain before
  each append and before an audit read; modification is detectable but the
  local file repository is not claimed immutable.
- `ObservabilityService` writes durable audit evidence first and keeps separate
  non-content operational counters. Protected composition injects it into IAM,
  PIP/PDP/PEP enforcement, KMA lifecycle operations, encrypted storage,
  retrieval/context reconstruction, output-DP budgets/PPRG, and generation.
- Events cover identity success/failure, authorization allows/denials, KMA key
  creation/request/release/rotation/revocation/destruction, encrypted ingest/
  decrypt, retrieval and reconstruction outcomes, output controls and DP
  budget consumption/blocking, generation outcomes, and storage/provider
  failures. KMA lifecycle revocation/destruction supplies the available
  deletion/unlearning-related evidence.
- `AuditAccessService` uses the existing IAM and PEP boundary for audit reads,
  verifies the chain, and records the read itself; it does not create an
  unauthenticated audit-data path.

### Phase 17 — deletion and verifiable unlearning

Status: IMPLEMENTED.

- `DeletionService` authenticates the requester through IAM, confirms dataset
  scope, authorizes every current encrypted chunk through PIP/PDP/PEP before
  making changes, and persists a non-content operation record for safe retry.
- It revokes per-chunk KMA keys before removing mutable representations, then
  removes DP-protected FAISS entries (the only current HE candidate references),
  deletes encrypted records from the configured repository, removes
  unreferenced assigned policies, and destroys wrapped DEKs. This deliberate
  fail-closed ordering can leave ciphertext after a partial failure, but never
  leave it decryptable.
- `DeletionVerificationResult` checks encrypted-record/metadata absence,
  FAISS and derived HE-reference absence, policy cleanup, key destruction, and
  the documented absence of persistent caches or continual-learning buffers.
  The operation record and audit trail are accountability evidence and exclude
  plaintext chunks, request reasons, DEKs, and root/ABE secrets.
- Repeated deletion returns the prior non-content result safely. Interrupted
  work remains `deleting`, emits a structured failure audit event, and retries
  idempotently from durable operation state.

### Phase 18 — continual learning

Status: IMPLEMENTED.

- `ContinualLearningService` is the single protected corpus/index evolution
  boundary. It reuses document normalization/chunking/classification/policy
  assignment, IAM authentication, PIP/PDP/PEP authorization, KMA-backed
  encryption, embedding, OpenDP protection, attested FAISS insertion, and
  the existing audit service. It does not perform LLM fine-tuning or claim
  model-weight continual learning.
- Chunk identities are version-scoped. Before an addition or update mutates
  representations, a durable non-content version gate is put in `updating`.
  Context reconstruction refuses every candidate for that document until the
  new version is fully encrypted, DP-protected, indexed, and activated.
- On replacement the predecessor key is revoked before its FAISS entry,
  ciphertext/metadata, and unreferenced policy are removed, then the wrapped
  DEK is destroyed. Only then is the new version eligible for authorized
  context. A partial operation therefore fails closed and may be retried with
  the same request ID; it cannot expose old or staged content.
- Version and operation journals contain only identifiers, policy/key
  references, version numbers, lifecycle state, and error type—never chunks,
  embeddings, DEKs, or source content. A completed reingestion can explicitly
  release the prior completed-deletion hold; the old deletion request itself
  can no longer be replayed against the reingested document.

### Phase 19 — Next.js frontend

Status: IMPLEMENTED — frontend, backend API, and production-build verification are complete.

- Added a responsive light-only Next.js/TypeScript application with distinct
  login, user query, and administrator lifecycle/audit/security-summary views.
  The frontend has no dark-mode path and stores a bearer credential only in
  session storage for the same-origin proxy.
- Added the dependency-injected Python `FrontendApiService` and
  `FrontendHttpApplication`. The allow-listed API delegates to IAM, PEP,
  generation, protected continual learning, deletion, monitoring, and an
  optional AuditAccessService adapter; it never moves a security decision to
  Next.js or exposes internal protected representations.
- Admin document addition/reprocessing uses `ContinualLearningService`; delete
  uses `DeletionService`; lifecycle/audit/monitoring/key views use sanitized,
  backend-authorized summaries. A missing login/audit adapter fails closed.
- The browser API client now treats JSON responses as untrusted: an endpoint
  supplies a structural decoder before its response can be used as a typed
  value. Error envelopes are checked independently, so malformed successful
  responses fail safely rather than crossing the UI boundary as trusted data.

### Phase 20 — Baseline RAG

Status: IMPLEMENTED — the standalone plaintext Enron baseline and its
reproducibility controls, cached-artifact validation, real embedding/index
construction, and real retrieval are verified. The configured canonical
generation model remains an explicitly documented external-provider limitation.

- The preserved `enron_rag/` remains a non-private experimental control. It
  has no HP-RAG imports and does not use HP-RAG IAM, ABE/KMA, encrypted
  storage, DP, HE/CKKS, PPRG, authorization, or deletion paths.
- `EvaluationMetric`, `EvaluationResult`, and `EvaluationSuite` provide
  structured Recall@K, Precision@K, MRR, NDCG, Exact Match, token F1,
  threshold accuracy, retrieval/generation/end-to-end latency, CPU time, and
  explicit NOT_APPLICABLE results for unavailable grounding/memory metrics.
  `analyze_results.py` derives the same measures from old results read-only.
- New normalization, indexing, and evaluation runs write source/configuration
  metadata and reject accidental overwrite by default. Baseline data, index,
  and result locations can be configured independently through
  `ENRON_BASELINE_*_DIR`.
- The cached corpus/index validator confirmed 73,772 emails and 768-dimensional
  FAISS/BM25 artifacts. A real two-document BGE embedding/FAISS build and a
  real hybrid retrieval smoke passed without modifying historical artifacts.
- `qwen2.5:7b-instruct` is the documented canonical generator and is absent.
  The explicitly named `llama3.1:latest` smoke reached local Ollama but failed
  because the host exposed 896.3 MiB RAM for a model requiring 4.8 GiB. No
  alternate-model result was retained or presented as canonical.

### Phase 21 — Ablation studies

Status: IMPLEMENTED — immutable configuration/isolation controls and a bounded
real-provider Enron execution for every protected condition are verified.

- `hp_rag.experiments` defines `baseline`, `baseline_abe`,
  `baseline_abe_dp`, `baseline_abe_dp_he`, and `full_hp_rag`, each with an
  exact enabled/disabled layer list, components, execution boundary, and
  deterministic SHA-256 configuration fingerprint.
- Intermediate conditions are experiment-adapter-only and reuse named existing
  providers. They cannot compose through `ProtectedRuntimeFactory`; the normal
  application and factory both reject `HP_RAG_ABLATION_VARIANT`.
- Result artifacts are append-only and accept only structured metrics plus
  numeric non-content per-query records. A metric that requires a disabled
  layer cannot be marked AVAILABLE; unavailable/insufficient measurements are
  explicit rather than fabricated.
- The bounded Phase 21 baseline condition read the existing `latency_clean`
  result without changing it (EnronQA dev, n=100). The source hash and standard
  retrieval/answer/latency values are retained in `EXPERIMENTS.md`; privacy,
  security, and unavailable performance measures are correctly marked. It was
  not rerun or reinterpreted.
- A real seeded EnronQA development slice (`n=2`, seed `21`, 160 source words
  maximum, one 256-word chunk per document) executed `baseline_abe`,
  `baseline_abe_dp`, `baseline_abe_dp_he`, and `full_hp_rag` through the
  verified OpenABE/MinIO/Ollama/OpenDP/TenSEAL implementations. The
  content-free artifacts record Recall@2, Precision@2, MRR, NDCG@2, retrieval
  and embedding latency, encrypted storage bytes, DP epsilon, CKKS refinement
  where instrumented, and full generation/reconstruction/end-to-end metrics.
- The full condition used normal IAM/PEP/KMA/encrypted storage/protected
  retrieval/context/generation/PPRG composition. It did not expose a CKKS
  stage timer, so that metric is `NOT_MEASURED`, never reported as zero.

### Phase 22 — Performance and scalability evaluation

Status: IMPLEMENTED — the performance runner reuses real protected providers
and records fingerprinted, append-only numeric observations without changing
baseline behavior or protected runtime defaults.

- `hp_rag.experiments.performance` records mean, median, P95, minimum, and
  maximum timing summaries; numeric storage/index/throughput quantities; and
  only measured retrieval/answer metrics. A repository refuses overwrite.
- Baseline `latency_clean` was imported read-only (`n=100`). Real protected
  scaling completed for ABE+DP+CKKS and full HP-RAG at `n=2` and `n=3` using
  OpenABE, MinIO, Ollama, OpenDP, and TenSEAL. Component and end-to-end values
  are retained in `EXPERIMENTS.md` and ignored local experiment artifacts.
- At `n=4`, the local Ollama embedding provider exceeded its existing
  30-second request timeout. The content-free failure artifact records the
  provider error class and stage; no value was extrapolated. Full n=4 was not
  attempted after that bounded provider limit.
- The performance runner passes an explicit `phase22` storage prefix to the
  shared workload. The corrected prefix was live-verified empty after cleanup;
  temporary WSL OpenABE authority material was removed.
- `HP_RAG_PERFORMANCE_EXPERIMENT` is rejected during normal Settings loading,
  so a benchmark marker cannot configure or downgrade a normal runtime.

## Verification

- Windows regression: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`:
  **134 passed, 8 skipped**.
- Phase 18 focused and affected-path tests: **47 passed**.
- Phase 17 deletion-focused and affected-path tests: **48 passed**.
- Phase 17 live Windows MinIO encrypted-record enumeration/deletion check:
  **1 passed**.
- Phase 16 audit/monitoring focused tests plus affected protected-path tests:
  **35 passed**.
- Windows real Ollama PPRG/generation smoke rerun after Phase 16: **1 passed**
  with the existing `llama3.2:1b` model.
- Windows real MinIO integration: `tests/test_minio_integration.py`: 1 passed.
- Windows Ollama integration: `tests/test_ollama_integration.py`: 1 passed.
- Phase 18 relevant provider verification: the real Windows-host Ollama
  embedding smoke passed again with `llama3.2:1b` (**1 passed**, 2048
  dimensions). Existing OpenABE/MinIO storage providers were unchanged and
  retain their Phase 7/17 live verification.
- Phase 19 frontend verification: `npm run typecheck`, `npm run lint`, and
  `npm run build`: **passed**. The package lock and ESLint 9 flat configuration
  make the frontend dependency and lint setup reproducible.
- Phase 19 backend API contract tests: **4 passed**.
- Phase 20 baseline-focused tests: **7 passed**. Cached-artifact verification,
  real two-document BGE/FAISS construction, real hybrid retrieval, and
  read-only analysis of `latency_clean` passed. The canonical live generation
  smoke is blocked as documented above.
- Phase 21 ablation catalog/isolation/result tests plus protected-composition
  and baseline-boundary tests: **16 passed**. The bounded baseline artifact was
  written from the historical source without modifying that source.
- Phase 13–15 context, generation, PPRG, and output-privacy tests: 24 passed,
  1 opt-in external-provider skip.
- Ubuntu/WSL OpenABE suite: 5 passed.
- `python -m compileall -q hp_rag enron_rag tests`: passed.
- `python -m hp_rag`: passed in non-protected development mode.
- Installed/imported providers: FAISS 1.15.0, OpenDP, TenSEAL 0.3.17, and
  MinIO 7.2.20.

## Known limitations

- The full Ubuntu/WSL suite is not installed: its Python environment lacks
  TenSEAL, OpenDP, and FAISS. This does not affect the separately verified
  OpenABE suite.
- Continual learning evolves protected corpus/index representations, not Ollama
  model weights; it cannot claim model-weight machine unlearning. The file-backed
  FAISS implementation is
  in-process, so recovery after a process restart requires an explicit safe
  protected reindex while the version gate remains closed. Output DP is
  limited to the documented randomized release/abstain decision and cannot
  eliminate every semantic inference or model-hallucination risk.
- The local KMA root-key provider remains a development-only provider.

Phases 19–22 are complete and verified. Stop after Phase 22; no subsequent
implementation phase has started.
