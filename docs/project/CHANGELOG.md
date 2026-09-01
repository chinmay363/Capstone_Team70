# Changelog

## 2026-09-01 — Embedding-DP epsilon sweep and recall-collapse diagnostic

- Ran the embedding-DP epsilon sweep (1/5/20/50/100/250) on Enron E2
  (`results/stagewise/eps-sweep/`); recall rises with epsilon but not
  monotonically and remains well below E1's 1.0 even at epsilon=250
  (recall@5=0.633), an epsilon too large to defend as differentially
  private.
- Added `scripts/diagnostics/dp_normalization_diagnostic.py` (new,
  TEST-ONLY, retrieval-only): empirically tests whether the E2 recall
  collapse is an implementation defect (double perturbation, missing
  `FaissProtectedVectorIndex` L2 normalization, or a separate
  sensitivity/clipping-bound bug) versus a genuine DP-mechanism/embedding-
  geometry tradeoff, using the project's real ingestion, Ollama embedding,
  OpenDP, and FAISS classes against the real Enron N=30 manifest.
- Result: double perturbation and the missing-normalization hypothesis were
  both empirically ruled out as the cause (a TEST-ONLY zero-noise ablation
  through the real unnormalized FAISS index reached recall@5=1.000).
  Confirmed root cause: the L1-clip vector-Laplace mechanism is a poor fit
  for this project's L2-normalized, 768-dimension embedding geometry. The
  non-monotonic sweep pattern was confirmed as per-run Laplace sampling
  variance at N=30 (the dip moved to a different epsilon on an independent
  rerun), not a systematic defect.
- Decision (AD-014): document this as a measured privacy/utility research
  limitation; the existing DP mechanism was left unchanged. The missing
  `FaissProtectedVectorIndex` normalization step remains a real, separately
  tracked correctness gap, not fixed as part of this investigation.
- No production `hp_rag`/`experiments` code was changed. Updated
  `IMPLEMENTATION_STATUS.md`, `EXPERIMENTS.md`, `PRIVACY.md`,
  `LIMITATIONS.md`, `ARCHITECTURAL_DECISIONS.md` (AD-014), and
  `RESEARCH_NOTES.md`.

## 2026-09-01 — Stagewise Phase 21 bug fixes and real N=30 Enron measurement

- Fixed Ollama embedding truncation (`"truncate": false` -> `true`) in both
  the protected dense provider (`hp_rag/retrieval/dense/ollama.py`) and the
  baseline embeddings module (`baselines/common/embeddings.py`); it was
  silently rejecting inputs over the model's context window instead of
  truncating them. Updated `tests/unit/test_embeddings.py` to match.
- Narrowed `evaluation/stagewise/runner.py`'s report-refresh glob from
  `E*.json` to `E[0-5].json` so sibling provider-measurement files no longer
  crash report generation.
- Sized the embedding-DP and output-DP privacy budgets in
  `experiments/hp_rag/workload.py` to the actual workload
  (`len(chunks)`/`len(workload)` x epsilon) instead of a fixed `10.0`, which
  exhausted mid-run for any workload above 10 items.
- Fixed a single pre-loop IAM token (5-minute TTL) being reused across an
  entire N-item Phase 21 protected workload; E4/E5 now re-issue a fresh
  token immediately before each item, since real Ollama generation could
  outlast the original token before a 30-item loop finished (previously
  observed as `AuthenticationError: Credential has expired.` and a
  `BLOCKED` E4/E5 artifact at N=30). Scoped to the experiment adapter only;
  production IAM/token TTL configuration is unchanged.
- Made the Phase 21 embedding/output DP epsilon configurable via
  `HP_RAG_EMBEDDING_DP_EPSILON`/`HP_RAG_OUTPUT_DP_EPSILON` (previously
  hardcoded to `1.0`, which also violated the project's own
  never-hardcode-epsilon rule), and documented -- with a measured
  derivation against this project's real bge-base-en-v1.5 embeddings -- why
  `epsilon=1.0` collapses retrieval recall for this 768-dimension embedding
  space under the current L1-clipped vector-Laplace mechanism.
- Recorded a full real-provider Enron N=30/seed=42 E0-E5 stagewise run: all
  six stages report `COMPLETED`, none `BLOCKED`. FinanceBench N=30 E0-E3
  also completed under the same fixes; FinanceBench E4/E5 have not yet been
  rerun. See `IMPLEMENTATION_STATUS.md` and `EXPERIMENTS.md` for the
  measured numbers.
- No automated test suite was re-run against these fixes from this session's
  environment; see `TEST_STATUS.md`.

## 2026-08-26 — Local protected-demo deployment/bootstrap integration

- Added the explicit `python -m hp_rag.api` local-development launcher with
  `bootstrap`, `bootstrap-users`, and loopback-only `serve` commands. It
  reuses the real protected factory and existing API services; safe
  `python -m hp_rag` startup and protected/experiment fail-closed boundaries
  remain unchanged.
- Added ignored, cryptographically random local `RuntimeSecrets`, durable
  prototype user/policy records, and PBKDF2-HMAC local password verifiers.
  Plaintext passwords, MinIO credentials, root keys, ABE authority material,
  and generated secrets are neither committed nor logged.
- Added local HTTP integration coverage for bootstrap/login, PEP-backed
  restricted-user denial, admin lifecycle handoffs, post-deletion safety, and
  authorized privacy-minimized audit evidence. Baseline and Phase 20–22
  research artifacts were not modified.

## 2026-08-26 — Final master-spec compliance audit

- Audited the complete Phase 0–22 implementation against the authoritative
  architecture, runtime integration, provider authenticity, lifecycle,
  privacy-claim, experiment-integrity, documentation, and hygiene criteria.
- Corrected the frontend backend adapter so `POST /auth/login` reaches its
  injected login verifier before bearer validation; all protected/user/admin
  routes remain backend-authenticated and authorized.
- Removed stale no-op privacy scaffolding from the standalone Enron baseline.
  The baseline remains a plain non-private control and historical artifacts
  were not changed. Future latency results need a new tag because removing a
  pass-through call can affect micro-timing; the canonical rerun is blocked by
  the documented unavailable model.
- Added `COMPLIANCE_AUDIT.md`; final verification recorded 134 passed and 8
  expected opt-in skips, with current real MinIO, Ollama, and OpenABE evidence.

## 2026-08-25 — Phase 22 performance and scalability evaluation

- Added an append-only Phase 22 performance runner with configuration/runtime
  fingerprints, numerical mean/median/P95 component summaries, storage/index
  quantities, and explicit unavailable/failure evidence.
- Instrumented the shared real workload for ingestion, CP-ABE/MinIO,
  embeddings, OpenDP, FAISS, TenSEAL, authorization/context, Ollama/PPRG, and
  end-to-end timing without persisting protected payloads.
- Imported the canonical baseline latency artifact read-only and executed real
  protected scaling at `n=2` and `n=3`; recorded the n=4 Ollama embedding
  timeout rather than extrapolating results. Corrected the Phase 22 MinIO
  object namespace and live-verified cleanup.

## 2026-08-25 — Phase 21 real protected ablation verification

- Added a seeded, bounded Enron workload adapter that invokes the existing
  OpenABE, MinIO, Ollama, OpenDP, TenSEAL, KMA, policy, retrieval, context,
  generation, and PPRG implementations without a production runtime toggle.
- Executed and recorded content-free real-provider results for ABE, ABE+DP,
  ABE+DP+HE, and full HP-RAG (`n=2`); preserved the historical baseline
  artifact and metrics unchanged.
- Corrected full-condition timing attribution so retrieval, reconstruction,
  generation path, and end-to-end measurements are distinct; unavailable
  internal CKKS timing is recorded as `NOT_MEASURED`, never zero.

## 2026-08-25 — Phase 21 ablation studies framework

- Added an immutable, fingerprinted catalog for baseline, ABE, ABE+DP,
  ABE+DP+HE, and full HP-RAG conditions, plus named layer comparisons and an
  append-only, content-minimized result recorder.
- Added Phase 21 isolation checks: an ablation environment marker is rejected
  by both normal application startup and protected runtime composition, and a
  disabled layer cannot be reported as measured.
- Imported the historical 100-query baseline result read-only into a safe
  Phase 21 result artifact; no baseline result was fabricated or extrapolated.

## 2026-08-25 — Phase 20 baseline RAG reproducibility

- Preserved the Enron baseline as a standalone plaintext control and added an
  AST-backed test that forbids HP-RAG imports in its modules.
- Added structured baseline evaluation metrics, reproducible configuration and
  sample metadata, artifact manifests, read-only historical-result analysis,
  and explicit overwrite refusal for normalized data, indexes, and results.
- Verified the cached 73,772-email Enron corpus/index, a real BGE/FAISS index
  smoke, and real hybrid retrieval. Historical `latency_clean` was analyzed
  read-only; it was not replaced.
- Pinned the verified Windows/Python 3.12 baseline dependency set, including
  the Torch 2.10.0/Torchvision 0.25.0 compatibility pairing.
- Canonical real generation remains blocked because `qwen2.5:7b-instruct` is
  absent and the available `llama3.1:latest` lacks sufficient host RAM. No
  silent model substitution or baseline metric change was made.

## 2026-08-24 — Phase 19 Next.js frontend

- Completed Phase 19 verification after a clean Windows npm installation:
  TypeScript typecheck, ESLint 9 flat-config linting, and the Next.js production
  build pass; the prior local npm-install blocker is removed.
- Replaced unsafe generic JSON assertions in the browser API client with
  endpoint response decoders. Malformed successful responses now fail safely,
  while API error envelopes remain safely narrowed and surfaced.
- Added the light-only, responsive Next.js/TypeScript frontend with separate
  user query and administrator lifecycle/audit/security-summary views, loading,
  empty, denied, confirmation, and error states.
- Added a thin, dependency-injected Python API application layer. IAM and a
  PEP-backed administrative operation gate remain backend-authoritative; API
  responses intentionally omit protected plaintext, policies/rules, keys,
  embeddings, secrets, capabilities, and raw audit metadata.
- Added backend API authorization/minimization tests. The baseline was not
  changed; no baseline metrics were affected.

## 2026-08-24 — Phase 18 continual learning

- Added the fail-closed `ContinualLearningService` for protected corpus/index
  additions and document-version replacements. It reuses existing ingestion,
  IAM/PEP, KMA/encrypted storage, embedding/OpenDP, FAISS, policy, deletion,
  and audit boundaries; it does not implement or claim LLM fine-tuning.
- Added version-scoped chunk identities plus durable non-content version and
  operation journals. Pending/stale versions are excluded by context
  reconstruction, and predecessor DEKs are revoked/destroyed before a
  replacement becomes eligible for retrieval/generation.
- Added Phase 18 unit/security/integration coverage for protected addition,
  supersession, failed-update context blocking and retry, deletion/reingestion,
  and audit privacy. Focused affected-path tests: **47 passed**; full Windows
  regression: **113 passed, 8 gated external-provider skips**. The relevant
  real Windows-host Ollama embedding smoke passed: **1 passed**.
- The Enron baseline was not changed; no baseline metric rerun was required.

## 2026-08-24 — Phase 17 deletion and verifiable unlearning

- Added IAM/PEP-authorized, retryable document deletion across encrypted
  records, FAISS DP embeddings/HE references, assigned policies, and existing
  KMA key revocation/destruction. Partial failure revokes access first and
  persists non-content recovery state for idempotent retry.
- Added verification evidence and structured audit events without plaintext,
  deletion reasons, DEKs, or root/ABE secrets. The workflow is documented as
  representation deletion plus cryptographic erasure, not model-weight
  unlearning.
- Deletion integration exposed and corrected noncanonical Base64 credential
  acceptance at the IAM boundary; bearer token segments now require canonical
  URL-safe encoding before signature verification.
- Added deletion unit/security/integration tests and extended the opt-in real
  MinIO test with metadata enumeration and record deletion. Focused tests:
  **48 passed**; live Windows MinIO verification: **1 passed**; full Windows
  regression: **108 passed, 8 gated skips**.
- The Enron baseline was not changed; no baseline metric rerun was required.

## 2026-08-24 — Phase 16 monitoring and audit

- Added privacy-minimized structured audit records, HMAC actor/resource
  pseudonyms, an append-before-read SHA-256 hash chain, and separate aggregate
  operational monitoring. Audit metadata rejects plaintext and secret-bearing
  payloads before persistence.
- Composed observability through IAM, PEP, KMA, encrypted storage, retrieval/
  context reconstruction, privacy accounting/PPRG, and generation. Added
  IAM/PEP-authorized, audited access to minimized audit evidence.
- Added security tests for sensitive-field exclusion, allow/deny and
  privacy-budget events, auditable failures, hash-chain tampering, and audit
  access. Focused affected-path tests: **35 passed**; full Windows regression:
  **102 passed, 8 gated external-provider skips**. The real Windows Ollama
  generation/PPRG smoke passed again: **1 passed**.
- The Enron baseline was not changed; no baseline metric rerun was required.

## 2026-08-24 — Phase 15 PPRG and output privacy

- Added `ResponsePrivacyService` and `OutputSanitizer` to the authorization-
  bound generation path. Responses validate active authorized citations, redact
  PII indicators/source labels, and block secret or extraction disclosures
  without including generated plaintext in failures.
- Added `OpenDPOutputPrivacyProvider`: separately accounted Boolean Randomized
  Response on the output release/abstain decision. It is documented as a
  release-decision mechanism rather than semantic-text DP.
- Added PPRG, privacy, security, configuration, and protected-generation tests.
  Focused tests: **24 passed, 1 opt-in skip**; full Windows regression:
  **96 passed, 8 gated external-provider skips**. The real Windows Ollama PPRG
  smoke passed with the existing `llama3.2:1b` model: **1 passed**.
- The Enron baseline was not changed; no baseline metric rerun was required.

## 2026-08-24 — Phase 14 Ollama generation

- Added `GenerationService` and `OllamaLLMProvider` to the protected runtime.
  Generation always reconstructs authorized context through the existing
  IAM → PIP/PDP/PEP → KMA boundary before calling local `/api/generate`.
- Added citation provenance for the authorized chunks actually sent to Ollama,
  fail-closed provider/error handling, empty-context model avoidance, and
  security coverage proving a denied/tampered candidate is not exposed.
- Added an opt-in real Windows-host Ollama generation smoke test. It passed
  against the existing `llama3.2:1b` model: **1 passed**. Focused tests:
  **20 passed, 1 opt-in skip**; full Windows regression: **87 passed, 8 gated
  external-provider skips**.

## 2026-08-24 — Phase 13 chunk-level authorization and context reconstruction

- Added the fail-closed `ContextReconstructionService` and injected assigned-
  policy repository boundary to protected runtime composition.
- Context now authenticates the retrieval credential, authorizes each
  CKKS-refined candidate independently, and decrypts only after a PEP-issued
  grant reaches KMA.
- Added context security and FAISS/CKKS integration coverage. Focused tests:
  25 passed; full Windows regression: 81 passed, 7 gated external-provider
  skips.

## 2026-08-24 — Phase 7 live MinIO verification

- Ran the opt-in `test_minio_integration.py` against the live local Windows
  MinIO container: 1 passed.
- Verified encrypted-record write/read round trips, ciphertext and metadata
  preservation, opaque CP-ABE DEK preservation, and absence of plaintext
  chunk/DEK and ABE/KMA root-secret sentinel data in the stored object.
- Marked Phase 7 implemented and reran the standard Windows regression:
  70 passed, 7 explicitly gated external-provider skips.

## 2026-08-24 — Phase 7/8 external-provider verification

- Added opt-in real-MinIO integration coverage for encrypted-record round trips,
  metadata and CP-ABE DEK preservation, and plaintext/root-secret exclusion.
- Added real Ollama model-discovery, `/api/embed`, finite-vector, and dimension
  assertions. Windows-host verification passed with the existing `llama3.2:1b`
  model and a 2048-dimensional embedding; no model was downloaded or changed.
- Completed the Windows regression after the test additions: 70 passed, 7
  explicitly gated external-provider skips.
- Recorded the exact Phase 7 external blocker: Docker Desktop's
  `com.docker.service` is stopped and Windows denied starting it for the current
  user, while no standalone MinIO server is installed or running.

## 2026-08-24 — OpenABE Linux/WSL dispatch verification

- Fixed `OpenABECommandProvider` so Windows-hosted Python dispatches through
  `wsl.exe`, while Linux/WSL-hosted Python invokes native `bash` directly.
- Added host-dispatch tests and verified the real Ubuntu/WSL OpenABE suite:
  5 passed.
- Recorded the independent WSL full-suite dependency gap for TenSEAL, OpenDP,
  and FAISS.

## 2026-08-24 — Phases 7–12 security remediation

- Added signed PEP authorization capabilities and made KMA reject raw policy
  decisions.
- Added deterministic HP-RAG-to-CP-ABE translation, mandatory CP-ABE protected
  mode, MinIO encrypted-record repository, and protected runtime composition.
- Added adaptive OpenDP parameter handling, pure-Laplace delta accounting, and
  privacy-service DP embedding attestations verified by FAISS.
- Added secure FAISS-to-TenSEAL CKKS retrieval orchestration and lifecycle
  synchronization.
- Added PEP/KMA, storage, DP/FAISS/CKKS, MinIO serialization, composition, and
  optional real Ollama integration tests.
- Recorded Phase 7 and Phase 8 as externally blocked rather than complete.
