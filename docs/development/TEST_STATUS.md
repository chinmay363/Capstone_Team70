# Test Status

Latest run: 2026-11-07, Linux/Python 3.13, full suite including the
2026-09-01 fixes and the admin-change manifest refresh: **241 passed, 8 skipped**
(skips are the opt-in MinIO, Ollama and OpenABE integration tests). The
baseline tests also need `langchain-ollama`, `sentence-transformers` and
`datasketch` from `baselines/enron/requirements.txt`.

Previous run: Last local run: 2026-08-30 (full suite). **Not yet re-run since the
2026-09-01 Phase 21 stagewise fixes** (embedding truncation, reporting glob,
DP budget sizing, per-item IAM credential re-issuance, configurable DP
epsilon -- see CHANGELOG.md/IMPLEMENTATION_STATUS.md 2026-09-01 entries).
Those fixes were syntax-checked with `ast.parse` and verified operationally
by a real Enron N=30 E0-E5 stagewise run completing without error, but the
pytest suite below has not confirmed no regression. Run at minimum
`python -m pytest tests/evaluation/test_enron_and_workload_branches.py
tests/evaluation/test_ablations.py -q` (targets the changed modules), and
ideally the full suite, before treating 2026-09-01 as a verified checkpoint.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

Windows backend result with the real `NyuB/openABE-tools` container provider enabled: **159 passed, 3 skipped**.

- Dataset adapter, FinanceBench ingestion/evidence metadata, paragraph-aware
  chunking metadata separation, BM25 no-persistence, RRF, scoped protected
  dense/BM25/CKKS retrieval, authorization-safe reranking/calculation, API
  scope/citations, and FinanceBench global/document-scoped evaluation coverage:
  **50 passed** in the targeted run.
- The OpenABE provider uses the real `NyuB/openABE-tools` Docker image selected
  with `HP_RAG_OPENABE_IMAGE`. The upstream development image built its own
  OpenABE checks successfully; HP-RAG's real CP-ABE envelope suite then passed
  **5 passed in 45.04s**. No cryptographic fallback or plaintext replacement
  was used.

- Local protected-demo bootstrap/HTTP integration: **2 passed**. It verifies
  random ignored runtime-secret creation, PBKDF2-HMAC verifier persistence
  without plaintext passwords, IAM bearer login, PEP-backed restricted-user
  denial, admin ingest/delete handoffs, safe post-delete response, and
  IAM/PEP-authorized privacy-minimized audit reads through the actual stdlib
  HTTP adapter. External provider doubles are used only in this fast adapter
  test; existing OpenABE/MinIO/Ollama/OpenDP/TenSEAL/FAISS coverage remains
  separately real or provider-focused as documented below.
- Historical local-demo provider smoke: the superseded Windows-host Python →
  WSL OpenABE provider **5 passed**; real Windows Ollama embedding plus generation/PPRG
  **2 passed**; and a fresh-credential temporary Docker MinIO container
  encrypted-record test **1 passed** (container removed after verification).
- Frontend `npm run typecheck` and `npm run lint` passed. The unchanged
  production build compiles source and then is blocked in this Codex desktop
  environment by Windows `spawn EPERM` when Next creates build workers. A
  worker-thread compatibility attempt instead exposed Next `DataCloneError`,
  so it was reverted; the audited normal-Windows build remains passing
  evidence. This is an execution-sandbox limitation, not a source/type/lint
  failure.

- Final master-spec audit remediation: backend API/baseline-focused coverage
  passed **12 tests**, including the login route without a bearer credential
  and the independent baseline boundary. `python -m compileall -q hp_rag
  enron_rag tests` and `python -m hp_rag` passed.
- Final real-provider checks: live MinIO encrypted-record smoke **1 passed**;
  live Windows Ollama embedding plus generation/PPRG smokes **2 passed**; and
  the real Windows-host Python → WSL OpenABE envelope suite **5 passed**.
  The WSL invocation must run outside the desktop filesystem sandbox because
  that sandbox denies WSL service access; the provider itself passed when run
  in the normal host environment.

- Phase 22 focused performance/integrity tests plus Phase 21 and composition
  coverage: **14 passed**. They cover descriptive mean/median/P95 summaries,
  append-only artifact refusal, content-minimized result persistence,
  read-only historical-baseline import, and normal-runtime rejection of a
  performance experiment marker. Real provider scaling artifacts are separate
  from the ordinary suite and documented in `EXPERIMENTS.md`.

- Phase 21 focused ablation tests: **5 passed**. They
  cover the required five fingerprinted variants/layer chain, append-only
  content-minimized result recording, historical baseline read-only derivation,
  disabled-layer metric rejection, and normal application/protected-factory
  rejection of an ablation environment marker, and seeded opaque Enron workload
  selection. The historical EnronQA dev `n=100` baseline artifact remains
  read-only. A separate real `n=2`, seed-21 workload executed all four
  protected conditions through OpenABE, MinIO, Ollama, OpenDP, and TenSEAL;
  result artifacts contain only numeric metrics and no protected payloads.

- Phase 19 backend API contract tests cover the backend-only query handoff,
  missing-bearer rejection, backend admin denial despite a frontend route, and
  omission of policy/key metadata from document summaries: **5 passed**.
- Phase 19 frontend verification after a clean Windows npm install:
  `npm run typecheck`, `npm run lint`, and `npm run build`: **passed**. The
  project has no separately configured frontend test runner; backend API
  authorization/minimization coverage remains in `tests/test_frontend_api.py`.
- Phase 20 baseline-focused coverage: **7 passed**. It covers deterministic
  Enron schema normalization, index metadata/manifest construction,
  independent retrieval/answer/latency metrics, historical-result read-only
  analysis, overwrite refusal, plaintext generator prompt construction, and
  the absence of HP-RAG imports in baseline modules.
- `python -m baselines.enron.verify_baseline` verified cached Enron artifacts:
  73,772 documents/indexed vectors, 105,515 dev QA pairs, 89,316 test QA
  pairs, and 333,473 train QA pairs. A real BGE two-document FAISS build and
  real hybrid retrieval smoke passed. Canonical Ollama generation is blocked:
  `qwen2.5:7b-instruct` is absent; `llama3.1:latest` reported insufficient
  host RAM (896.3 MiB available; 4.8 GiB required). No result was written.

- Unit/component coverage: domain/configuration, IAM, PIP/PDP/PEP, KMA,
  classification, dataset adaptation, ingestion, encrypted storage, OpenDP,
  FAISS, query minimization, and TenSEAL.
- Security integration coverage: IAM-authenticated PEP capability issuance,
  forged-decision rejection by KMA, role/department/clearance/purpose denial,
  encrypted storage, DP-attested FAISS insertion, CKKS candidate refinement,
  lifecycle exclusion, and encrypted MinIO-record serialization.
- Phase 13 security coverage: IAM credential/request binding, candidate-to-
  policy resolution, per-chunk role/department/clearance/purpose/dataset/
  lifecycle denial, missing-policy denial, KMA-backed decryption only after
  PEP allow, and FAISS→CKKS candidate handoff to minimal authorized context.
- Phase 14 coverage: local Ollama `/api/generate` request and error handling,
  empty-context safe response, citation provenance, and end-to-end IAM →
  PIP/PDP/PEP → KMA → context reconstruction → generation enforcement. The
  integration fixture confirms a denied/tampered candidate is never sent to the
  provider.
- Phase 15 PPRG/output privacy coverage: PII-indicator sanitization,
  secret/extraction blocking without plaintext errors, authorized/active
  citation validation, separate output-budget exhaustion, maximum iteration
  enforcement, actual OpenDP randomized-response accounting, and protected
  generation integration before response return.
- Phase 16 audit/monitoring coverage: metadata allow-list rejection,
  HMAC pseudonymization, canonical hash-chain verification and tamper
  detection, refusal to append to a tampered chain, separate aggregate
  monitoring, IAM/PEP/KMA/storage/privacy event coverage, auditable failed
  storage operations without plaintext, privacy-budget success/exhaustion, and
  IAM/PEP-authorized/audited audit reads. Focused affected-path result:
  **35 passed**.
- Phase 17 deletion coverage: encrypted-record and metadata removal,
  DP-FAISS/derived-HE reference removal, policy cleanup, KMA revocation and
  destruction, retrieval/context/generation exclusion, idempotent repeat,
  durable retry after a simulated storage failure, audit/plaintext exclusion,
  and MinIO repository metadata/deletion behavior. Focused affected-path
  result: **48 passed**.
- Phase 18 continual-learning coverage: protected addition through the
  existing chunk/classify/policy/encrypt/embed/DP/FAISS path; version-scoped
  supersession; predecessor key destruction and derivative cleanup; context
  exclusion during a failed partial update; request-ID retry; deletion followed
  by protected reingestion; and privacy-minimized lifecycle audit evidence.
  Focused and affected-path result: **47 passed**.
- OpenABE host-dispatch tests verify Windows → `wsl.exe` and Linux/WSL → native
  `bash`. The real Ubuntu/WSL OpenABE suite passed: **5 passed** with
  `HP_RAG_OPENABE_IMAGE=hp-rag-openabe-tool:local`.
- Real Ollama Windows-host smoke: **1 passed** with explicitly configured
  `llama3.2:1b`. `/api/tags` confirmed the model and `/api/embed` returned a
  finite 2048-dimensional vector. The test verifies returned model/dimension
  metadata and the transient provider boundary; protected runtime composition
  selecting `OllamaEmbeddingProvider` is covered separately.
- Real Ollama Windows-host generation smoke: **1 passed** with the existing
  `llama3.2:1b` model. `/api/tags` confirmed the configured model and
  `/api/generate` returned a nonempty response; no model was downloaded or
  changed. The Phase 15 rerun also exercised PPRG and the OpenDP
  release/abstain gate: **1 passed**.
- Phase 16 reran the real Windows-host Ollama generation/PPRG smoke against
  the existing `llama3.2:1b` service: **1 passed**. The live MinIO repository
  was not changed in Phase 16; its prior encrypted-record verification remains
  **1 passed**. The current shell has no MinIO test credentials and cannot
  access the Docker daemon, so a redundant MinIO rerun was not attempted.
- Real MinIO integration: **1 passed** against the live Windows local MinIO
  container. The opt-in test writes and reads an encrypted record, preserves
  ciphertext/metadata and the opaque CP-ABE DEK, and rejects plaintext chunk,
  plaintext DEK, ABE root-secret, and KMA root-secret sentinel data.
- Phase 17 reran the live Windows MinIO test after adding encrypted-record
  metadata enumeration and deletion assertions: **1 passed**. The unique
  object was removed, and a second delete safely reported absence.
- Phase 18 reran the real Windows-host Ollama embedding smoke with the
  documented installed `llama3.2:1b` model: **1 passed** and `/api/embed`
  returned a valid 2048-dimensional vector. Two initial cold/variable-latency
  attempts exceeded the provider's 30-second fail-closed timeout; a subsequent
  bounded diagnostic call and the exact project smoke test passed without
  changing the configured model or provider implementation. MinIO/OpenABE
  storage code was unchanged in Phase 18, so their prior live verification
  remains the applicable external evidence.
- Skips in the Windows run: five OpenABE tests lack the configured WSL root;
  real Ollama embedding/generation and MinIO tests require explicit opt-in
  provider configuration.

The attempted full Ubuntu/WSL suite is blocked by missing WSL Python packages:
TenSEAL, OpenDP, and FAISS. The independently requested OpenABE suite executed
successfully there.
