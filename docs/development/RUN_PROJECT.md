# HP-RAG Project Runbook

**Repository state documented:** final compliance-audit checkpoint `ecd3bf2`
**Platform:** Windows host with Docker Desktop for OpenABE
**Scope:** reproducible development, verification, evaluation, and the current deployment boundary.

## Read this first: what can and cannot be started today

This checkout contains a deployable **local development demo** composition in
addition to the safe foundation check. It is explicitly opt-in and uses real
OpenABE, MinIO, Ollama, OpenDP, TenSEAL, and FAISS providers. It creates only
ignored local prototype state: random runtime secrets, PBKDF2 password
verifiers, durable user/policy records, wrapped-DEK records, lifecycle state,
and an audit hash chain. It is not production identity, TLS, KMS, or service
deployment infrastructure.

- `python -m hp_rag` remains a safe startup/configuration check, not an HTTP server.
- `python -m hp_rag.api serve` starts the protected local-demo API only when `HP_RAG_LOCAL_DEMO=true` is explicitly set.
- `npm run dev` starts the frontend at `http://localhost:3000` and uses the existing backend proxy.
- Never use test-only fake credentials. Create local demo password hashes interactively with the bootstrap command below.

## Local demo quick start: copy and paste

Open a PowerShell terminal at the repository root, activate the virtual environment, then set this **non-secret configuration**. Set the two MinIO credential variables from your local secret store; the values are deliberately not shown here.

```powershell
.\.venv\Scripts\Activate.ps1
$env:HP_RAG_LOCAL_DEMO='true'
$env:HP_RAG_ENVIRONMENT='development'
$env:HP_RAG_PROTECTED_MODE='true'
$env:HP_RAG_STORAGE_PROVIDER='minio'
$env:HP_RAG_HE_PROVIDER='tenseal'
$env:HP_RAG_KMA_PROVIDER='local-file'
$env:HP_RAG_DATASET='enron'
$env:HP_RAG_STORAGE_ROOT='var'
$env:HP_RAG_APPLICATION_PORT='8000'
$env:HP_RAG_MINIO_ENDPOINT='127.0.0.1:9000'
$env:HP_RAG_MINIO_BUCKET='hp-rag-local-demo'
$env:HP_RAG_MINIO_PREFIX='hp-rag/chunks'
$env:HP_RAG_MINIO_SECURE='false'
$env:HP_RAG_MINIO_ACCESS_KEY='<read-from-local-secret-store>'
$env:HP_RAG_MINIO_SECRET_KEY='<read-from-local-secret-store>'
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
$env:HP_RAG_OPENABE_AUTHORITY_DIRECTORY=(Join-Path (Get-Location) 'var\openabe-authority')
$env:HP_RAG_OLLAMA_BASE_URL='http://127.0.0.1:11434'
$env:HP_RAG_EMBEDDING_MODEL='llama3.2:1b'
$env:HP_RAG_OLLAMA_MODEL='llama3.2:1b'
$env:HP_RAG_EMBEDDING_DIMENSION='2048'
```

First-time only, generate ignored runtime secrets and local password hashes:

```powershell
python -m hp_rag.api bootstrap
python -m hp_rag.api bootstrap-users
```

`bootstrap-users` securely prompts twice for a password for each of these identities: `demo-admin`, `demo-researcher`, and `demo-restricted`. Use at least 12 characters. Passwords are never printed or committed. To replace local demo identities deliberately, run `python -m hp_rag.api bootstrap-users --reset`; to invalidate existing sessions by replacing local runtime secrets, run `python -m hp_rag.api bootstrap --reset-secrets`.

Start MinIO in a separate terminal after setting the same two local MinIO credential variables:

```powershell
$env:MINIO_ROOT_USER=$env:HP_RAG_MINIO_ACCESS_KEY
$env:MINIO_ROOT_PASSWORD=$env:HP_RAG_MINIO_SECRET_KEY
docker run --rm --name hp-rag-local-demo -p 127.0.0.1:9000:9000 -p 127.0.0.1:9001:9001 --env MINIO_ROOT_USER --env MINIO_ROOT_PASSWORD minio/minio server /data --console-address ':9001'
```

Start the backend from the configured first terminal:

```powershell
python -m hp_rag.api serve
```

It binds only to `http://127.0.0.1:8000`, validates MinIO/Ollama/OpenABE before accepting requests, creates the configured MinIO bucket if absent, and stops cleanly with `Ctrl+C`.

Start the frontend in another terminal:

```powershell
Set-Location frontend
$env:HP_RAG_BACKEND_URL='http://127.0.0.1:8000'
npm run dev
```

Open `http://localhost:3000`, sign in as `demo-admin` to add a small document through the UI, then sign in as `demo-researcher` to query it. Sign in as `demo-restricted` and repeat the query to demonstrate a backend `403` denial. Use the admin document page to add the same document ID at a higher version, delete it, and inspect monitoring/audit pages. After deletion, a researcher query returns no authorized citation and the safe `I don't know.` response. The frontend never grants authorization itself.

## 1. Prerequisites

Verified project tooling on the audited Windows workstation:

| Tool | Verified version |
| --- | --- |
| Python | 3.12.1 |
| Node.js | v20.19.0 |
| npm | 10.8.2 |
| Git | 2.51.0.windows.1 |
| Docker Desktop / Docker CLI | 29.2.0 |
| Ollama | 0.16.2 |

Install root Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install frontend dependencies:

```powershell
Set-Location frontend
npm install
Set-Location ..
```

OpenABE is built and invoked inside WSL Ubuntu. Run Docker Desktop on Windows for MinIO. Run Ollama on Windows; do not install a second Ollama service in WSL.

## 2. Repository layout

| Location | Purpose |
| --- | --- |
| `hp_rag/` | Protected application, providers, policy, audit, lifecycle, experiments, and API adapter. |
| `tests/` | Unit, security, integration, provider, lifecycle, API, ablation, and performance tests. |
| `frontend/` | Next.js 15 / TypeScript user and administrator UI. |
| `baselines/enron/` | Separate non-private Enron baseline RAG control. |
| `data/` | Local dataset input location; not a committed dataset. |
| `var/` | Local runtime, audit, and append-only experiment results; not committed. |
| Root Markdown files | Architecture, security, privacy, API, test, experiment, and limitations documentation. |

Run commands from the repository root unless a command explicitly changes directory.

## 3. Configuration model

Copy the non-secret template only as a local reference:

```powershell
Copy-Item .env.example .env
```

`.env` is not an automatic secret loader. Supply values through an approved secret mechanism or the current PowerShell session. Never commit `.env`, credentials, signing keys, token material, master-key references, OpenABE authority material, or generated provider state.

The normal protected runtime rejects `HP_RAG_ABLATION_VARIANT` and performance-experiment mode. Experimental configurations must use the dedicated experiment harness; they cannot downgrade normal protected execution.

## 4. Environment-variable reference

| Variable | Default / expected value | Used by |
| --- | --- | --- |
| `HP_RAG_ENVIRONMENT` | `development` | General configuration |
| `HP_RAG_APPLICATION_PORT` | `8000` | Intended backend port; no standalone HTTP launcher is supplied |
| `HP_RAG_DATASET` | `enron` | Protected runtime and API requests |
| `HP_RAG_DATA_ROOT` | `data` | Local data root |
| `HP_RAG_STORAGE_ROOT` | `var` | Local runtime state |
| `HP_RAG_AUDIT_LOG` | `var/audit/events.jsonl` | Audit log location |
| `HP_RAG_PROTECTED_MODE` | `false` | Set `true` only in injected protected deployment composition |
| `HP_RAG_STORAGE_PROVIDER` | `unconfigured` | Protected runtime requires `minio` |
| `HP_RAG_MINIO_ENDPOINT` | none | MinIO endpoint |
| `HP_RAG_MINIO_BUCKET` | none | MinIO bucket |
| `HP_RAG_MINIO_PREFIX` | `hp-rag/chunks` | Object-key prefix |
| `HP_RAG_MINIO_SECURE` | `true` | TLS setting; local test MinIO uses `false` |
| `HP_RAG_OPENABE_IMAGE` | none | Locally built `NyuB/openABE-tools` command-tool image |
| `HP_RAG_OPENABE_AUTHORITY_DIRECTORY` | none | Absolute host directory bind-mounted for OpenABE authority material |
| `HP_RAG_OLLAMA_BASE_URL` | none | Windows Ollama URL, normally `http://127.0.0.1:11434` |
| `HP_RAG_OLLAMA_MODEL` | none | HP-RAG generation model |
| `HP_RAG_EMBEDDING_MODEL` | none | HP-RAG embedding model |
| `HP_RAG_EMBEDDING_DIMENSION` | none | Required configured/validated dimension |
| `HP_RAG_KMA_PROVIDER` | `unconfigured` | KMA provider selection |
| `HP_RAG_KMA_MASTER_KEY_REFERENCE` | none | KMA master-key reference, not key material |
| `HP_RAG_HE_PROVIDER` | `unconfigured` | Protected runtime requires TenSEAL |
| `HP_RAG_IAM_TOKEN_ISSUER` | `hp-rag-local` | IAM token issuer |
| `HP_RAG_IAM_TOKEN_TTL_SECONDS` | `900` | IAM token lifetime |
| `HP_RAG_IAM_TOKEN_SIGNING_KEY_REFERENCE` | none | Signing-key reference |
| `HP_RAG_DP_EMBEDDING_EPSILON` | `1` | OpenDP embedding setting |
| `HP_RAG_DP_EMBEDDING_DELTA` | `0` | OpenDP embedding setting |
| `HP_RAG_DP_EMBEDDING_CLIPPING_BOUND` | `1` | OpenDP embedding setting |
| `HP_RAG_DP_EMBEDDING_SENSITIVITY` | `1` | OpenDP embedding setting |
| `HP_RAG_DP_EMBEDDING_BUDGET_EPSILON` | `10` | Embedding privacy budget |
| `HP_RAG_DP_QUERY_EPSILON` | `1` | Query privacy setting |
| `HP_RAG_DP_OUTPUT_EPSILON` | `1` | PPRG setting |
| `HP_RAG_DP_OUTPUT_BUDGET_EPSILON` | `10` | Output privacy budget |
| `HP_RAG_OUTPUT_PRIVACY_MAX_ITERATIONS` | `3` | PPRG limit |
| `HP_RAG_OUTPUT_PRIVACY_MAX_RESPONSE_CHARACTERS` | `4000` | PPRG limit |
| `HP_RAG_BACKEND_URL` | none | Server-side Next.js proxy target only |

`HP_RAG_MINIO_ACCESS_KEY` and `HP_RAG_MINIO_SECRET_KEY` are used by opt-in integrations/experiments rather than the general settings object.

## 5. Basic local checks

```powershell
python --version
node --version
npm --version
git status --short
python -m compileall -q hp_rag enron_rag tests
python -m hp_rag
```

Expected safe-startup result: JSON reporting `foundation_ready`. It does not start a web server, load providers, or provide protected querying.

## 6. OpenABE container setup and checks

The provider uses the command-tool image built from the supplied
[`NyuB/openABE-tools`](https://github.com/NyuB/openABE-tools) repository. Build
the development image first because its tool-image Dockerfile copies the OpenABE
binaries and RELIC library from that image:

```powershell
docker build --tag nyub:openabe-dev https://github.com/NyuB/openABE-tools.git#main:images/openabe-dev
docker build --tag hp-rag-openabe-tool:local https://github.com/NyuB/openABE-tools.git#main:images/openabe-tool
docker image inspect hp-rag-openabe-tool:local
```

Use an absolute host path for authority material. The provider bind-mounts it
only into each short-lived container at `/authority` and never stores it in the
application database.

Run the real OpenABE suite from Windows Python:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
python -m pytest -q tests/test_openabe_envelope.py
```

The tests create authority state beneath their pytest temporary directory. A
passing container run is required before claiming live OpenABE verification.

## 7. MinIO setup and real integration check

Use configuration variables; do not put credentials in this file or commit them. For a fresh local development container, set a non-production local credential pair through an approved secret mechanism, then run:

```powershell
$env:MINIO_ROOT_USER=$env:HP_RAG_MINIO_ACCESS_KEY
$env:MINIO_ROOT_PASSWORD=$env:HP_RAG_MINIO_SECRET_KEY
docker run --rm --name hp-rag-minio-integration -p 127.0.0.1:9000:9000 -p 127.0.0.1:9001:9001 --env MINIO_ROOT_USER --env MINIO_ROOT_PASSWORD minio/minio server /data --console-address ':9001'
```

In another PowerShell window, configure and run the dedicated opt-in test:

```powershell
$env:HP_RAG_RUN_MINIO_INTEGRATION='1'
$env:HP_RAG_MINIO_ENDPOINT='127.0.0.1:9000'
$env:HP_RAG_MINIO_BUCKET='hp-rag-integration'
$env:HP_RAG_MINIO_ACCESS_KEY='<from-your-secret-store>'
$env:HP_RAG_MINIO_SECRET_KEY='<from-your-secret-store>'
$env:HP_RAG_MINIO_SECURE='false'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_minio_integration.py
```

The test verifies encrypted record write/read and checks that ciphertext and required metadata, including CP-ABE protected DEK/lifecycle data, are retained while plaintext chunk content, plaintext DEK, and ABE/KMA master secrets are absent. The MinIO console for the command above is normally `http://127.0.0.1:9001`.

For an existing Docker container, inspect its actual port mapping and state locally before configuring it:

```powershell
docker ps -a
docker port hp-rag-minio
docker inspect hp-rag-minio
```

## 8. Ollama setup and real integration checks

Ollama runs on the Windows host, not WSL. Check service and installed models:

```powershell
ollama list
Invoke-WebRequest http://127.0.0.1:11434/api/tags | Select-Object -ExpandProperty Content
```

The audited provider verification used `llama3.2:1b`, whose embedding response dimension was recorded as `2048`.

```powershell
$env:HP_RAG_OLLAMA_BASE_URL='http://127.0.0.1:11434'
$env:HP_RAG_EMBEDDING_MODEL='llama3.2:1b'
$env:HP_RAG_RUN_OLLAMA_INTEGRATION='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_ollama_integration.py
```

For real protected generation/PPRG verification, set an installed HP-RAG generation model:

```powershell
$env:HP_RAG_OLLAMA_BASE_URL='http://127.0.0.1:11434'
$env:HP_RAG_OLLAMA_MODEL='llama3.2:1b'
$env:HP_RAG_RUN_OLLAMA_GENERATION_INTEGRATION='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_ollama_generation_integration.py
```

These are opt-in real-provider checks. The ordinary full suite intentionally skips external-provider tests when their enabling variables are absent.

## 9. HP-RAG protected-runtime composition

The real protected path is implemented through `ProtectedRuntimeFactory`, not a permissive environment flag. A deployment must inject:

- real OpenABE, MinIO, Ollama, OpenDP, TenSEAL, and FAISS providers;
- `RuntimeSecrets` with IAM signing, authorization capability, DP attestation, query reference, MinIO credentials, and audit pseudonymization material;
- user/policy repositories, `DocumentIngestionService`, and protected keys;
- an external `LoginProvider` and restricted audit-access adapter for the API layer.

Production deployments still inject their own services. The explicit local-demo launcher creates only ignored local prototype secrets and durable local user/policy records; MinIO credentials remain process environment inputs. A missing provider, secret, policy decision, or authorization capability fails closed. Retrieval candidates are not authorization decisions; only authorized and decrypted chunks can become reconstructed context or reach generation.

## 10. Backend/API local-demo launcher

`python -m hp_rag.api serve` is the development-only backend process. It loads `Settings`, requires the local-demo marker, loads generated local `RuntimeSecrets`, validates provider configuration, creates the real MinIO client/bucket, verifies local Ollama models and the containerized OpenABE authority setup, and composes `ProtectedRuntimeFactory`. Before binding the HTTP server, it validates the non-secret protected-corpus manifest. On a fresh local state it ingests the configured dataset through the real continual-ingestion path; on a compatible repeat start it reuses the encrypted MinIO records and persisted DP-protected FAISS snapshot without re-encrypting or re-embedding. It then binds `FrontendHttpApplication` to `127.0.0.1:<HP_RAG_APPLICATION_PORT>` and calls `serve_forever()` until `Ctrl+C`.

`GET /api/health` exposes `INITIALIZING`, `READY`, or `FAILED`; `/api/query` is unavailable until the corpus is `READY`. If the stored dataset/configuration/fingerprint is incompatible, startup fails closed. Use `python -m hp_rag.api serve --rebuild` only to explicitly supersede the protected corpus with new document versions.

The API contract includes `/api/auth/login`, `/api/query`, and administrator routes for documents, users, policies, monitoring, audit, security, deletion, and lifecycle operations. Every real protected operation must pass backend IAM/policy enforcement; frontend roles are UX only.

Local login is deliberately available only after `bootstrap-users` creates ignored PBKDF2 verifiers. Production remains responsible for an external login provider, protected secret service, durable transactional persistence, TLS, and service identity. Do not enable local-demo mode as a production substitute.

## 11. Frontend setup and verification

```powershell
Set-Location frontend
npm install
npm run typecheck
npm run lint
npm run build
Set-Location ..
```

Start the UI after `python -m hp_rag.api serve` is listening:

```powershell
Set-Location frontend
$env:HP_RAG_BACKEND_URL='http://127.0.0.1:8000'
npm run dev
```

Frontend URL: `http://localhost:3000`. It redirects to `/login`. The server-side proxy maps `/api/backend/...` to `${HP_RAG_BACKEND_URL}/api/...` and forwards JSON content type and bearer token. If the variable is unset it returns a clear 503; it does not add authorization.

The frontend has user query/citation views and administrator views for user, document, policy, lifecycle, monitoring, audit, and security operations. It must not expose secrets, raw embeddings, internal policies, protected logs, or unauthorized content.

## 12. Manual end-to-end workflow

1. Start Windows Ollama and confirm `llama3.2:1b` is listed by `ollama list`.
2. Start local MinIO using the exact command in the quick start and retain that terminal.
3. Verify the OpenABE container image and Docker engine in section 6.
4. In the backend terminal set the quick-start environment, run the two bootstrap commands on first use, then run `python -m hp_rag.api serve`.
5. In the frontend terminal set `HP_RAG_BACKEND_URL`, run `npm run dev`, then open `http://localhost:3000`.
6. Sign in as `demo-admin`, use **Add document**, and submit a small non-secret example with an ID such as `demo-enron-001`, version `1`, and a source reference such as `local-demo`.
7. Sign out and sign in as `demo-researcher`; query wording from that document. The answer must contain only backend-authorized citations.
8. Sign in as `demo-restricted`; submit the same query. The backend denies it even if the browser UI is modified.
9. Sign back in as `demo-admin`; use **Add document** with the same ID and version `2` to exercise protected continual update, then delete it with a business reason.
10. Verify the document no longer appears as active, researcher retrieval has no citation, and the administrator monitoring/audit views show privacy-minimized evidence.

To shut down, press `Ctrl+C` in the frontend/backend/MinIO terminals. The local persisted state remains in ignored `var/`; do not delete it while an operation is pending. Delete/recreate local-demo state only with intentional bootstrap/reset procedures after cleaning its dedicated MinIO bucket and WSL authority directory.

## 13. Protected ingestion, retrieval, generation, and lifecycle checks

Focused tests document and exercise the integrated security boundaries:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_context_reconstruction.py tests/test_security_integration.py
python -m pytest -q tests/test_generation.py tests/test_response_privacy.py tests/test_privacy.py
python -m pytest -q tests/test_audit.py
python -m pytest -q tests/test_deletion.py tests/test_continual_learning.py
```

They cover the protected flow: IAM → PIP/PDP/PEP → KMA → OpenABE/AES-GCM encrypted records → OpenDP-protected embeddings → FAISS candidate retrieval → TenSEAL CKKS refinement → chunk-level authorization → reconstructed context → Ollama generation → PPRG → audit. They also cover deletion/cryptographic-key lifecycle, stale-version prevention, retry/fail-closed handling, and continual corpus/index updates.

## 14. Baseline RAG: separate non-private control

The baseline is intentionally independent of HP-RAG privacy/security services. Run it from `enron_rag`:

```powershell
Set-Location enron_rag
python verify_baseline.py
python data_loader.py --splits train dev test
python embed_index.py
python bm25_index.py
python dedup.py
python rag_pipeline.py
python evaluate.py --split dev --n 100 --seed 42 --run_name baseline_YYYYMMDD
python analyze_results.py --results results/latency_clean.json
python compare_runs.py baseline_YYYYMMDD latency_clean
Set-Location ..
```

Baseline-only variables are `ENRON_BASELINE_DATA_DIR`, `ENRON_BASELINE_INDEX_DIR`, `ENRON_BASELINE_RESULTS_DIR`, and `ENRON_BASELINE_DATASET_VERSION`. The historical clean artifact is `enron_rag/results/latency_clean.json`; treat it as read-only. The canonical baseline generator is `qwen2.5:7b-instruct`. It was not locally installed during final verification, so the canonical generation smoke remains externally blocked; do not replace its model or overwrite historical measurements.

## 15. Phase 21 ablation framework

The immutable catalog variants are:

| Variant | Experimental layers |
| --- | --- |
| `baseline` | Historical non-private baseline; imported read-only. |
| `baseline_abe` | Protected storage/CP-ABE experimental path. |
| `baseline_abe_dp` | Adds OpenDP-protected embeddings. |
| `baseline_abe_dp_he` | Adds TenSEAL CKKS refinement. |
| `full_hp_rag` | Full authorized generation/output-privacy path. |

Create the catalog and import, rather than overwrite, historical baseline results:

```powershell
python -m hp_rag.experiments.ablations write-catalog --output var/experiments/phase21/phase21-catalog.json
python -m hp_rag.experiments.ablations import-baseline --source-results enron_rag/results/latency_clean.json --content-id-map enron_rag/index/content_clusters.json --output-dir var/experiments/phase21/results --experiment-id phase21_baseline_latency_clean
```

For a bounded protected run, configure OpenABE, MinIO, and Ollama as in sections 6–8, choose an unused output directory, then run one command per variant:

```powershell
python -m hp_rag.experiments.ablations run-real --variant baseline_abe --sample-size 2 --seed 21 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase21') --output-dir var/experiments/phase21/results-rerun-YYYYMMDD
python -m hp_rag.experiments.ablations run-real --variant baseline_abe_dp --sample-size 2 --seed 21 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase21') --output-dir var/experiments/phase21/results-rerun-YYYYMMDD
python -m hp_rag.experiments.ablations run-real --variant baseline_abe_dp_he --sample-size 2 --seed 21 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase21') --output-dir var/experiments/phase21/results-rerun-YYYYMMDD
python -m hp_rag.experiments.ablations run-real --variant full_hp_rag --sample-size 2 --seed 21 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase21') --output-dir var/experiments/phase21/results-rerun-YYYYMMDD
```

Required variables: `HP_RAG_OLLAMA_BASE_URL`, `HP_RAG_EMBEDDING_MODEL`, `HP_RAG_MINIO_ENDPOINT`, `HP_RAG_MINIO_BUCKET`, `HP_RAG_MINIO_ACCESS_KEY`, `HP_RAG_MINIO_SECRET_KEY`, and `HP_RAG_OPENABE_IMAGE`; full HP-RAG also needs `HP_RAG_OLLAMA_MODEL`. Each output manifest records configuration fingerprint, seed, actual measured metrics, provider configuration, and artifacts. Never reuse an output directory.

## 16. Phase 22 performance/scalability framework

Performance uses append-only artifacts and isolated experiment configuration. It does not alter production protected settings or historical baseline data. Example bounded runs:

```powershell
python -m hp_rag.experiments.performance --variant baseline --output-dir var/experiments/phase22/rerun-YYYYMMDD/baseline
python -m hp_rag.experiments.performance --variant baseline_abe_dp_he --sample-size 2 --seed 22 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase22\n2') --output-dir var/experiments/phase22/rerun-YYYYMMDD/protected-n2
python -m hp_rag.experiments.performance --variant baseline_abe_dp_he --sample-size 3 --seed 22 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase22\n3') --output-dir var/experiments/phase22/rerun-YYYYMMDD/protected-n3
python -m hp_rag.experiments.performance --variant full_hp_rag --sample-size 2 --seed 22 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase22\full-n2') --output-dir var/experiments/phase22/rerun-YYYYMMDD/full-n2
python -m hp_rag.experiments.performance --variant full_hp_rag --sample-size 3 --seed 22 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase22\full-n3') --output-dir var/experiments/phase22/rerun-YYYYMMDD/full-n3
```

Use the protected-provider environment from section 15 with a dedicated experiment bucket/prefix. Results record component and end-to-end timing, configuration fingerprint, workload/seed, providers, and available storage/memory/throughput observations. The bounded study could not complete `n=4` because a local Ollama embedding request timed out at 30 seconds; do not record zero or extrapolated metrics for unavailable work.

## 17. Test commands and expected final status

Run ordinary backend regression from repository root:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

Final audited result: **134 passed, 8 skipped**. The skips are opt-in external-provider tests when their enabling configuration is absent. Run sections 6–8 to exercise those real providers.

Frontend verification:

```powershell
Set-Location frontend
npm run typecheck
npm run lint
npm run build
Set-Location ..
```

Python compile and safe-startup:

```powershell
python -m compileall -q hp_rag enron_rag tests
python -m hp_rag
```

Focused phase suites:

```powershell
python -m pytest -q tests/test_frontend_api.py
python -m pytest -q tests/test_ablations.py
python -m pytest -q tests/test_performance_experiments.py tests/test_ablations.py tests/test_composition.py
```

## 18. Provider authenticity and non-mock boundary

Production composition requires real OpenABE CP-ABE, MinIO object storage, OpenDP, TenSEAL CKKS, FAISS, and Ollama. Test doubles exist only in tests. The protected factory rejects missing/unconfigured providers and does not fall back to fake cryptography, plaintext retrieval, or a caller-created authorization decision.

Provider smoke tests prove selected tool/service reachability and invariants. They are not substitutes for production secret management, TLS, identity, or process supervision.

## 19. Security, privacy, and operational cautions

- Never log plaintext chunks, prompts, model responses, DEKs, ABE keys/secrets, KMA master material, raw embeddings, passwords, tokens, or provider credentials.
- Audit records are structured and tamper-evident; they are not an immutable external ledger.
- DP release-decision randomized response is not a claim of semantic differential privacy for all data/model behaviour. Follow `PRIVACY.md` for mechanism-specific claims and bounds.
- Deletion removes/inactivates object, index, policy, and metadata references and applies KMA lifecycle handling; it is not model-weight machine unlearning.
- A frontend role or hidden button is never authorization. Backend PEP/PDP/KMA checks remain authoritative.
- Keep OpenABE authority/test material and MinIO buckets local, segregated, and cleaned after experiments.

## 20. Troubleshooting

| Symptom | Cause / safe action |
| --- | --- |
| `python -m hp_rag` reports `foundation_ready` but no port listens | Expected: it is a safe startup check, not an HTTP server. |
| Frontend reports backend not configured | In the frontend terminal, set `HP_RAG_BACKEND_URL='http://127.0.0.1:8000'`, then start the local protected backend with `python -m hp_rag.api serve`. |
| Login/query fails in the UI | Confirm `HP_RAG_LOCAL_DEMO=true`, complete `python -m hp_rag.api bootstrap` and `python -m hp_rag.api bootstrap-users`, then check the backend terminal for a non-secret provider/configuration error. Do not use test fakes. |
| Docker cannot connect to its engine | Start Docker Desktop and wait until `docker version` reports a server version. |
| OpenABE container cannot start | Rebuild both images from `NyuB/openABE-tools` in section 6; the tool image requires the `nyub:openabe-dev` build image. |
| OpenABE test is skipped | Set `HP_RAG_OPENABE_IMAGE` to the locally built tool image and run the focused suite from Windows Python. |
| MinIO test is skipped or cannot connect | Set `HP_RAG_RUN_MINIO_INTEGRATION=1`, endpoint, bucket, credentials, and `HP_RAG_MINIO_SECURE=false` for the documented local container. |
| Ollama test skips/fails | Start Windows Ollama, check `ollama list`, configure the documented model, and enable the relevant test flag. |
| `npm run build` reports `spawn EPERM` | The current Codex desktop sandbox can deny Next.js worker-process creation. Run the unchanged audited frontend build from a normal Windows terminal/session; do not weaken type/lint checks or change the app to bypass it. |
| Full suite has external skips | Expected without explicit real-provider variables; run focused provider checks separately. |
| Baseline generator fails | Canonical `qwen2.5:7b-instruct` is unavailable locally. Provision that model if authorised; do not substitute it silently. |
| Performance `n=4` fails/times out | Recorded local limitation: Ollama embedding timeout. Preserve lower-size artifacts; do not invent scaling results. |

## 21. Documentation map and current limitations

Read these alongside this runbook:

- `README.md` — project overview and entry points.
- `ARCHITECTURE.md` and `ARCHITECTURAL_DECISIONS.md` — integrated boundary and design decisions.
- `API.md` — adapter contract and deployment-injection requirement.
- `SECURITY.md`, `PRIVACY.md`, and `GDPR_CONTROLS.md` — precise security/privacy and lifecycle claims.
- `DEVELOPMENT.md` — verification and provider setup.
- `EXPERIMENTS.md`, `DATASETS.md`, and `RESEARCH_NOTES.md` — baseline, ablation, performance methods, and data handling.
- `TEST_STATUS.md` and `IMPLEMENTATION_STATUS.md` — audited verification status.
- `LIMITATIONS.md` — deployment, provider, and evaluation boundaries.

The packaged local-demo composition is deliberately limited to loopback development use. It uses a file-backed prototype user/policy store, local root key, and durable snapshot of DP-protected FAISS vectors only—not an external IAM, HSM/KMS, durable FAISS service, TLS termination, service identity, or immutable audit ledger. No blanket query-DP claim is made. The canonical baseline-generation model remains unavailable on the audited machine, and performance/scalability work remains bounded rather than full corpus. None is permission to weaken protected-mode defaults or claim unsupported results.
