# Development

Use Python 3.11+ and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

## Explicit local protected demo

The safe `python -m hp_rag` command remains a non-protected configuration
check. For a loopback-only development/demo server, explicitly set
`HP_RAG_LOCAL_DEMO=true`, `HP_RAG_ENVIRONMENT=development`,
`HP_RAG_PROTECTED_MODE=true`, `HP_RAG_STORAGE_PROVIDER=minio`, and
`HP_RAG_HE_PROVIDER=tenseal`, together with the real OpenABE, MinIO, and
Ollama variables in `RUN_PROJECT.md`. MinIO credentials are process-only
inputs: `HP_RAG_MINIO_ACCESS_KEY` and `HP_RAG_MINIO_SECRET_KEY`.

On first use, run:

```powershell
python -m hp_rag.api bootstrap
python -m hp_rag.api bootstrap-users
python -m hp_rag.api serve
```

`bootstrap` creates random local `RuntimeSecrets` under ignored
`<HP_RAG_STORAGE_ROOT>/local_demo/`; it does not print them. `bootstrap-users`
interactively creates PBKDF2-HMAC password verifiers for `demo-admin`,
`demo-researcher`, and `demo-restricted`; plaintext passwords are neither
stored nor logged. The local launcher uses `FileUserRepository`,
`FilePolicyRepository`, existing lifecycle repositories, and the existing
real `ProtectedRuntimeFactory` providers. It binds only to `127.0.0.1` and
must not be used as a production identity, secret-management, TLS, or service
deployment substitute. Use `--reset-secrets` or `bootstrap-users --reset`
only as deliberate local reset operations.

The launcher also persists its already-DP-protected FAISS values and
non-content vector metadata under the same ignored local-demo root so a clean
restart can serve prior local-demo records. It never snapshots plaintext
chunks, raw embedding responses, DEKs, ABE material, or master keys.

Protected mode requires `HP_RAG_PROTECTED_MODE=true`, `HP_RAG_STORAGE_PROVIDER=minio`,
`HP_RAG_HE_PROVIDER=tenseal`, Ollama embedding and generation models/dimension,
output-DP epsilon/budget and PPRG limits, OpenABE WSL paths, MinIO endpoint/
bucket settings, and secrets injected into
`ProtectedRuntimeFactory`. Do not place signing keys, MinIO credentials, KMA
root keys, CP-ABE authority material, or datasets in `.env` or Git.

Protected composition also requires an injected `RuntimeSecrets`
`audit_pseudonymization_key` containing at least 32 random bytes. `HP_RAG_AUDIT_LOG`
selects the local JSONL audit destination (default: `var/audit/events.jsonl`);
it is not a location for application request logging and should receive
restricted filesystem permissions. Audit events use a tamper-evident hash chain
but the local file is not immutable—export or retain it in an access-controlled
operational system for deployments.

Run real provider tests when available:

```powershell
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
python -m pytest -q tests/test_openabe_envelope.py
$env:HP_RAG_RUN_OLLAMA_INTEGRATION='1'
$env:HP_RAG_EMBEDDING_MODEL='<local-model>'
python -m pytest -q tests/test_ollama_integration.py
$env:HP_RAG_RUN_OLLAMA_GENERATION_INTEGRATION='1'
$env:HP_RAG_OLLAMA_MODEL='<local-generation-model>'
python -m pytest -q tests/test_ollama_generation_integration.py
$env:HP_RAG_RUN_MINIO_INTEGRATION='1'
$env:HP_RAG_MINIO_ENDPOINT='127.0.0.1:9000'
$env:HP_RAG_MINIO_BUCKET='hp-rag-integration'
$env:HP_RAG_MINIO_SECURE='false'
$env:HP_RAG_MINIO_ACCESS_KEY='<development-access-key>'
$env:HP_RAG_MINIO_SECRET_KEY='<development-secret-key>'
python -m pytest -q tests/test_minio_integration.py
python -m pytest -q tests/test_context_reconstruction.py
```

When Python runs on the Windows host, the provider launches `wsl.exe -d Ubuntu`
to execute OpenABE. When Python runs inside Linux/WSL, it invokes native
`bash` and OpenABE tools directly; it never invokes `wsl.exe`. A full WSL
regression run also requires WSL installations of TenSEAL, OpenDP, and FAISS.

The MinIO repository is implemented with the `minio` Python client. The live
test reads only the environment variables above; do not hard-code credentials.
With a working Docker Desktop daemon, start a dedicated local server in a
separate terminal:

```powershell
$env:MINIO_ROOT_USER=$env:HP_RAG_MINIO_ACCESS_KEY
$env:MINIO_ROOT_PASSWORD=$env:HP_RAG_MINIO_SECRET_KEY
docker run --rm --name hp-rag-minio-integration -p 127.0.0.1:9000:9000 -p 127.0.0.1:9001:9001 --env MINIO_ROOT_USER --env MINIO_ROOT_PASSWORD minio/minio server /data --console-address ':9001'
```

Use a dedicated test bucket and validate against a real server before deployment.
The opt-in test passed against the local Windows MinIO container on 2026-08-24.

`docker run --rm` only removes the container when the process exits cleanly.
If a prior session's `docker run` was killed rather than stopped cleanly (or
`docker stop` was used without a follow-up), the container object can persist
and block reuse of `--name hp-rag-minio-integration` with `Conflict... the
container name "/hp-rag-minio-integration" is already in use`. `docker stop
hp-rag-minio-integration` alone does not fix this -- it only stops the
process, the container object still exists. Run `docker rm
hp-rag-minio-integration` first, then re-run the `docker run` command above.

Protected runtime composition also requires an injected `PolicyRepository`
containing the policies assigned during ingestion. Context reconstruction fails
closed when that repository is unavailable or a candidate policy is missing.
Protected generation must call `runtime.generation.generate(...)`; it never
accepts a caller-provided plaintext context. That call always applies bounded
PPRG and the OpenDP output release/abstain mechanism before returning a model
response. Configure its separate budget with
`HP_RAG_DP_OUTPUT_EPSILON`, `HP_RAG_DP_OUTPUT_BUDGET_EPSILON`,
`HP_RAG_OUTPUT_PRIVACY_MAX_ITERATIONS`, and
`HP_RAG_OUTPUT_PRIVACY_MAX_RESPONSE_CHARACTERS`. These are research parameters,
not GDPR-mandated values; do not use the embedding budget for output releases.

The Phase 21 stagewise experiment adapter (`experiments/hp_rag/workload.py`,
used by `evaluation.stagewise.runner --run-protected`) is a **separate**
composition path from `ProtectedRuntimeFactory` and does not read the
variables above. It reads its own `HP_RAG_EMBEDDING_DP_EPSILON` and
`HP_RAG_OUTPUT_DP_EPSILON` (both default `1.0` if unset) to control the DP
epsilon used for embedding protection and the output-privacy release
decision within that experiment run only. Do not conflate the two variable
families: `HP_RAG_DP_OUTPUT_EPSILON`/`HP_RAG_DP_OUTPUT_BUDGET_EPSILON`
configure the normal protected runtime's generation path;
`HP_RAG_EMBEDDING_DP_EPSILON`/`HP_RAG_OUTPUT_DP_EPSILON` configure only the
Phase 21 stagewise experiment adapter. See `EXPERIMENTS.md` "Recommended
embedding-DP epsilon sweep" and `PRIVACY.md` "Measured epsilon/utility
characteristic" for why the experiment-adapter epsilon default of `1.0`
collapses retrieval quality for this project's embeddings and how to sweep
it.

Protected composition additionally requires an injected
`DocumentIngestionService` for `runtime.continual_learning`. Call
`runtime.continual_learning.ingest(request_id, document, requested_by,
credential)` (or `retry` with the same request ID) rather than writing MinIO,
policies, FAISS, or KMA records independently. Its non-content recovery files
are `<HP_RAG_STORAGE_ROOT>/continual/versions.json` and
`<HP_RAG_STORAGE_ROOT>/continual/operations.json`; keep both on restricted
storage with the deletion journal and audit log. A process-restart recovery
must supply the same document/version through this boundary; do not manually
open an `updating` version.

The optional local audit-read service is intended for an authenticated,
policy-assigned audit resource. It reuses IAM and PEP and records each read;
do not expose the audit JSONL file directly through a web server or debugging
endpoint.

Protected composition writes retryable, non-content deletion-operation state to
`<HP_RAG_STORAGE_ROOT>/deletion/operations.json`. Keep that state and the audit
log on restricted storage. Invoke `runtime.deletion.delete(request, credential)`
with an IAM-authenticated requester and a nonempty business reason; retry the
same request identifier after a partial failure. The current implementation
removes protected runtime representations and destroys per-chunk keys; it does
not delete original dataset source files or claim model-weight unlearning.

## Phase 20 Enron baseline

The baseline is a separate plaintext comparison system. It must never import
or use HP-RAG IAM, policy enforcement, encryption, ABE/KMA, OpenDP, CKKS,
PPRG, or deletion services.

```powershell
cd enron_rag
python -m pip install -r requirements.txt
python verify_baseline.py
python analyze_results.py --results results/latency_clean.json
```

The verified Windows/Python 3.12 dependency set pins Torch 2.10.0 with
Torchvision 0.25.0; mixing the former with Torchvision 0.23.0 prevents
SentenceTransformers from importing. For a new evaluation, first check the
configured canonical Ollama model with `ollama list`, then use a new run name:

```powershell
python evaluate.py --split dev --n 100 --seed 42 --run_name baseline_YYYYMMDD
```

Evaluation, normalization, and index construction refuse to overwrite prior
artifacts unless `--overwrite` is supplied. Prefer the `ENRON_BASELINE_*_DIR`
environment overrides for a new corpus/index/result location. Do not substitute
an available Ollama model for the configured baseline model without recording
the experimental deviation and keeping its result separately named.

## Phase 21 ablation experiments

The ablation catalog is not a protected-runtime setting. Do not set
`HP_RAG_ABLATION_VARIANT` for an application or factory: both fail closed if it
is present. Write the immutable condition catalog and import the validated
historical baseline result without modifying its source file:

```powershell
python -m hp_rag.experiments.ablations write-catalog --output var/experiments/phase21/phase21-catalog.json
python -m hp_rag.experiments.ablations import-baseline --source-results enron_rag/results/latency_clean.json --content-id-map enron_rag/index/content_clusters.json --output-dir var/experiments/phase21/results --experiment-id phase21_baseline_latency_clean
```

The bounded real-provider adapter calls only the existing services listed in
the selected catalog condition and emits numeric/non-content metrics. Supply
MinIO credentials through the local secret configuration (do not put them in
the command, source, or result artifact), configure the verified providers,
then execute an immutable condition:

```powershell
$env:HP_RAG_OLLAMA_BASE_URL='http://127.0.0.1:11434'
$env:HP_RAG_EMBEDDING_MODEL='llama3.2:1b'
$env:HP_RAG_OLLAMA_MODEL='llama3.2:1b' # full_hp_rag only
$env:HP_RAG_MINIO_ENDPOINT='127.0.0.1:9000'
$env:HP_RAG_MINIO_BUCKET='hp-rag-phase21'
$env:HP_RAG_MINIO_SECURE='false'
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
python -m hp_rag.experiments.workload --variant full_hp_rag --sample-size 2 --seed 21 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase21\full_hp_rag') --output-dir var/experiments/phase21/results
```

The sample is selected reproducibly from EnronQA development data by seed but
the real OpenDP release is randomized. The recorder rejects overwrite,
protected payload field names, nonnumeric per-query data, and a metric marked
available for a disabled layer. `var/experiments/` is generated research
evidence and is deliberately not committed; retain it under the project's
controlled experiment storage.

## Phase 22 performance/scalability experiments

Phase 22 is an experiment-only observer over the Phase 21 real-provider
workload. It does not enable a lower-security runtime. Do not set
`HP_RAG_PERFORMANCE_EXPERIMENT` for a normal application: configuration fails
closed. Supply existing MinIO credentials through the local secret setup, then
run a unique append-only measurement:

```powershell
$env:HP_RAG_OLLAMA_BASE_URL='http://127.0.0.1:11434'
$env:HP_RAG_EMBEDDING_MODEL='llama3.2:1b'
$env:HP_RAG_OLLAMA_MODEL='llama3.2:1b' # full_hp_rag only
$env:HP_RAG_MINIO_ENDPOINT='127.0.0.1:9000'
$env:HP_RAG_MINIO_BUCKET='hp-rag-phase22'
$env:HP_RAG_MINIO_SECURE='false'
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
python -m hp_rag.experiments.performance --variant baseline_abe_dp_he --sample-size 3 --seed 22 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase22\n3') --output-dir var/experiments/phase22/results
```

Use `--variant baseline` to import the canonical historical baseline read-only.
The runner uses `phase22/` objects under the dedicated bucket and deletes
successful-run temporary encrypted records/KMA material; remove the dedicated
WSL authority directory after a batch. Preserve failure artifacts: they
contain only error class and stage.

## Phase 19 frontend and API

The light-only Next.js frontend is in `frontend/`:

```powershell
cd frontend
npm ci
npm run typecheck
npm run lint
npm run build
$env:HP_RAG_BACKEND_URL='http://127.0.0.1:8000'
npm run dev
```

The checked-in lockfile includes the ESLint 9 flat-config compatibility
dependency used to apply Next.js 15's `next/core-web-vitals` rules.

`HP_RAG_BACKEND_URL` is a server-side proxy target, not a secret. Explicitly
compose `FrontendHttpApplication` from real protected services, an external
`LoginProvider`, and an `AuditAccessService` adapter before exposing it. Do not
issue tokens from user IDs, expose the Python API without TLS/CORS review, or
enable the audit view without its separate IAM/PEP authorization adapter.

## Final audit verification

The final master-spec audit ran the ordinary backend suite, focused API and
baseline checks, compilation/startup, and provider smokes. Run ordinary checks
without provider credentials first:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m compileall -q hp_rag enron_rag tests
python -m hp_rag
```

The real OpenABE suite needs the verified WSL root and must run in a host
environment permitted to access WSL. MinIO and Ollama remain explicit opt-in
smokes; use the existing setup sections and inject credentials only through
the process environment. See `COMPLIANCE_AUDIT.md` and `TEST_STATUS.md` for
the final evidence and the intentionally unverified production-TLS boundary.
