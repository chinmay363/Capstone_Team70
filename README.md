# HP-RAG

HP-RAG is a research prototype for hierarchical privacy-preserving enterprise
RAG. `baselines/` is the independent plaintext control package; `hp_rag/`
contains the protected implementation.

## Current state

Phases 0–22 are implemented and final-audited. Phase 21 provides real bounded protected
ablations, and Phase 22 provides append-only real-provider performance and
scalability measurements while preserving the canonical baseline unchanged.
The canonical baseline real-generation condition remains subject to the
documented local Ollama capacity blocker.
The protected path includes versioned continual
learning, deletion/unlearning, and a light-only Next.js/TypeScript frontend
that communicates only with backend-authoritative APIs. Real containerized OpenABE,
Windows-host Ollama, and live Windows MinIO verification remain documented in
the implementation status.

Protected runtime composition enforces IAM → PIP → PDP → PEP → signed
authorization capability → KMA → encrypted resource operation. It requires
OpenABE CP-ABE, MinIO encrypted-object storage, Ollama embeddings and
generation, OpenDP, FAISS, TenSEAL, and an injected assigned-policy repository.
A normal
`python -m hp_rag` call is only a non-protected
configuration check and rejects `HP_RAG_PROTECTED_MODE=true`.

## Local protected demo

An explicit loopback-only local demo launcher now composes the real protected
runtime, local password-hash verifier, durable prototype user/policy records,
and authorized audit reader. It is separate from the safe startup command and
requires `HP_RAG_LOCAL_DEMO=true` plus all real OpenABE, MinIO, Ollama,
OpenDP, TenSEAL, and FAISS configuration. After setting the documented local
environment, run:

```powershell
python -m hp_rag.api bootstrap
python -m hp_rag.api bootstrap-users
python -m hp_rag.api serve
```

The first `serve` prepares the configured protected dataset through the real
ingestion path; compatible later starts reuse the manifest, encrypted MinIO
records, and persisted DP-protected FAISS snapshot. Check `GET /api/health`
before querying. Use `python -m hp_rag.api serve --rebuild` only for an
intentional corpus/configuration change.

Then, in `frontend/`, set `HP_RAG_BACKEND_URL=http://127.0.0.1:8000` and run
`npm run dev`. The complete copy-paste setup, demo users, provider startup,
workflow, reset, shutdown, and troubleshooting instructions are in
[RUN_PROJECT.md](RUN_PROJECT.md). This launcher is a development prototype,
not production IAM, TLS, KMS, or service-deployment infrastructure.

The existing `enron_rag` implementation remains the non-private comparison
baseline. Its retrieval and generation behavior is not part of the HP-RAG
privacy path.

`baselines.financebench` is a second independent plaintext comparator. It
builds local FAISS/BM25 artifacts, performs dense/BM25/hybrid retrieval with
an explicit global or document-scoped mode, optionally reranks plaintext
chunks, and generates grounded answers through local Ollama. It remains
separate from scoring-only `evaluation.financebench` and from the protected
HP-RAG runtime.

Its independent verification commands are:

```powershell
python -m baselines.enron.verify_baseline
python -m evaluation.enron.analyze_results --results baselines/enron/results/latency_clean.json
```

## Validation

```powershell
python -m compileall -q hp_rag enron_rag tests
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m hp_rag
```

See [the repository map](docs/repository/REPOSITORY_MAP.md) for orientation,
[implementation status](docs/project/IMPLEMENTATION_STATUS.md) for verification
evidence, [the compliance audit](docs/security/COMPLIANCE_AUDIT.md) for the
final requirement trace, and [development setup](docs/development/DEVELOPMENT.md)
for provider setup.
