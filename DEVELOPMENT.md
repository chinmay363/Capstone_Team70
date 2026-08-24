# Development

## Requirements

- Python 3.11 or newer (the current environment uses Python 3.12)
- Optional local Ollama installation for the preserved baseline
- Node.js and a supported package manager will be required when the Next.js
  frontend is introduced

## Setup and validation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m hp_rag
python -m pytest
```

The startup check creates `data/enron/raw`, `data/enron/processed`, and local
runtime directories as selected by environment configuration. It does not
download data, start a server, or contact external services.

## Configuration

Use `.env.example` as the complete key list. Model identifiers, service URLs,
DP experiment parameters, provider selections, paths, and IAM issuer/TTL are
configured with environment variables. `HP_RAG_IAM_TOKEN_SIGNING_KEY_REFERENCE`
identifies a secret-provider reference; the signing key itself is never
configured in the example file. Do not store master keys, credentials,
datasets, or generated indices in version control.

## Baseline development

The baseline's dependencies and scripts are in `enron_rag/`. It requires the
EnronQA dataset, sentence-transformer model downloads, index artifacts, and a
locally running Ollama model. These prerequisites are not needed for the
Phase 0 test suite.

## Planned dependencies

FAISS is already used by the baseline. OpenDP, an ABE implementation,
Microsoft SEAL/CKKS bindings, MinIO, a database, HTTP backend framework, and
Next.js will only be added with their respective phases after evaluating
availability and security implications.

The Phase 3 local KMA provider is instantiated explicitly with a root-key
file path, normally under ignored `var/`. Do not create or commit a root-key
file manually. A production deployment must replace this provider with a KMS
or HSM-backed implementation.

Phase 7 uses a real OpenABE CP-ABE command provider in WSL Ubuntu. Configure
the absolute WSL build path before running its integration tests:

```powershell
$env:HP_RAG_OPENABE_ROOT='/home/<user>/hp-rag-provider-build/openabe'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_openabe_envelope.py
```

The provider invokes `oabe_setup`, `oabe_keygen`, `oabe_enc`, and `oabe_dec`.
Build OpenABE with its documented Ubuntu dependencies. The verified Ubuntu
24.04 build used a local x86_64 RELIC configuration, an upstream compatibility
adjustment to RELIC's BLAKE reference-type alignment, and compile-local
standard C++ header injection for older OpenABE sources. Run OpenABE's own
test suite and the HP-RAG integration tests after every rebuild. Store the
authority directory in the WSL Linux filesystem, never in the application
database or repository.

Phase 8 uses Ollama's local embedding endpoint. Set
`HP_RAG_OLLAMA_BASE_URL` and `HP_RAG_EMBEDDING_MODEL`; optionally set
`HP_RAG_EMBEDDING_DIMENSION` when the selected model supports a requested
dimension. The provider submits batches with truncation disabled, so an input
that exceeds the model context window fails rather than being silently
shortened. Embedding tests use a local HTTP fake and do not require a running
Ollama service. Raw Phase 8 vectors are intentionally transient; do not add a
vector persistence mechanism before Phase 9 DP protection is implemented.
