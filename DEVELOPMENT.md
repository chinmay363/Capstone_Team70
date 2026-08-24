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

Phase 7 requires a maintained CP-ABE Python binding or an approved external
CP-ABE service. The current Windows/Python 3.12 environment has no installed
`charm`, `openabe`, `pyopenabe`, or `abe` module, and the package index did
not provide `charm-crypto`. Do not replace this requirement with a no-op or
KMA-only wrapper.

Charm-Crypto v0.63 was then evaluated from official source. Its Windows build
failed during metadata generation with `WinError 2` while updating
`charm/config.py`; the host also lacks `make`, `flex`, `bison`, and detectable
PBC/GMP/OpenSSL development packages. WSL2 is currently inaccessible with
`Wsl/EnumerateDistros/Service/E_ACCESS_DENIED`. Once service access is
restored, install Ubuntu and build OpenABE with its documented dependencies;
OpenABE provides CP-ABE operations and remains the next real-provider option.
