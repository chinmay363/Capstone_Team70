# HP-RAG

HP-RAG is a research prototype for hierarchical privacy-preserving
retrieval-augmented generation (RAG) in enterprise settings. Its target
architecture separates identity and authorization, key management, data
privacy, secure retrieval, controlled generation, audit, and deletion.

The current repository has completed Phases 0–6 and contains a partial,
verified Phase 7 implementation: IAM, PIP/PDP/PEP, a prototype KMA,
per-chunk classification/policy assignment, Enron adaptation, and AES-GCM
encrypted chunk storage. CP-ABE is not implemented because no usable binding
is available in the current environment. The preserved Enron baseline remains
separate under `enron_rag/`.

## Architecture target

- Layer 1: attribute-based access control and per-chunk envelope encryption
- Layer 2: multi-granular differential privacy
- Layer 3: FAISS candidate search plus CKKS/HE candidate refinement
- Layer 4: privacy-preserving response generation

The backend is Python 3.11+; a Next.js/TypeScript frontend is planned for a
later phase. Ollama, FAISS, and the Enron dataset are external/local
dependencies configured through environment variables.

## Repository layout

```text
hp_rag/       Modular backend foundation and provider contracts
enron_rag/    Preserved legacy Enron baseline RAG
tests/        Foundation and subsystem tests
data/enron/   Configured Enron raw and processed data directories (not tracked)
var/          Local runtime state and audit output (not tracked)
```

## Quick start

Create a Python 3.11+ virtual environment, install dependencies, then copy
the example configuration.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m hp_rag
python -m pytest
```

`python -m hp_rag` validates local configuration and creates non-secret
runtime directories. It does not contact Ollama or any other external
service.

The existing baseline can be run from its directory after dataset and model
prerequisites are available:

```powershell
Set-Location enron_rag
python data_loader.py
python embed_index.py
python rag_pipeline.py
```

## Configuration

All runtime settings use `HP_RAG_` environment variables. `.env.example`
contains safe placeholders only. Never store model credentials, tokens, or
key material in the repository. See [DEVELOPMENT.md](DEVELOPMENT.md) for the
full setup and [DATASETS.md](DATASETS.md) for Enron data handling.

## Documentation

- [Implementation status](IMPLEMENTATION_STATUS.md)
- [Architecture](ARCHITECTURE.md)
- [Security](SECURITY.md)
- [Privacy](PRIVACY.md)
- [API contract](API.md)
- [Development guide](DEVELOPMENT.md)
- [Experiments](EXPERIMENTS.md)
- [Limitations](LIMITATIONS.md)
