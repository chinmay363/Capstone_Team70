# HP-RAG

HP-RAG is a research prototype for hierarchical privacy-preserving enterprise
RAG. The preserved `enron_rag/` directory is a plaintext baseline; the modular
`hp_rag/` package contains the protected architecture under remediation.

## Current state

Phases 0–6 are implemented as modular backend components. Remediation has
integrated Phases 7–12 into a protected composition path. Real OpenABE/WSL
verification now passes, but Phase 7 still awaits live MinIO verification and Phase 8 awaits a real
Ollama smoke test. Do not begin Phase 13.

Protected runtime composition enforces IAM → PIP → PDP → PEP → signed
authorization capability → KMA → encrypted resource operation. It requires
OpenABE CP-ABE, MinIO encrypted-object storage, Ollama embeddings, OpenDP,
FAISS, and TenSEAL. A normal `python -m hp_rag` call is only a non-protected
configuration check and rejects `HP_RAG_PROTECTED_MODE=true`.

## Validation

```powershell
python -m compileall -q hp_rag tests
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m hp_rag
```

The latest local run recorded 68 passing tests and six explicit external
provider skips. See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for
the exact blockers and [DEVELOPMENT.md](DEVELOPMENT.md) for provider setup.
