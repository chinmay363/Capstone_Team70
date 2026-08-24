# HP-RAG

HP-RAG is a research prototype for hierarchical privacy-preserving enterprise
RAG. The preserved `enron_rag/` directory is a plaintext baseline; the modular
`hp_rag/` package contains the protected architecture under remediation.

## Current state

Phases 0–6 are implemented as modular backend components. Remediation has
integrated Phases 7–15 into a protected composition path. Real OpenABE/WSL,
Windows-host Ollama embeddings and generation, and live Windows MinIO
verification now pass. Chunk-level authorization and minimal context
reconstruction feed local Ollama generation only after authorization; responses
then pass bounded PPRG checks, structured-PII/secret controls, and a separately
accounted OpenDP output-release gate. Do not begin Phase 16.

Protected runtime composition enforces IAM → PIP → PDP → PEP → signed
authorization capability → KMA → encrypted resource operation. It requires
OpenABE CP-ABE, MinIO encrypted-object storage, Ollama embeddings and
generation, OpenDP, FAISS, TenSEAL, and an injected assigned-policy repository.
A normal
`python -m hp_rag` call is only a non-protected
configuration check and rejects `HP_RAG_PROTECTED_MODE=true`.

The existing `enron_rag` implementation remains the non-private comparison
baseline. Its retrieval and generation behavior is not part of the HP-RAG
privacy path.

## Validation

```powershell
python -m compileall -q hp_rag tests
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m hp_rag
```

See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for verification
evidence and [DEVELOPMENT.md](DEVELOPMENT.md) for provider setup.
