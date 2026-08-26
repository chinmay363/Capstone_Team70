# HP-RAG

HP-RAG is a research prototype for hierarchical privacy-preserving enterprise
RAG. The preserved `enron_rag/` directory is a plaintext baseline; the modular
`hp_rag/` package contains the protected architecture under remediation.

## Current state

Phases 0–22 are implemented and final-audited. Phase 21 provides real bounded protected
ablations, and Phase 22 provides append-only real-provider performance and
scalability measurements while preserving the canonical baseline unchanged.
The canonical baseline real-generation condition remains subject to the
documented local Ollama capacity blocker.
The protected path includes versioned continual
learning, deletion/unlearning, and a light-only Next.js/TypeScript frontend
that communicates only with backend-authoritative APIs. Real OpenABE/WSL,
Windows-host Ollama, and live Windows MinIO verification remain documented in
the implementation status.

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

Its independent verification commands are:

```powershell
cd enron_rag
python verify_baseline.py
python analyze_results.py --results results/latency_clean.json
```

## Validation

```powershell
python -m compileall -q hp_rag enron_rag tests
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m hp_rag
```

See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for verification
evidence, [COMPLIANCE_AUDIT.md](COMPLIANCE_AUDIT.md) for the final requirement
trace, and [DEVELOPMENT.md](DEVELOPMENT.md) for provider setup.
