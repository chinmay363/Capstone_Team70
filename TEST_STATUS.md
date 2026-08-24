# Test Status

Last local run: 2026-08-24

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

Windows result: **70 passed, 6 skipped**.

- Unit/component coverage: domain/configuration, IAM, PIP/PDP/PEP, KMA,
  classification, dataset adaptation, ingestion, encrypted storage, OpenDP,
  FAISS, query minimization, and TenSEAL.
- Security integration coverage: IAM-authenticated PEP capability issuance,
  forged-decision rejection by KMA, role/department/clearance/purpose denial,
  encrypted storage, DP-attested FAISS insertion, CKKS candidate refinement,
  lifecycle exclusion, and encrypted MinIO-record serialization.
- OpenABE host-dispatch tests verify Windows → `wsl.exe` and Linux/WSL → native
  `bash`. The real Ubuntu/WSL OpenABE suite passed: **5 passed** with
  `HP_RAG_OPENABE_ROOT=/home/chinmay/hp-rag-provider-build/openabe`.
- Skips in the Windows run: five OpenABE tests lack the configured WSL root;
  one Ollama smoke test requires `HP_RAG_RUN_OLLAMA_INTEGRATION=1` and a local
  embedding model.

The MinIO test uses a deterministic client double. A live MinIO integration
test remains an external validation requirement.

The attempted full Ubuntu/WSL suite is blocked by missing WSL Python packages:
TenSEAL, OpenDP, and FAISS. The independently requested OpenABE suite executed
successfully there.
