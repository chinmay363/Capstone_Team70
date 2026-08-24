# Test Status

Last local run: 2026-08-24

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

Result: **68 passed, 6 skipped**.

- Unit/component coverage: domain/configuration, IAM, PIP/PDP/PEP, KMA,
  classification, dataset adaptation, ingestion, encrypted storage, OpenDP,
  FAISS, query minimization, and TenSEAL.
- Security integration coverage: IAM-authenticated PEP capability issuance,
  forged-decision rejection by KMA, role/department/clearance/purpose denial,
  encrypted storage, DP-attested FAISS insertion, CKKS candidate refinement,
  lifecycle exclusion, and encrypted MinIO-record serialization.
- Skips: five real OpenABE tests require `HP_RAG_OPENABE_ROOT` plus working
  WSL; one Ollama smoke test requires `HP_RAG_RUN_OLLAMA_INTEGRATION=1` and a
  configured local model.

The MinIO test uses a deterministic client double. A live MinIO integration
test remains an external validation requirement.
