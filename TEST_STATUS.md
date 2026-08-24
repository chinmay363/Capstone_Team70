# Test Status

Last local run: 2026-08-24

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

Windows result: **81 passed, 7 skipped**.

- Unit/component coverage: domain/configuration, IAM, PIP/PDP/PEP, KMA,
  classification, dataset adaptation, ingestion, encrypted storage, OpenDP,
  FAISS, query minimization, and TenSEAL.
- Security integration coverage: IAM-authenticated PEP capability issuance,
  forged-decision rejection by KMA, role/department/clearance/purpose denial,
  encrypted storage, DP-attested FAISS insertion, CKKS candidate refinement,
  lifecycle exclusion, and encrypted MinIO-record serialization.
- Phase 13 security coverage: IAM credential/request binding, candidate-to-
  policy resolution, per-chunk role/department/clearance/purpose/dataset/
  lifecycle denial, missing-policy denial, KMA-backed decryption only after
  PEP allow, and FAISS→CKKS candidate handoff to minimal authorized context.
- OpenABE host-dispatch tests verify Windows → `wsl.exe` and Linux/WSL → native
  `bash`. The real Ubuntu/WSL OpenABE suite passed: **5 passed** with
  `HP_RAG_OPENABE_ROOT=/home/chinmay/hp-rag-provider-build/openabe`.
- Real Ollama Windows-host smoke: **1 passed** with explicitly configured
  `llama3.2:1b`. `/api/tags` confirmed the model and `/api/embed` returned a
  finite 2048-dimensional vector. The test verifies returned model/dimension
  metadata and the transient provider boundary; protected runtime composition
  selecting `OllamaEmbeddingProvider` is covered separately.
- Real MinIO integration: **1 passed** against the live Windows local MinIO
  container. The opt-in test writes and reads an encrypted record, preserves
  ciphertext/metadata and the opaque CP-ABE DEK, and rejects plaintext chunk,
  plaintext DEK, ABE root-secret, and KMA root-secret sentinel data.
- Skips in the Windows run: five OpenABE tests lack the configured WSL root;
  the real Ollama and MinIO tests require explicit opt-in provider
  configuration.

The attempted full Ubuntu/WSL suite is blocked by missing WSL Python packages:
TenSEAL, OpenDP, and FAISS. The independently requested OpenABE suite executed
successfully there.
