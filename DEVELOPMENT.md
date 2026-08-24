# Development

Use Python 3.11+ and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

Protected mode requires `HP_RAG_PROTECTED_MODE=true`, `HP_RAG_STORAGE_PROVIDER=minio`,
`HP_RAG_HE_PROVIDER=tenseal`, an Ollama embedding model/dimension, OpenABE WSL
paths, MinIO endpoint/bucket settings, and secrets injected into
`ProtectedRuntimeFactory`. Do not place signing keys, MinIO credentials, KMA
root keys, CP-ABE authority material, or datasets in `.env` or Git.

Run real provider tests when available:

```powershell
$env:HP_RAG_OPENABE_ROOT='/home/<user>/openabe'
python -m pytest -q tests/test_openabe_envelope.py
$env:HP_RAG_RUN_OLLAMA_INTEGRATION='1'
$env:HP_RAG_EMBEDDING_MODEL='<local-model>'
python -m pytest -q tests/test_ollama_integration.py
```

When Python runs on the Windows host, the provider launches `wsl.exe -d Ubuntu`
to execute OpenABE. When Python runs inside Linux/WSL, it invokes native
`bash` and OpenABE tools directly; it never invokes `wsl.exe`. A full WSL
regression run also requires WSL installations of TenSEAL, OpenDP, and FAISS.

The MinIO repository is implemented with the `minio` Python client; configure
a dedicated bucket and validate it against a real server before deployment.
