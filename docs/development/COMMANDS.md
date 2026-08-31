# Supported Commands

Run commands from the repository root.

## Verification

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m compileall -q hp_rag baselines evaluation experiments tests
```

For a real OpenABE check, Docker must contain the local command-tool image:

```powershell
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
python -m pytest -q tests/integration/test_openabe_envelope.py
```

## Baseline Enron

```powershell
python -m baselines.enron.verify_baseline
python -m evaluation.enron.runner --split dev --n 200 --run_name baseline
```

## Protected Enron

Use the protected local-demo configuration in
[RUN_PROJECT.md](RUN_PROJECT.md), then run the backend with
`python -m hp_rag.api serve`. Protected ablations use:

```powershell
python -m experiments.hp_rag.ablations run-real --variant full_hp_rag --sample-size 2 --seed 21 --authority-directory (Join-Path (Get-Location) 'var/hp-rag-phase21') --output-dir var/experiments/phase21/results-rerun-YYYYMMDD
```

## FinanceBench

The FinanceBench baseline adapter/runner is available as
`baselines.financebench`, and `evaluation.financebench` scores the prediction
artifact it emits. `hp_rag.datasets.FinanceBenchDatasetAdapter` remains the
separate protected-runtime ingestion adapter. Both paths use the same
evaluation input format; neither silently substitutes providers.

## External provider integrations

- MinIO: set `HP_RAG_RUN_MINIO_INTEGRATION=1` and the documented
  `HP_RAG_MINIO_*` values, then run `python -m pytest -q tests/integration/test_minio_integration.py`.
- Ollama embeddings: set `HP_RAG_RUN_OLLAMA_INTEGRATION=1`, then run
  `python -m pytest -q tests/integration/test_ollama_integration.py`.
- Ollama generation: set `HP_RAG_RUN_OLLAMA_GENERATION_INTEGRATION=1`, then run
  `python -m pytest -q tests/integration/test_ollama_generation_integration.py`.
