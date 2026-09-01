# Supported Commands

Run commands from the repository root.

## Verification

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m compileall -q hp_rag baselines evaluation experiments tests
```

## Software testing metrics

The normal metrics suite is safe for a development machine: real MinIO and
Ollama tests retain their existing opt-in skips. It measures software-test
quality only; RAG benchmark metrics remain separate.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -p pytest_cov tests --cov=hp_rag --cov=baselines --cov=evaluation --cov=experiments --cov-branch --cov-report=term-missing --cov-report=html:htmlcov --cov-report=json:coverage.json --cov-report=xml:coverage.xml --junitxml=test-results.xml --durations=20
python -m evaluation.testing.summarize --coverage coverage.json --junit test-results.xml --output-dir results/testing
```

Open the HTML report with `Start-Process .\htmlcov\index.html`. For a faster
run without HTML, omit `--cov-report=html:htmlcov`; `--durations=20` prints the
20 slowest tests. A future enforcement-only run may add
`--cov-fail-under=<threshold>`; no threshold is enabled by default.

Real provider integrations remain opt-in:

```powershell
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
python -m pytest -q tests/integration/test_openabe_envelope.py

$env:HP_RAG_RUN_MINIO_INTEGRATION='1'
python -m pytest -q tests/integration/test_minio_integration.py

$env:HP_RAG_RUN_OLLAMA_INTEGRATION='1'
python -m pytest -q tests/integration/test_ollama_integration.py

$env:HP_RAG_RUN_OLLAMA_GENERATION_INTEGRATION='1'
python -m pytest -q tests/integration/test_ollama_generation_integration.py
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

Build reusable plaintext FAISS and BM25 artifacts (written under the ignored
`index/financebench_baseline/` location), then run a bounded or full public
subset. The default is hybrid retrieval; add `--reranker` and `--calculator`
for the optimized plaintext configuration when the local models are available.

```powershell
python -m baselines.financebench.runner --dataset-path data/financebench --build-only
python -m baselines.financebench.runner --dataset-path data/financebench --limit 10 --output results/financebench_smoke.json
python -m baselines.financebench.runner --dataset-path data/financebench --retrieval-mode document_scoped_retrieval --reranker --calculator --output results/financebench_scoped.json
python -m baselines.financebench.runner --dataset-path data/financebench --output results/financebench_all.json
python -m evaluation.financebench.runner --dataset-path data/financebench --predictions results/financebench_all.json --mode global_retrieval --output results/financebench_all_metrics.json
```

`evaluation.financebench` remains scoring-only. The protected
`hp_rag.datasets.FinanceBenchDatasetAdapter` remains a separate ingestion
adapter and is never imported by the plaintext baseline.

## Stage-wise evaluation

The cumulative, evaluation-only E0--E5 runner preserves baseline metric
definitions and writes status-bearing artifacts under `results/stagewise/`.
It never disables normal HP-RAG protections. See
[STAGEWISE_EVALUATION.md](../evaluation/STAGEWISE_EVALUATION.md) for provider
requirements and all stage commands.

```powershell
python -m evaluation.stagewise.runner --dataset enron --stage E0 --n 20 --seed 42 --generation-model llama3.2:1b
python -m evaluation.stagewise.runner --dataset financebench --stage E0 --n 20 --generation-model llama3.2:1b --index-dir index/financebench_stagewise_n20
```

## External provider integrations

- MinIO: set `HP_RAG_RUN_MINIO_INTEGRATION=1` and the documented
  `HP_RAG_MINIO_*` values, then run `python -m pytest -q tests/integration/test_minio_integration.py`.
- Ollama embeddings: set `HP_RAG_RUN_OLLAMA_INTEGRATION=1`, then run
  `python -m pytest -q tests/integration/test_ollama_integration.py`.
- Ollama generation: set `HP_RAG_RUN_OLLAMA_GENERATION_INTEGRATION=1`, then run
  `python -m pytest -q tests/integration/test_ollama_generation_integration.py`.
# Stagewise controlled evaluation (provider parity)

Use the same Ollama embedding provider/model on E0 through E5.  E1--E5 also
require `--run-protected` and the `HP_RAG_MINIO_*`/`HP_RAG_OPENABE_IMAGE`
provider settings.  Use a fresh output root; stage artifacts are immutable.

```powershell
python -m evaluation.stagewise.runner --dataset enron --stage E0 --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --ollama-base-url http://127.0.0.1:11434 --generation-model llama3.2:1b --output-root results/stagewise/enron-n20
python -m evaluation.stagewise.module_benchmark --dataset enron --module dp --mode live --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --live-adapter package.module:factory --output-root results/stagewise/enron-n20
```

On this development laptop, use `--dry-run`; it never invokes providers or
builds indexes.  Fixture module checks remain available with `--mode fixture
--input <fixture.json>`.
