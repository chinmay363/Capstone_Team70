# FinanceBench Evaluation

## Modes

`FinanceBenchEvaluator` reports these modes independently:

- `global_retrieval`: search the complete ingested FinanceBench corpus.
- `document_scoped_retrieval`: apply the benchmark-linked source-document
  scope before candidate retrieval.

Do not aggregate or compare these as a single retrieval metric. A
document-scoped run is a diagnostic for retrieval/reranking/generation inside a
known source document, not a global-corpus retrieval result.

## Metrics

For each mode the evaluator reports Recall@1/3/5/10, MRR, nDCG@10, evidence
retrieval success, normalized exact match, token F1, numeric answer accuracy,
overall answer accuracy, mean retrieval/reranking/generation/privacy-overhead
latency, median end-to-end latency, and p95 end-to-end latency. Numeric
accuracy accepts the first numeric answer within 1% (minimum absolute
tolerance 0.01); review this choice before comparing results with a different
FinanceBench protocol.

The output artifact stores metrics, question IDs, ranks/success flags, and
latencies. It does not store question text, gold answers, generated answers,
context, tokens, vectors, or keys.

## Ablations

`RETRIEVAL_ABLATIONS` defines the explicit quality configurations:

1. `dense_only`
2. `bm25_only`
3. `dense_bm25`
4. `dense_bm25_metadata`
5. `dense_bm25_reranker`
6. `optimized_baseline`
7. `full_hp_rag`

The optimized baseline and full HP-RAG must use the same adapter, chunking,
dense/BM25/fusion, scope, reranker, calculator configuration, and generation
model. Their difference is the explicitly selected privacy/security layers.
Existing immutable Phase 21 Enron artifacts are not altered by this catalog.

## Executed local smoke — 2026-08-30

The local supplied-evidence-page corpus contained 168 deduplicated documents
and 150 question records. A deliberately small global BM25-only retrieval
smoke used the first two question records (`N=2`), no embedding model, no
reranker, no protected provider composition, and no generation model. Its
Recall@10 was `0.0`; answer accuracy was not measured because generation was
not invoked. This validates adapter/index wiring only and must not be reported
as a FinanceBench benchmark result.

## Commands

Inspect the non-private FinanceBench baseline adapter and available document
count without creating an index:

```powershell
python -c "from pathlib import Path; from baselines.financebench import FinanceBenchAdapter; a=FinanceBenchAdapter(Path('data/financebench')); print(sum(1 for _ in a.iter_documents())); print(sum(1 for _ in a.iter_questions()))"
```

The independent plaintext baseline builds and persists a normalized-chunk
FAISS index plus a BM25 index under `index/financebench_baseline/` by default.
It supports dense-only, BM25-only, and hybrid RRF retrieval, with explicit
global or benchmark-linked document-scoped modes. It optionally reranks
plaintext chunks with a local cross-encoder and uses Ollama to generate a
grounded answer. This baseline has no OpenABE, IAM, PIP/PDP/PEP, KMA, OpenDP,
CKKS, PPRG, or protected-storage dependency.

Build the indexes without running generation, then produce a small smoke
artifact, an optimized document-scoped artifact, or the full public artifact:

```powershell
python -m baselines.financebench.runner --dataset-path data/financebench --build-only
python -m baselines.financebench.runner --dataset-path data/financebench --limit 10 --output results/financebench_smoke.json
python -m baselines.financebench.runner --dataset-path data/financebench --retrieval-mode document_scoped_retrieval --reranker --calculator --output results/financebench_scoped.json
python -m baselines.financebench.runner --dataset-path data/financebench --output results/financebench_all.json
```

Each baseline artifact is an envelope with dataset/configuration metadata and
a `predictions` map. Each prediction includes question/source IDs, answer,
retrieved chunk IDs, citation metadata, retrieval mode, model, timings, and a
non-private configuration summary. It intentionally excludes HP-RAG security
fields. The evaluator also accepts the older direct prediction map format.

Score a completed baseline or HP-RAG prediction artifact. The evaluator reads
the prediction map/envelope and emits only metrics, question IDs, ranks, and
latencies; it does not implement retrieval or generation.

```powershell
python -m evaluation.financebench.runner --dataset-path data/financebench --predictions results/financebench_all.json --mode global_retrieval --output results/financebench_global_metrics.json --max-questions 25
python -m evaluation.financebench.runner --dataset-path data/financebench --predictions results/financebench_scoped.json --mode document_scoped_retrieval --output results/financebench_scoped_metrics.json --max-questions 25
```

`baselines.financebench.runner` composes its own plaintext adapter, retriever,
generator, and optional calculator; callers do not need to inject providers for
normal runs. Dependency injection remains available only for tests.
For protected ingestion, explicitly compose the existing real-provider runtime,
then pass `hp_rag.datasets.FinanceBenchDatasetAdapter(Path('data/financebench'), source_mode='evidence')`
and `runtime.continual_learning` to `DatasetIngestionRunner().ingest(...)`.
The caller must provide a valid IAM credential and a user authorized for the
`financebench` dataset. No evaluation result has been fabricated by this
implementation; run the commands after controlled ingestion and record the
split, N, model, retrieval configuration, and mode with every result.
