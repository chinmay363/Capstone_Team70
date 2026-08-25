# Experiments

No HP-RAG experiment has been run in this repository state. Do not infer
protected results from configuration defaults or a startup test.

## Phase 20 baseline validation — 2026-08-25

The existing plaintext Enron baseline was validated read-only; its historical
files were not overwritten. `python enron_rag/analyze_results.py --results
enron_rag/results/latency_clean.json` analyzed the existing `latency_clean`
run: EnronQA dev, `n=100`, hybrid FAISS/BM25 retrieval, `TOP_K=5`.

| Measure | Value |
|---|---:|
| Recall@5 | 0.8400 |
| Precision@5 | 0.1680 |
| MRR | 0.6582 |
| NDCG@5 | 0.7041 |
| Exact Match | 0.1200 |
| Mean token F1 | 0.6272 |
| Threshold answer accuracy | 0.7300 |
| Retrieval latency mean | 0.6219 s |
| Generation latency mean | 1.8705 s |
| End-to-end latency mean / p95 | 2.4923 s / 3.6687 s |

This analysis adds no new answer generation and only derives metrics from the
already recorded answers/retrieved document IDs. The historical result does
not contain the new full configuration snapshot, so it remains a validated
legacy result rather than a replacement canonical run. New evaluations record
a seed, sample SHA-256, configuration snapshot, structured metrics, and CPU
time and refuse to overwrite a run name by default.

The canonical generator is `qwen2.5:7b-instruct`. It was not installed during
this validation. An explicitly labeled `llama3.1:latest` smoke reached the
existing local Ollama service but failed before output because the host exposed
896.3 MiB RAM and the model required 4.8 GiB. No substitute model, result, or
baseline metric was silently recorded.

The preserved baseline includes historical detail in `enron_rag/CHANGES.md`.
Future comparisons will include baseline, ABE, ABE+DP, ABE+DP+HE, and full
HP-RAG conditions where implemented. Every new experiment must record date,
dataset/version, exact configuration, model IDs, top-k, metrics, measured
latency/resource data, privacy cost where applicable, and limitations.
