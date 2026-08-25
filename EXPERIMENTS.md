# Experiments

No protected HP-RAG ablation result has been run in this repository state. Do
not infer protected measurements from configuration defaults, unit tests, or a
startup test.

## Phase 21 ablation framework — 2026-08-25

Phase 21 defines immutable conditions rather than editing runtime code between
measurements. Every condition has a SHA-256 configuration fingerprint and an
append-only JSON result artifact containing configuration, dataset/version,
sample size, structured metric status/value/unit, timestamp, notes, and only
numeric per-query metric records. It rejects content, prompts, responses,
embeddings, keys, DEKs, and secrets in those per-query records.

| Variant | Enabled HP-RAG layers | Execution boundary |
|---|---|---|
| `baseline` | None | Independent `enron_rag/` control |
| `baseline_abe` | AES-GCM/CP-ABE encrypted storage | Explicit experiment adapter only |
| `baseline_abe_dp` | ABE storage + DP embeddings | Explicit experiment adapter only |
| `baseline_abe_dp_he` | ABE storage + DP embeddings + CKKS refinement | Explicit experiment adapter only |
| `full_hp_rag` | All completed HP-RAG layers | Normal protected composition, observed externally |

The catalog additionally defines ABE, embedding-DP, CKKS, authorization/context/
output, and end-to-end control-vs-protected comparisons. Intermediate variants
reuse the named existing providers/services; they cannot be selected through
`ProtectedRuntimeFactory`. `HP_RAG_ABLATION_VARIANT` is rejected by both the
normal application and protected factory, so it cannot downgrade a normal
deployment. Full HP-RAG is measured with its normal all-or-nothing composition,
not with an experiment switch.

### Executed bounded condition

The framework read `enron_rag/results/latency_clean.json` once and wrote the
content-minimized Phase 21 baseline result under the ignored local experiment
directory. The source result SHA-256 is
`308be5bc41b847384e0bf938143a4f698a9f1978a3808b40337ab08da9697456`; the
source was not changed. This is a read-only derivation of the historical
EnronQA dev `n=100` baseline, not a new canonical evaluation or a protected
result. It records retrieval/answer/generation/end-to-end latency measures and
marks unavailable privacy, CKKS, authorization-context, grounding, ingestion,
embedding, ANN, storage, and deletion measures as `NOT_APPLICABLE`,
`INSUFFICIENT_DATA`, or `NOT_MEASURED` as appropriate.

The `baseline_abe`, `baseline_abe_dp`, `baseline_abe_dp_he`, and `full_hp_rag`
conditions have **not** been executed. They require a provisioned Enron
workload plus explicit adapters for the existing real OpenABE/MinIO/Ollama/
OpenDP/TenSEAL services. No values have been extrapolated from unit tests or
prior provider smokes.

### Reproducible commands

```powershell
python -m hp_rag.experiments.ablations write-catalog --output var/experiments/phase21/phase21-catalog.json
python -m hp_rag.experiments.ablations import-baseline --source-results enron_rag/results/latency_clean.json --content-id-map enron_rag/index/content_clusters.json --output-dir var/experiments/phase21/results --experiment-id phase21_baseline_latency_clean
```

For each separately executed non-baseline adapter, persist only its safe metric
payload through the same immutable recorder (never use this command as a
substitute for executing the named services):

```powershell
python -m hp_rag.experiments.ablations record-measurements --variant baseline_abe_dp_he --measurements <adapter-noncontent-metrics.json> --output-dir var/experiments/phase21/results --experiment-id <unique-run-id> --dataset enron --dataset-version enron_qa_0922
```

The measurement JSON must contain `sample_size`, `metrics`, and optional
numeric `metric_records`; unavailable metrics require no value and an explicit
status. Run `full_hp_rag` only through normally configured protected
composition, then record its externally observed metrics with
`--variant full_hp_rag`.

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
