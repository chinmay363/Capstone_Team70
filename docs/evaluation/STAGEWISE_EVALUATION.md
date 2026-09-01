# Stage-wise HP-RAG evaluation

`evaluation.stagewise` is an evaluation-only orchestration layer. It never
adds a disable flag to `ProtectedRuntimeFactory` or alters fail-closed
production settings. E0 uses the independent plaintext baseline. E1--E4 are
cumulative experimental ablations; E5 observes the normal protected
composition.

## Stages

| Stage | Cumulative components |
| --- | --- |
| E0 | Plaintext baseline retrieval and generation |
| E1 | E0 + OpenABE, encrypted storage, KMA, IAM/PIP/PDP/PEP, authorization before decryption |
| E2 | E1 + OpenDP embedding/query protection, budget accounting, protected FAISS |
| E3 | E2 + TenSEAL CKKS candidate refinement and protected retrieval |
| E4 | E3 + authorized generation, citations, PPRG and output privacy |
| E5 | E4 + audit/monitoring, revocation, deletion, and lifecycle controls |

Every artifact records the Boolean component map. A value is only numeric when
measured. `BLOCKED`, `NOT_RUN`, `NOT_MEASURED`, and `NOT_APPLICABLE` use
`null`, never zero.

E4/E5 add real Ollama generation per item (`--run-protected`); the protected
IAM bearer token used for `context.reconstruct()`/`generation.generate()` is
now re-issued fresh before every item rather than once before the whole loop
(2026-09-01 fix), since a single 5-minute token could otherwise expire
partway through a large N real-generation run and BLOCK the entire stage with
`AuthenticationError: Credential has expired.`

`HP_RAG_EMBEDDING_DP_EPSILON` and `HP_RAG_OUTPUT_DP_EPSILON` (both default
`1.0`) control the DP epsilon used by E2-E5's embedding protection and E4/E5's
output-privacy release decision. The default of `1.0` is measured (2026-09-01,
real Enron N=30) to collapse `retrieval_recall_at_k` from 1.0 to roughly
0.17-0.2 once DP is enabled, because this project's actual bge-base-en-v1.5
embeddings have L1 norm approximately 21.5 despite unit L2 norm -- see
`PRIVACY.md` and `EXPERIMENTS.md` for the derivation and a recommended
epsilon-sweep procedure before treating a default-epsilon run as
representative of achievable retrieval/answer quality.

## Deterministic subsets

The runner writes content-free manifests in `results/stagewise/manifests/`.
Enron reproduces the baseline's index-filtered `dev` selection by shuffling
with the supplied seed; N=20/seed=42 is the same eligible question set at
every Enron stage. FinanceBench records its deterministic ordered input prefix.
It has no random seed option; the manifest additionally stores the source-file
hash, so changed input ordering is visible.

## Controlled provider configuration and N=20 commands

Run from the repository root. Stagewise defaults to `--embedding-provider
ollama`, so pass `--embedding-model` explicitly (or set
`HP_RAG_EMBEDDING_MODEL`). E0 and E1--E5 therefore use the same configured
Ollama embedding model. There is no Hugging Face fallback when Ollama is
selected. Use a fresh `--output-root` for every attempt: stage artifacts are
immutable for a manifest and cannot be replaced by a later live result.
On a development laptop, add `--dry-run`: it writes only the manifest and a
`NOT_RUN` artifact with reason `FULL_EVALUATION_DEFERRED_TO_MORE_POWERFUL_MACHINE`.

```powershell
# Enron
python -m evaluation.stagewise.runner --dataset enron --stage E0 --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --ollama-base-url http://127.0.0.1:11434 --generation-model llama3.2:1b --output-root results/stagewise/enron-n20
python -m evaluation.stagewise.runner --dataset enron --stage E1 --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --output-root results/stagewise/enron-n20 --run-protected
python -m evaluation.stagewise.runner --dataset enron --stage E2 --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --output-root results/stagewise/enron-n20 --run-protected
python -m evaluation.stagewise.runner --dataset enron --stage E3 --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --output-root results/stagewise/enron-n20 --run-protected
python -m evaluation.stagewise.runner --dataset enron --stage E4 --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --output-root results/stagewise/enron-n20 --run-protected
python -m evaluation.stagewise.runner --dataset enron --stage E5 --n 20 --seed 42 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --output-root results/stagewise/enron-n20 --run-protected

# FinanceBench
python -m evaluation.stagewise.runner --dataset financebench --stage E0 --n 20 --embedding-provider ollama --embedding-model <MODEL> --ollama-base-url http://127.0.0.1:11434 --generation-model llama3.2:1b --index-dir index/financebench_stagewise_n20 --output-root results/stagewise/financebench-n20
python -m evaluation.stagewise.runner --dataset financebench --stage E1 --n 20 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --index-dir index/financebench_stagewise_n20 --output-root results/stagewise/financebench-n20 --run-protected
python -m evaluation.stagewise.runner --dataset financebench --stage E2 --n 20 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --index-dir index/financebench_stagewise_n20 --output-root results/stagewise/financebench-n20 --run-protected
python -m evaluation.stagewise.runner --dataset financebench --stage E3 --n 20 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --index-dir index/financebench_stagewise_n20 --output-root results/stagewise/financebench-n20 --run-protected
python -m evaluation.stagewise.runner --dataset financebench --stage E4 --n 20 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --index-dir index/financebench_stagewise_n20 --output-root results/stagewise/financebench-n20 --run-protected
python -m evaluation.stagewise.runner --dataset financebench --stage E5 --n 20 --embedding-provider ollama --embedding-model <MODEL> --generation-model llama3.2:1b --index-dir index/financebench_stagewise_n20 --output-root results/stagewise/financebench-n20 --run-protected
```

The protected workload now consumes either Enron or FinanceBench manifests
through their respective HP-RAG dataset adapters, then reuses the same
protected experiment composition. It requires OpenABE, MinIO, KMA/IAM/policy
services, OpenDP where applicable, TenSEAL where applicable, and Ollama for
E4/E5. E4 uses the explicit `baseline_abe_dp_he_pprg` experiment condition:
it composes authorized generation and PPRG without an audit service, solely to
measure PPRG behavior and overhead. E5 remains the normal full composition.

## Metrics and reports

Existing dataset metric names are unchanged. Presentation aliases are
`answer_threshold_accuracy`/`retrieval_recall_at_k` for Enron and
`answer_accuracy`/`recall_at_5` for FinanceBench. Stage artifacts reserve
status-bearing metrics for authorized decryption/denial/exposure, DP epsilon
and budget/top-k overlap, CKKS score error/agreement/latency, PPRG leakage and
false-positive blocking, audit coverage/tamper checks, and deletion checks.
They are populated only by an adapter that actually measures them.

Focused module adapters are available through `evaluation.stagewise.benchmarks`
and `python -m evaluation.stagewise.module_benchmark --dataset <dataset>
--module <access_control|dp|ckks|pprg|audit|deletion> --mode fixture --input
<fixture.json>`. Fixture mode is retained for tests. Live mode requires a
protected-service adapter factory and a deterministic manifest, for example
`--mode live --n 20 --seed 42 --live-adapter package.module:factory`; it never
accepts fixture observations. Module commands refresh JSON and CSV reports.

`results/stagewise/<dataset>/E*.json` contains dataset, stage, manifest IDs and
hash, components, RAG configuration, metrics with statuses, failure state,
timestamp, and source artifact locations. The runner also writes
`module_comparison.json`, `module_comparison.csv`, `review_summary.json`,
`review_summary.csv`, and `fairness_report.json`. Unavailable values are null
in JSON and blank in CSV. Deltas are null whenever either input is unavailable.
