# Experiments

Phase 21 has real bounded protected ablation measurements. They are local
integration measurements, not a replacement for the preserved historical
baseline or a full-corpus result.

## Phase 22 performance and scalability — 2026-08-25

Phase 22 adds a separate append-only performance runner,
`hp_rag.experiments.performance`. It reuses the real Phase 21 workload
adapter, records mean/median/P95/min/max only for actually observed component
timings, fingerprints provider/workload/runtime configuration, and rejects a
normal runtime carrying `HP_RAG_PERFORMANCE_EXPERIMENT`. It is not a protected
runtime mode and cannot disable any security or privacy layer.

The historical baseline was imported read-only from `latency_clean` (`n=100`,
SHA-256 `308be5bc41b847384e0bf938143a4f698a9f1978a3808b40337ab08da9697456`).
Its actual mean/median/P95 seconds were retrieval 0.621851/0.557600/1.163400,
generation 1.870495/1.757700/2.661500, and end-to-end
2.492346/2.348450/3.668700 (0.401228 queries/s). It was not rerun, altered,
or treated as sample-matched to the protected study.

Real Windows measurements used Python 3.12.1 on Windows 11, four logical
CPUs, local Docker MinIO, containerized OpenABE, Windows Ollama `llama3.2:1b`, OpenDP,
and TenSEAL. The seeded EnronQA development workload uses the first 160 words
of each opaque-source document, one 256-word chunk/document, and `top_k=2`.

| Condition | n | End-to-end mean / median / P95 | Throughput | Storage / FAISS index |
|---|---:|---:|---:|---:|
| ABE+DP+CKKS | 2 | 1.278459 / 1.278459 / 1.396863 s | 0.782192 q/s | 12,265 B / 16,429 B |
| ABE+DP+CKKS | 3 | 1.464410 / 1.270435 / 1.938057 s | 0.682869 q/s | 18,636 B / 24,621 B |
| Full HP-RAG | 2 | 35.770551 / 35.770551 / 40.838099 s | 0.027956 q/s | 12,265 B / 16,429 B |
| Full HP-RAG | 3 | 35.250778 / 36.143577 / 37.089599 s | 0.028368 q/s | 18,636 B / 24,621 B |

The ABE+DP+CKKS component means at n=2/n=3 were encryption+MinIO
0.960616/1.478810 s per chunk, batch embedding 15.365838/26.366480 s, DP
0.141919/0.150665 s per chunk, CKKS refinement 0.146031/0.145374 s per
query, and FAISS retrieval 0.147492/0.146534 s per query. Full HP-RAG n=2/n=3
recorded protected retrieval 0.159089/0.109135 s, authorization/context
reconstruction 3.477882/4.255669 s, Ollama generation+re-authorization path
30.461976/29.650872 s, and PPRG/output privacy 0.005668/0.002992 s per
query. Encrypted-object/source-byte overhead was 6.644095x at n=2 and
6.525210x at n=3. Full-path generation dominates this local host; no
statistical-significance claim is made from these small samples.

The n=4 ABE+DP+CKKS attempt reached the real Ollama embedding provider's
30-second request timeout (`ExternalServiceError` at `embedding_generation`),
so n=4 and larger protected batches were not fabricated or extrapolated. The
result directory retains a content-free failure artifact. Each successful run
removed its objects/KMA material; a Phase 22 namespace correction was verified
by an empty `phase22/` MinIO prefix and removal of the dedicated WSL authority
root after execution.

```powershell
# Credentials are supplied from local secret configuration, never committed.
python -m hp_rag.experiments.performance --variant baseline --output-dir var/experiments/phase22/results
python -m hp_rag.experiments.performance --variant baseline_abe_dp_he --sample-size 3 --seed 22 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase22\n3') --output-dir var/experiments/phase22/results
python -m hp_rag.experiments.performance --variant full_hp_rag --sample-size 3 --seed 22 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase22\full-n3') --output-dir var/experiments/phase22/results
```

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

### Executed bounded conditions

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

The real workload adapter selects two distinct EnronQA development QA/document
pairs with `seed=21`, hashes source document identifiers before creating
experiment IDs, limits each source to its first 160 words, and uses one
256-word chunk per selected document. It records no source text, answers,
prompts, raw embeddings, keys, or credentials. Its fingerprints identify the
immutable conditions; the local append-only artifacts are under ignored
`var/experiments/phase21/results/`.

| Variant | Recall@2 | Precision@2 | MRR | NDCG@2 | Search latency | Embedding latency | Extra measured cost |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_abe` | 1.0000 | 0.5000 | 0.7500 | 0.8155 | 0.003547 s | 19.218185 s | 12,339 encrypted bytes |
| `baseline_abe_dp` | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.004574 s | 13.892014 s | 12,339 bytes; embedding epsilon 2.0 |
| `baseline_abe_dp_he` | 1.0000 | 0.5000 | 0.7500 | 0.8155 | 0.098474 s | 14.151198 s | 12,339 bytes; embedding epsilon 2.0; CKKS refinement 0.096833 s |
| `full_hp_rag` | 1.0000 | 0.5000 | 0.7500 | 0.8155 | 0.166978 s | 17.375224 s | 12,339 bytes; total embedding/output epsilon 4.0 |

`full_hp_rag` also executed normal authenticated protected retrieval,
authorization-bound reconstruction, Ollama generation, and output privacy.
For the two-item run it recorded exact match 0.0000, token F1 0.0000,
reconstruction latency 4.741632 s, generation-path latency 33.967042 s, and
end-to-end latency 41.199792 s. The response itself is deliberately absent
from the artifact. CKKS is exercised by the full protected retrieval service,
but its internal refinement duration is not exposed by that service, so full
condition CKKS latency is correctly `NOT_MEASURED`, not reported as zero.

The protected runs used the verified WSL OpenABE command provider, live local
Windows Docker MinIO, Windows-host Ollama `llama3.2:1b`, OpenDP, and TenSEAL.
Each successful run deleted its temporary encrypted objects and revoked and
destroyed its temporary KMA keys. The historical `baseline` remains unchanged.
DP releases are randomized, so the seed fixes workload selection but does not
promise bit-identical numeric results across repeated DP runs.

### Reproducible commands

```powershell
python -m hp_rag.experiments.ablations write-catalog --output var/experiments/phase21/phase21-catalog.json
python -m hp_rag.experiments.ablations import-baseline --source-results enron_rag/results/latency_clean.json --content-id-map enron_rag/index/content_clusters.json --output-dir var/experiments/phase21/results --experiment-id phase21_baseline_latency_clean
```

For the bounded real-provider adapter, configure the already provisioned
providers through environment variables (including MinIO credentials supplied
by the local secret configuration; never place credentials in commands or
artifacts), then execute each protected condition:

```powershell
$env:HP_RAG_OLLAMA_BASE_URL='http://127.0.0.1:11434'
$env:HP_RAG_EMBEDDING_MODEL='llama3.2:1b'
$env:HP_RAG_OLLAMA_MODEL='llama3.2:1b' # required for full_hp_rag only
$env:HP_RAG_MINIO_ENDPOINT='127.0.0.1:9000'
$env:HP_RAG_MINIO_BUCKET='hp-rag-phase21'
$env:HP_RAG_MINIO_SECURE='false'
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
python -m hp_rag.experiments.workload --variant baseline_abe_dp_he --sample-size 2 --seed 21 --authority-directory (Join-Path (Get-Location) 'var\hp-rag-phase21\baseline_abe_dp_he') --output-dir var/experiments/phase21/results
```

Replace the variant and authority directory for each condition. The adapter
invokes existing production providers; it is not a mock or a protected runtime
configuration switch. It emits a content-free failure manifest containing only
an exception class if a real provider run fails.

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
