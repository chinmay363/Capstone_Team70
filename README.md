# HP-RAG

HP-RAG is a research prototype for hierarchical privacy-preserving enterprise
RAG. `baselines/` is the independent plaintext control package; `hp_rag/`
contains the protected implementation.

## Current state

Phases 0–22 are implemented and final-audited. Phase 21 provides real bounded protected
ablations, and Phase 22 provides append-only real-provider performance and
scalability measurements while preserving the canonical baseline unchanged.
The canonical baseline real-generation condition remains subject to the
documented local Ollama capacity blocker.
The protected path includes versioned continual
learning, deletion/unlearning, and a light-only Next.js/TypeScript frontend
that communicates only with backend-authoritative APIs. Real containerized OpenABE,
Windows-host Ollama, and live Windows MinIO verification remain documented in
the implementation status.

Protected runtime composition enforces IAM → PIP → PDP → PEP → signed
authorization capability → KMA → encrypted resource operation. It requires
OpenABE CP-ABE, MinIO encrypted-object storage, Ollama embeddings and
generation, OpenDP, FAISS, TenSEAL, and an injected assigned-policy repository.
A normal
`python -m hp_rag` call is only a non-protected
configuration check and rejects `HP_RAG_PROTECTED_MODE=true`.

## Local protected demo

An explicit loopback-only local demo launcher now composes the real protected
runtime, local password-hash verifier, durable prototype user/policy records,
and authorized audit reader. It is separate from the safe startup command and
requires `HP_RAG_LOCAL_DEMO=true` plus all real OpenABE, MinIO, Ollama,
OpenDP, TenSEAL, and FAISS configuration. After setting the documented local
environment, run:

```powershell
python -m hp_rag.api bootstrap
python -m hp_rag.api bootstrap-users
python -m hp_rag.api serve
```

The first `serve` prepares the configured protected dataset through the real
ingestion path; compatible later starts reuse the manifest, encrypted MinIO
records, and persisted DP-protected FAISS snapshot. Check `GET /api/health`
before querying. Use `python -m hp_rag.api serve --rebuild` only for an
intentional corpus/configuration change.

Then, in `frontend/`, set `HP_RAG_BACKEND_URL=http://127.0.0.1:8000` and run
`npm run dev`. The complete copy-paste setup, demo users, provider startup,
workflow, reset, shutdown, and troubleshooting instructions are in
[RUN_PROJECT.md](RUN_PROJECT.md). This launcher is a development prototype,
not production IAM, TLS, KMS, or service-deployment infrastructure.

The existing `enron_rag` implementation remains the non-private comparison
baseline. Its retrieval and generation behavior is not part of the HP-RAG
privacy path.

`baselines.financebench` is a second independent plaintext comparator. It
builds local FAISS/BM25 artifacts, performs dense/BM25/hybrid retrieval with
an explicit global or document-scoped mode, optionally reranks plaintext
chunks, and generates grounded answers through local Ollama. It remains
separate from scoring-only `evaluation.financebench` and from the protected
HP-RAG runtime.

Its independent verification commands are:

```powershell
python -m baselines.enron.verify_baseline
python -m evaluation.enron.analyze_results --results baselines/enron/results/latency_clean.json
```

## Stagewise evaluation (E0–E5)

`evaluation.stagewise` measures what each protection layer adds and what it costs.
The stages are cumulative:

| Stage | Adds |
| --- | --- |
| E0 | Plaintext RAG baseline (`baselines/enron`) |
| E1 | CP-ABE (OpenABE) encryption of every chunk, KMA and the IAM → PDP → PEP chain |
| E2 | OpenDP noise on stored embeddings and queries, protected FAISS |
| E3 | TenSEAL CKKS scoring plus a BM25 track, with access filtering before search |
| E4 | Authorized generation through PPRG (PII redaction) and the output-DP release gate |
| E5 | Hash-chained audit log, deletion and versioned updates |

See [STAGEWISE_EVALUATION.md](docs/evaluation/STAGEWISE_EVALUATION.md) for the
metric schema.

### Results

All runs use Enron emails in per-user mailboxes, qwen2.5:14b-instruct for
generation, bge-base-en-v1.5 embeddings, top-5 retrieval and output DP ε = 3.
Every metric is explained in the result files:

- [500 emails (Run A)](docs/evaluation/stagewise-results/run-a-metrics.md): 150 questions, 3 runs.
- [5,000 emails](docs/evaluation/stagewise-results/run-5k-metrics.md): 300 questions, 1 run.
- [20,000 emails](docs/evaluation/stagewise-results/run-20k-metrics.md): 300 questions, 1 run.

| | 500 | 5,000 | 20,000 |
| --- | --- | --- | --- |
| Recall@5, E0 / E5 | 0.940 / 0.967 | 0.887 / 0.927 | 0.880 / 0.920 |
| Key-fact accuracy (redaction-aware), E0 / E5 | 0.813 / 0.787 | 0.860 / 0.797 | 0.833 / 0.803 |
| PII in answers, raw → released (E5) | 32.4% → 2.1% | 36.7% → 3.6% | 35.3% → 3.1% |
| PPRG false block (E5) | 10.5% | 6.8% | 5.1% |
| Unauthorized exposure (E1–E5) | 0 | 0 | 0 |
| End-to-end latency, E4 / E5 | 5.8 s / 6.1 s | 5.9 s / 8.0 s | 6.1 s / 14.0 s |

At every size:

- PEP and CP-ABE denied 100% of unauthorized probes.
- The policy matrix was 100% correct.
- No other user's email reached the top 5 from E3 onward.
- CKKS ranked results exactly as plaintext did.
- Deletion, update and tamper-detection checks were perfect.

At 20,000 emails, E5 retrieves significantly better than plaintext:
Recall@5 is +0.040 (95% CI +0.013 to +0.070). The redaction-aware accuracy gap
is not significant: −0.030 (95% CI −0.070 to +0.013).

E5's extra latency grows with corpus size because every audit write re-verifies
the full hash chain. This is deliberate. E4 shows that the pipeline itself
stays at about 6 s per query.

Result folders (`results/`) are gitignored. Never commit
`results/**/*_answers.jsonl`: those files contain plaintext email text.

### Running it

On Windows, use `run-stagewise.ps1`. On Linux, use `run-stagewise.sh`. Both read
their settings from environment variables and default to Run A.

The Linux runner needs the following:

- Docker with the `hp-rag-openabe` image.
- MinIO.
- Ollama with both models pulled.
- `.venv` with the project requirements installed.
- `~/hp-rag-env.sh` holding the `HP_RAG_*` settings. This file stays outside the
  repository because it contains the MinIO key.

Build the corpus index once, then run the evaluation inside `tmux`, because a run
can take many hours:

```bash
ENRON_BASELINE_MAX_DOCS=20000 ENRON_BASELINE_INDEX_DIR=index/stagewise_enron_e0_20k bash -c '
python -m baselines.enron.embed_index --embedding-provider ollama --embedding-model hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest --ollama-base-url http://127.0.0.1:11434 &&
python -m baselines.enron.bm25_index && python -m baselines.enron.dedup'

INDEX_DIR=index/stagewise_enron_e0_20k N=300 REPEATS=1 OUT=results/stagewise/big-20k-n300 ./run-stagewise.sh
```

Approximate run times on the evaluation machine (Precision 3680):

| Corpus | Questions × runs | Time |
| --- | --- | --- |
| 500 emails | 150 × 3 | about 6 h |
| 5,000 emails | 300 × 1 | about 8 h |
| 20,000 emails | 300 × 1 | about 20 h |

Every protected stage CP-ABE-encrypts the whole corpus, so time grows with
corpus size. Before a long run, do a 10-question preflight
(`N=10 REPEATS=1`) on the 500-email index.

The following make large corpora practical:

- Embeddings are sent to Ollama in batches of 64, with retries.
- The DP FAISS and BM25 indexes are built once per stage.
- Transient OpenABE Docker failures (exit code 125, timeouts) are retried.
- A denied decryption is never retried.

## Validation

```powershell
python -m compileall -q hp_rag enron_rag tests
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
python -m hp_rag
```

See [the repository map](docs/repository/REPOSITORY_MAP.md) for orientation,
[implementation status](docs/project/IMPLEMENTATION_STATUS.md) for verification
evidence, [the compliance audit](docs/security/COMPLIANCE_AUDIT.md) for the
final requirement trace, and [development setup](docs/development/DEVELOPMENT.md)
for provider setup.
