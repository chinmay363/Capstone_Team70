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
| 500 emails | 150 × 3 | about 4 h |
| 5,000 emails | 300 × 1 | about 7 h |
| 20,000 emails | 300 × 1 | about 20 h |

Every protected stage CP-ABE-encrypts the whole corpus, so time grows with
corpus size. Before a long run, do a 10-question preflight
(`N=10 REPEATS=1`) on the 500-email index.

The following make large corpora practical:

- Embeddings are sent to Ollama in batches of 64, with retries.
- The DP FAISS and BM25 indexes are built once per stage.
- Transient OpenABE Docker failures (exit code 125, timeouts) are retried.
- A denied decryption is never retried.

