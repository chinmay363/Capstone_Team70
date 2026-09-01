# Limitations

- Ollama embeddings and generation, and MinIO are verified against the existing
  Windows-host services.
- Those local smoke tests use configured HTTP loopback endpoints. TLS 1.2+,
  certificate management, service identity, and secret injection remain
  required deployment controls; the prototype does not claim them as locally
  verified.
- The `NyuB/openABE-tools` container envelope suite is verified locally. It
  remains a development-provider boundary: authority material is host-local
  and bind-mounted only into short-lived tool containers, not a production HSM
  or managed key service.
- The local KMA root-key provider and in-process authorization capability are
  development boundaries, not enterprise HSM/KMS or service isolation.
- Embedding DP guarantees depend on configured clipping/sensitivity. Output DP
  is limited to the separately budgeted randomized release/abstain decision;
  it does not make arbitrary natural-language semantics private or eliminate
  all model inference/hallucination risks. Query DP is not implemented.
- CKKS performance and approximation error have not been measured on realistic
  embeddings or candidate sets.
- Continual learning is protected corpus/index evolution, not LLM fine-tuning.
  The FAISS implementation is in-process; after an unexpected process restart,
  a pending operation remains fail-closed and requires an explicit protected
  retry/reindex. Phase 17 removes protected document representations and
  destroys their per-chunk key material, but cannot claim source-dataset
  deletion, immutable audit storage, or model-weight/mathematical unlearning.
  PPRG detects structured PII/secrets and extraction patterns but
  cannot guarantee recognition of every sensitive disclosure. The local-demo
  launcher now supplies a durable file-backed prototype policy repository and
  a PBKDF2-HMAC local credential verifier, but production still requires a
  transactional policy store, external identity provider, service identity,
  and secret provider.
- The frontend remains a presentation layer. The explicit loopback local-demo
  backend now composes a real protected runtime, login adapter, and authorized
  audit reader, but it does not provide production TLS, CORS policy review,
  external IAM, HSM/KMS, multi-process provider isolation, or immutable audit
  retention. Missing provider/secret/policy configuration still fails closed.
- In the current Codex desktop sandbox, Next.js production build workers are
  denied by Windows with `spawn EPERM`. The unchanged frontend typecheck and
  lint pass, and the audited normal-Windows production build passed; this
  environment-specific worker restriction must be rechecked from a normal
  Windows terminal before a release build is relied on.
- Phase 20's canonical Enron baseline generator is `qwen2.5:7b-instruct`,
  which is not installed on the Windows host. The explicitly labeled available
  `llama3.1:latest` smoke also could not run: Ollama reported 896.3 MiB
  available memory for a model requiring 4.8 GiB. No alternate-model baseline
  result was recorded. The live Hugging Face source-loader check remained
  pending beyond its bounded window; cached normalized artifacts and indexes
  were verified instead.
- The final audit removed obsolete no-op privacy scaffolding from the baseline
  path. Its retrieval and answer semantics and all historical artifacts remain
  unchanged, but a future latency comparison must use a new result tag because
  even a removed pass-through call can change a micro-timing measurement. A
  canonical rerun remains blocked by the documented baseline model limitation.
- The verified frontend install reports three high-severity npm audit advisories
  in the pinned dependency graph. They require a separately reviewed dependency
  upgrade and were not changed as part of this Phase 19 verification remediation.
- Phase 21 has real bounded (`n=2`) protected measurements for
  `baseline_abe`, `baseline_abe_dp`, `baseline_abe_dp_he`, and `full_hp_rag`,
  but this is an integration-scale workload, not a statistically meaningful
  full-corpus study. The existing historical 100-query baseline result remains
  unchanged and is not a directly matched sample.
- OpenDP makes protected embedding releases randomized; the recorded workload
  seed reproduces selection, not every noisy numeric result. Full HP-RAG does
  not currently expose an internal CKKS refinement timer, so it is correctly
  `NOT_MEASURED` for that condition. Answer relevance/faithfulness and output
  privacy leakage require a separately governed human or adversarial protocol
  and are not inferred from this two-query run.
- Phase 22 confirms only bounded local scaling: protected `n=2` and `n=3`
  workloads and a read-only historical baseline `n=100`. The local Ollama
  embedding provider times out at `n=4` under its existing 30-second provider
  timeout, so no full-corpus, concurrent-client, or n=4+ protected throughput
  claim is made. The baseline and protected samples/models are not matched,
  so their latency values are descriptive, not a causal overhead estimate.
- Process RSS, network bandwidth, disk I/O, and internal full-path CKKS timing
  are not instrumented by the current providers. The runner reports serialized
  FAISS index bytes and encrypted object bytes where measurable, and marks
  unavailable values rather than substituting zeros.
- FinanceBench currently has adapter, ingestion, hybrid retrieval, and scoring
  support, but no controlled full protected ingestion or model-backed benchmark
  run has completed. The 2026-08-30 `N=2` BM25-only supplied-evidence smoke
  returned Recall@10 0.0 and did not invoke generation; it is not a utility or
  accuracy result. BM25 tokens remain process-memory-only and require
  controlled re-ingestion after restart. The current desktop session also
  cannot access WSL OpenABE (`E_ACCESS_DENIED`), so live envelope verification
  must be rerun after host access is restored.
- The Phase 21 embedding-DP default (`epsilon=1.0`, `clipping_bound=1.0`,
  `sensitivity=1.0`) was measured (2026-09-01, real Enron N=30) to collapse
  retrieval recall from 1.0 to roughly 0.17-0.2: this project's actual
  bge-base-en-v1.5 embeddings have L1 norm approximately 21.5 despite unit L2
  norm, so the mean per-dimension Laplace noise at epsilon=1.0 is roughly
  700x the surviving per-dimension clipped signal. This is expected behavior
  of a correctly implemented pure-epsilon-DP vector-Laplace mechanism at a
  strict epsilon, not a mechanism defect, and it propagates into every
  downstream E3-E5 answer-quality metric because generation runs on
  incorrectly-ranked retrieved context. Epsilon is runtime-configurable
  (`HP_RAG_EMBEDDING_DP_EPSILON`, `HP_RAG_OUTPUT_DP_EPSILON`). A 2026-09-01
  epsilon sweep (1/5/20/50/100/250) confirmed recall rises with epsilon but
  not monotonically, and even epsilon=250 -- too large to defend as
  differentially private -- only reached recall@5=0.633, well short of
  E1's 1.0. A follow-up TEST-ONLY diagnostic
  (`scripts/diagnostics/dp_normalization_diagnostic.py`) confirmed by direct
  measurement that neither double perturbation, nor a missing FAISS
  normalization step (see below), nor a separate sensitivity/clipping-bound
  bug explains the residual collapse: the root cause is that the L1-clip
  vector-Laplace mechanism is a poor fit for this project's L2-normalized,
  768-dimension embedding geometry. No epsilon identified so far restores
  full retrieval quality at a defensible privacy level; this is documented
  as a measured privacy/utility limitation rather than resolved. An
  L2-bounded (Gaussian/analytic Gaussian) mechanism is identified as the
  most promising concrete future-work direction (see `RESEARCH_NOTES.md`)
  but has not been implemented. See `EXPERIMENTS.md` "Embedding-DP epsilon
  sweep" and "DP recall-collapse diagnostic".
- `FaissProtectedVectorIndex` (`hp_rag/retrieval/vector_index/faiss_index.py`)
  builds a raw `faiss.IndexFlatIP` and does not L2-normalize document
  vectors at insert or the query vector at search, unlike the E0/E1 baseline
  path in `experiments/hp_rag/workload.py`, which explicitly normalizes
  both. This is a real, confirmed asymmetry (2026-09-01 diagnostic above),
  but empirically does not affect current measured recall, because L1
  clipping already forces every protected vector to nearly the same L1 norm
  in this pipeline, making raw inner product and cosine ranking nearly
  identical here. It remains an open correctness/robustness gap: a future
  embedding model or a different clipping configuration could make this
  matter, and any fix would need to normalize inside
  `OpenDPEmbeddingPrivacyProvider.protect_embedding()` before attestation
  (`ProtectedEmbeddingAttestor` signs over the exact protected vector
  values), not downstream in the index or workload adapter. Not fixed as
  part of this diagnostic; tracked here rather than silently patched.
- Phase 21's per-item IAM token re-issuance (2026-09-01 fix) only addresses
  the stagewise experiment adapter's own token lifecycle; it is not a general
  statement about production IAM token TTL behavior under load, which has not
  been separately load-tested.
- This session's four Phase 21 bug fixes (embedding truncation, reporting
  glob, DP budget sizing, per-item credential re-issuance, configurable DP
  epsilon) were verified operationally by a real Enron N=30 E0-E5 run
  completing without error, not by re-running the automated test suite from
  this session's environment. A local pytest run has not yet confirmed no
  regression; see `TEST_STATUS.md`.
