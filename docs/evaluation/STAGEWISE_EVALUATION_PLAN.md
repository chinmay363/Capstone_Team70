# Stage-wise evaluation plan

## Audit before implementation

The repository has two deliberately separate evaluation paths.

* `baselines/common`, `baselines/enron`, and `baselines/financebench` are
  plaintext, non-private RAG controls.  Enron evaluates its own FAISS/BM25
  index and Ollama generator through `evaluation.enron.runner`; FinanceBench
  emits prediction artifacts through `baselines.financebench.runner` and is
  scored by `evaluation.financebench.runner`.
* `hp_rag` is the protected runtime.  Ingestion assigns classification and
  policy metadata; encrypted storage is in `security/encryption`; KMA is in
  `key_management`; IAM and PIP/PDP/PEP are in `identity` and `policy`;
  OpenDP embedding privacy is in `privacy`; protected FAISS/query protection
  and TenSEAL refinement are in `retrieval`; authorized context reconstruction
  is in `retrieval/context`; output protection is in `generation/privacy`;
  audit is in `audit`; and lifecycle/deletion is in `lifecycle`.
* `experiments/hp_rag/workload.py` is the existing, explicitly
  experiment-only real-provider composition.  It currently supports bounded
  Enron workloads and reuses OpenABE, MinIO, OpenDP, TenSEAL, IAM/PEP,
  encrypted storage, generation, PPRG, audit, and lifecycle services.  It is
  not a FinanceBench evaluation runner.

No baseline package imports HP-RAG privacy/security services.  No production
runtime is given an evaluation switch.

## Cumulative conditions

| Stage | Active experimental components | Boundary |
| --- | --- | --- |
| E0 | plaintext baseline retrieval and generation | Independent baseline package only |
| E1 | E0 plus encrypted storage, OpenABE, KMA, IAM/PIP/PDP/PEP, and authorization before decryption | Experiment-only protected composition |
| E2 | E1 plus OpenDP embedding/query protection, attestation, budget accounting, and protected FAISS | Experiment-only protected composition |
| E3 | E2 plus TenSEAL CKKS refinement of the existing candidate set | Experiment-only protected composition |
| E4 | E3 plus authorized generation, PPRG/output release privacy, and citations | Experiment-only protected composition |
| E5 | E4 plus audit/monitoring and lifecycle/revocation/deletion controls | Normal protected composition observed by an experiment adapter |

These are cumulative experiment definitions, not production feature flags.

## Fair comparison constraints

Each dataset/stage must consume one recorded question-ID manifest.  Enron
uses the existing `dev` split, index-filtering rule, deterministic shuffle,
and seed.  FinanceBench uses the stable ordered prefix currently used by
`--limit`; its manifest records the selected IDs and source-order hash because
the baseline has no seed argument.  The runner records embedding/generation
model, chunking, retrieval backend, candidate counts, top-k, retrieval mode,
reranker, and calculator settings.  A fairness report marks each comparison
as `MATCH`, `INTENTIONAL_DIFFERENCE`, or `UNRESOLVED_MISMATCH`.

## Metrics and known instrumentation boundaries

Existing Enron and FinanceBench utility metrics are preserved unchanged.
Stage-wise artifacts additionally reserve explicit, status-bearing fields for
authorization/encryption, DP/budget, CKKS, output privacy, audit, and
lifecycle metrics.  A field is `AVAILABLE` only after an actual measurement;
otherwise it is `NOT_RUN`, `NOT_MEASURED`, `NOT_APPLICABLE`, or `BLOCKED`
with a reason.  It is never represented by zero.

The current real-provider workload can directly execute protected Enron
variants.  It does not yet provide a FinanceBench protected workload, nor a
standalone E4 composition.  The stagewise implementation must surface either
real measurements from its adapters or an explicit blocker; it must not
substitute plaintext execution or fabricated results.
