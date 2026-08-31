# FinanceBench and Hybrid Retrieval Upgrade Plan

Status: in progress (audit completed before implementation)

## Existing architecture discovered

The protected `hp_rag/` runtime is separate from the preserved `enron_rag/`
baseline.  The protected path currently uses the following concrete sequence:

1. `DocumentIngestionService` normalizes a `Document`, uses `TextChunker`,
   classifies each `DocumentChunk`, and assigns its policy.
2. `ContinualLearningService` persists the assigned policy, encrypts each
   chunk with `EncryptedChunkStorageService` (AES-GCM, KMA, and optional
   OpenABE CP-ABE envelope), embeds the transient plaintext, applies OpenDP,
   then inserts the attested vector into `FaissProtectedVectorIndex`.
3. `SecureRetrievalService` creates a HMAC `ProtectedQuery`, searches only
   DP-attested FAISS vectors, and uses `TenSEALCKKSProvider` to refine the ANN
   candidate set.
4. `ContextReconstructionService` authenticates the caller, resolves each
   candidate's encrypted metadata, invokes PIP/PDP/PEP, and only then asks the
   KMA-backed storage service to decrypt an authorized chunk.
5. `GenerationService` sends only that authorized context to
   `OllamaLLMProvider`; `ResponsePrivacyService` applies PPRG checks and the
   output-DP release gate before returning citations and a response.

Existing extension points are `DatasetAdapter`/`DatasetAdapterRegistry`, the
protected vector index, `SecureRetrievalService`, `ContextReconstructionService`,
`GenerationService`, `Settings`, the protected composition factory, and the
immutable experiment tooling.  The current Enron adapter only maps JSON/JSONL
records to the generic `Document`, while the chunker is a word-window splitter.
Descriptive document metadata is currently lost when a `DocumentChunk` is
created, so it cannot safely support scoped retrieval or rich citations.

The local FinanceBench material contains `financebench_open_source.jsonl`,
`financebench_document_information.jsonl`, and source PDFs.  The open-source
records include structured evidence/page text, so the initial adapter can use
that reliable supplied representation without introducing OCR; optional
page-level PDF extraction will use the already installed `pypdf` package.

## Planned changes

### Common domain and adapters

- Extend `DocumentChunk`, protected storage metadata, and citation data with a
  separate, non-security `descriptive_metadata` mapping.  Existing policy,
  classification, lifecycle, encryption, and key fields remain security
  metadata and are never merged with it.
- Expand `DatasetAdapter` with explicit parsing, metadata extraction,
  query-metadata normalization, citation construction, and chunking hints,
  while retaining the current `iter_documents`/`normalize` workflow.
- Upgrade `EnronAdapter` to preserve normalized mail/message fields without
  inventing missing values.
- Add `FinanceBenchDatasetAdapter` for document-information and question/
  evidence JSONL, reliable evidence-page ingestion, optional `pypdf` page
  extraction, document-aware metadata, and benchmark-linked query scopes.
- Register FinanceBench in `default_dataset_registry`.

### Retrieval and indexing

- Add `RetrievalScope`, `MetadataPredicate`, `HybridRetrievalConfig`, and
  rank-bearing candidate records.  Scope filtering is optional, generic, and
  falls back to corpus-wide retrieval when no high-confidence scope exists.
- Add an in-memory `BM25LexicalIndex` backed by existing `rank_bm25`.  It will
  retain tokenized content and non-content identifiers only in the trusted
  process and deliberately has no serialization/persistence API.  Index
  rebuilds require transient ingestion plaintext, and deletion/supersession
  removes its entries together with FAISS records.
- Add configurable reciprocal-rank fusion (default) over dense and lexical
  rank lists, including deterministic deduplication and scoped filtering.
- Extend the protected retrieval service so dense and lexical candidates are
  fused before existing CKKS refinement.  CKKS continues to score only
  DP-attested dense vectors; BM25 scores are not sent to CKKS.
- Wire lexical insertion/deletion through `ContinualLearningService` and
  `DeletionService`, then inject it through `ProtectedRuntimeFactory` without
  changing the existing protected default when lexical retrieval is disabled.

### Post-authorization quality stages

- Add a provider-based `Reranker` with an optional local
  `SentenceTransformersCrossEncoder` provider.  It receives the output of
  context reconstruction, never protected candidates.  If enabled but
  unavailable, behavior is controlled by an explicit fallback setting;
  protected strict mode fails closed.
- Add a feature-flagged `CalculationHelper` using a restricted AST evaluator
  for arithmetic only.  It receives only authorized text explicitly passed by
  the post-authorization generation path and cannot execute Python code.
- Preserve Ollama's current provider interface and make its model selection
  wholly configuration-driven.  Do not download models automatically.

### Evaluation, tests, and documentation

- Add FinanceBench record loading, global versus document-scoped modes,
  retrieval/generation scoring, latency summaries, and non-sensitive result
  artifacts.  Baseline and HP-RAG evaluation paths will share the same adapter,
  hybrid retrieval, metadata scope, reranker, and calculator configuration;
  only the explicitly selected privacy layers differ.
- Extend ablation configuration to describe dense-only, BM25-only, hybrid,
  scoped hybrid, reranked hybrid, optimized baseline, and full HP-RAG without
  rewriting immutable historical Phase 21 artifacts.
- Add focused adapter, chunking, lexical/fusion/scope, authorization-boundary,
  reranker, calculator, citations, and FinanceBench evaluation tests; preserve
  all existing regression tests.
- Create `REVISED_ARCHITECTURE.md`, `DATASET_ADAPTERS.md`,
  `HYBRID_RETRIEVAL.md`, and `FINANCEBENCH_EVALUATION.md`, then reconcile
  status/architecture/privacy documentation with actual verification results.

## Files expected to change

- `hp_rag/domain/models.py`, `hp_rag/interfaces/providers.py`, and package
  exports for typed metadata, scopes, citations, and provider contracts.
- `hp_rag/datasets/enron.py`, `hp_rag/datasets/registry.py`,
  `hp_rag/ingestion/chunking.py`, `hp_rag/ingestion/service.py`,
  `hp_rag/encryption/storage.py`, `hp_rag/vector_index/faiss_index.py`,
  `hp_rag/query_protection/service.py`, `hp_rag/retrieval/service.py`,
  `hp_rag/retrieval/context.py`, `hp_rag/generation/service.py`,
  `hp_rag/generation/ollama.py`, `hp_rag/continual/service.py`,
  `hp_rag/deletion/service.py`, `hp_rag/config/settings.py`,
  `hp_rag/composition.py`, `hp_rag/api/service.py`, and experiments.
- Existing test files plus new targeted test modules and the required markdown
  documentation/status files.

## Files/classes expected to be added

- `hp_rag/datasets/financebench.py` — FinanceBench adapter and benchmark
  records.
- `hp_rag/retrieval/lexical.py` — memory-only BM25 index.
- `hp_rag/retrieval/fusion.py` — reciprocal-rank fusion and rank diagnostics.
- `hp_rag/reranking/` — reranker protocol, local cross-encoder provider, and
  authorization-safe service.
- `hp_rag/calculation/` — restricted deterministic arithmetic helper.
- `hp_rag/experiments/financebench.py` — reproducible evaluation runner and
  metric computation.
- `REVISED_ARCHITECTURE.md`, `DATASET_ADAPTERS.md`, `HYBRID_RETRIEVAL.md`, and
  `FINANCEBENCH_EVALUATION.md`.

## Compatibility and migration risks

- New immutable dataclass fields must have defaults so existing constructors,
  tests, encrypted records, and API requests remain valid.
- Stored encrypted records and protected FAISS snapshots may predate
  descriptive metadata.  Deserializers must treat it as optional and default
  to an empty mapping.
- BM25 cannot be reconstructed from encrypted storage at application startup;
  it must be rebuilt by re-ingesting controlled source material.  The runtime
  will report an unavailable/empty lexical branch rather than silently reading
  ciphertext or writing plaintext tokens to disk.
- CKKS only has vectors for dense candidates.  Fusion must retain dense vector
  membership and pass only those fused candidates with available attested
  vectors into CKKS; lexical-only candidates remain candidate references for
  policy authorization and retain deterministic fused order.
- No reranker, calculator, or generator receives a candidate until PEP has
  authorized it and KMA-mediated decryption succeeds.

## Verification strategy

1. Add narrow unit tests before/with each component, including negative
   authorization and no-persistence tests.
2. Run affected tests after each integration boundary.
3. Inspect changes with `rg` and `git diff --check`.
4. Run the full `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q` suite;
   configure `HP_RAG_OPENABE_IMAGE` after building the local `openABE-tools`
   image so its integration tests are included.
5. Run a bounded FinanceBench smoke evaluation only after its index/model
   dependencies are configured.  Results will state the exact subset, N,
   modes, model, and configuration; absent models/providers will be reported
   as blockers rather than fabricated metrics.
