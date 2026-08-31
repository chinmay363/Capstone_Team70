# Architecture

## Protected runtime

`ProtectedRuntimeFactory` composes the current protected path:

```text
IAM -> PIP -> PDP -> PEP -> signed AuthorizationGrant -> KMA
    -> AES-GCM chunk encryption + OpenABE CP-ABE DEK envelope -> MinIO

plaintext chunk -> Ollama embedding -> OpenDP -> attested protected embedding
    -> FAISS dense candidates + in-memory trusted-process BM25 candidates
    -> reciprocal-rank fusion -> TenSEAL CKKS refinement of dense members
    -> second reciprocal-rank fusion -> ranked candidate IDs
    -> per-chunk PIP/PDP/PEP -> KMA -> authorized minimal context
    -> optional local cross-encoder reranking of authorized plaintext only
    -> local Ollama generation -> bounded PPRG checks/sanitization
    -> OpenDP release/abstain decision -> privacy-protected response/citations
    -> structured audit evidence + separate non-content operational aggregates
```

## Dataset-agnostic baseline plane

`baselines/common/` owns the non-private query → retrieval → generation
orchestration and rank-fusion helper. `baselines/enron/` supplies only Enron
parsing/configuration and its historical retriever/generator; `baselines/financebench/`
supplies only FinanceBench evidence/question adaptation and the runner that
emits baseline prediction artifacts. `evaluation/enron/` invokes the Enron
baseline pipeline; `evaluation/financebench/` scores artifacts emitted by the
FinanceBench baseline runner or by HP-RAG, without importing protected runtime
components. Neither baseline path uses OpenABE, IAM, PIP/PDP/PEP, KMA, OpenDP,
CKKS, PPRG, or MinIO. The Enron adapter retains the historical local
FAISS/BM25 retrieval and Ollama generation configuration. FinanceBench retains
its evidence-page and question parsing while its runner accepts the same
plaintext pipeline contracts. Baseline evaluation and result analysis are
standalone, with immutable result artifacts, a configuration/sample
fingerprint, retrieval metrics, answer metrics, and latency metrics. This
preserves the baseline as a non-private experimental control rather than
presenting it as a reduced HP-RAG path.

## Ablation experiment isolation

`hp_rag.experiments` is an experiment catalog and append-only result recorder,
not a second runtime composition path. Its five fingerprinted conditions are
the independent baseline, baseline+ABE, baseline+ABE+DP,
baseline+ABE+DP+HE, and full HP-RAG. The intermediate reduced-layer conditions
must be supplied by explicit experiment adapters that reuse existing providers;
they never flow through `ProtectedRuntimeFactory`. Full HP-RAG measurements
observe the ordinary protected runtime without changing its configuration.

Results retain only dataset/version, configuration fingerprint, aggregate
metrics, and numeric non-content per-query measurements. `HP_RAG_ABLATION_VARIANT`
is rejected by both the normal application and protected factory. Thus no
environment setting can accidentally start a production request path with
ABE, DP, CKKS, authorization/context reconstruction, PPRG, audit, or lifecycle
layers disabled.

The bounded Phase 21 adapter is the sole workload bridge for the intermediate
conditions. It invokes existing encrypted storage/KMA/OpenABE/MinIO,
embedding/OpenDP/protected-FAISS, and TenSEAL services directly; the full
condition invokes the normal IAM/PEP/context/generation/PPRG path. It cannot
be selected by application configuration and persists only aggregate and
numeric non-content evidence.

Phase 22 wraps that adapter in an append-only measurement layer. The wrapper
does not supply security settings or implement cryptographic operations: it
observes real provider calls and records numeric stage summaries only. Its
storage prefix is explicit (`phase22`), while normal Settings rejects the
experiment marker before any application composition occurs.

## Continual learning and version replacement

`runtime.continual_learning.ingest(request_id, document, requested_by,
credential)` is the protected corpus/index evolution path, not an LLM training
interface. It reuses trusted ingestion preparation and all existing protected
storage/index boundaries. Chunk IDs include the document version so a staged
replacement cannot collide with an existing encrypted record or FAISS entry.

A durable non-content version gate moves a document to `updating` before any
new representation is eligible. `ContextReconstructionService` consults that
gate before PEP/KMA, so candidates from pending, stale, or superseded versions
cannot produce plaintext context. Once the new encrypted + DP-indexed version
is staged, predecessor DEKs are revoked, predecessor FAISS/ciphertext/policy
derivatives are removed, and the DEKs are destroyed. Only then is the new
version activated. A failure leaves the gate closed and the request ID safely
retryable. Completed deletion holds are released only after this full protected
reingestion succeeds.

## Frontend/API boundary

The light-only Next.js/TypeScript application has separate login, user query,
and administrator lifecycle/audit/security-summary views. Browser calls go to
the same-origin Next.js proxy, then to `FrontendHttpApplication`; route
controllers only validate request shape and delegate to `FrontendApiService`.
The application service invokes IAM, PEP, generation, continual learning,
deletion, monitoring, and injected audit access services. It does not duplicate
policy decisions, retrieval, cryptography, DP/PPRG, or KMA operations.

The `AuthorizationGrant` is issued only after PEP enforcement and is HMAC
verified, resource-bound, policy-bound, and short-lived. KMA rejects raw
`PolicyDecision` values. OpenABE attributes are derived from the signed grant,
not from decryption caller input.

FAISS holds DP-protected values and non-content metadata only. It has no CKKS
context. The new BM25 branch holds tokenized source text only in the trusted
process and has no persistence/restore API; controlled ingestion rebuilds it
after a restart. CKKS vectors and scores are created only for the current
candidate set and are not persisted. Query text and its vector are transient in
the trusted retrieval process; the HMAC query reference is correlation metadata
only.

`ContextReconstructionService` authenticates the retrieval credential before
using refined candidates. It reads only encrypted-record metadata for PEP
evaluation, resolves the assigned policy from an injected policy repository,
and passes a PEP-issued grant to KMA only for an ALLOW. Plaintext is produced
only after this sequence and consists solely of successfully authorized chunks.

## Monitoring and audit

`ObservabilityService` is composed once for the protected runtime and is
injected at security-relevant boundaries. `AuditService` accepts only a narrow
allow-list of correlation/provenance fields, HMAC-pseudonymizes actor and
resource identifiers, and rejects content and secret-bearing field names.
`AuditIntegrityService` stores canonical SHA-256 hash-chain events in the
configured JSONL audit repository. The chain is checked before append and read,
making mutation detectable; it is not an immutability claim for the local file.

`MonitoringService` is deliberately separate: it keeps service/event counters
and failure totals, not audit records or request payloads. Audit reads use an
`AuditAccessService` that reuses IAM authentication and PIP/PDP/PEP
authorization and records the read. IAM, PEP, KMA, encrypted storage,
retrieval/context reconstruction, privacy accounting/PPRG, and generation all
emit privacy-minimized lifecycle/outcome events through this shared boundary.

## Deletion and verifiable unlearning

`runtime.deletion.delete(deletion_request, credential)` reuses IAM and
PIP/PDP/PEP before changing every discovered encrypted chunk for a document.
It persists a `deleting` non-content operation before mutation; context
reconstruction consults that state and rejects its candidates immediately. To fail closed on a
partial failure, KMA revokes per-chunk keys first; the coordinator then removes
FAISS DP embeddings, in-memory BM25 entries, ciphertext records/metadata, and
unreferenced policies before destroying wrapped DEK material. Any ciphertext
left by an interrupted operation is inaccessible
because its key was already revoked.

Verification checks every target's storage and index absence, policy cleanup,
and destroyed-key state. The current runtime has no persistent cache,
continual-learning buffer, or HE vector store beyond FAISS-derived ephemeral
candidates, so those checks assert their documented absence. The operation
journal and audit chain are accountability evidence, not retrieval metadata.

## Current limits

Protected composition is implemented; real OpenABE/WSL, Windows-host Ollama
embeddings and generation, and live Windows MinIO verification passed.
`GenerationService` only accepts the result of context reconstruction and
builds citations from the authorized chunks it sends to Ollama. Before return,
`ResponsePrivacyService` validates that provenance, performs bounded PPRG
sanitization/blocking, and applies separately accounted OpenDP randomized
response to the release/abstain decision. The protected application is exposed
through a light Next.js frontend and backend application boundary; those layers
delegate to the protected services rather than reimplementing them. Phase 17
deletion is document-representation removal plus key destruction; it is not a
claim of model-weight unlearning.
