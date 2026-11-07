# Revised Dataset-Agnostic Architecture

## Scope

This upgrade extends the protected `hp_rag/` runtime to Enron and
FinanceBench without changing the existing ABE, AES-GCM, OpenDP, FAISS,
TenSEAL, IAM/PIP/PDP/PEP/KMA, MinIO, audit, or PPRG trust boundaries. The
preserved `enron_rag/` directory remains the historical standalone baseline;
it is not a security component of `hp_rag/`.

## Protected ingestion

```text
DatasetAdapter
  -> normalize Document + descriptive metadata
  -> document-aware TextChunker
  -> classification and policy assignment per chunk
  -> PEP authorization for indexing
  -> KMA + AES-GCM encrypted storage (+ OpenABE CP-ABE envelope when configured)
  -> transient embedding
  -> OpenDP protection and attestation
  -> protected FAISS insertion
  -> trusted-process in-memory BM25 token insertion
```

`Document.metadata` and `DocumentChunk.descriptive_metadata` contain
non-security source metadata. `security_metadata`, policy assignment,
classification, lifecycle, encryption/key references, and PEP/KMA material
remain separate fields. Encrypted storage serializes descriptive data as
non-content metadata and retains chunk content only as authenticated
ciphertext.

`DatasetIngestionRunner` gives adapters a deterministic handoff to the
existing `ContinualLearningService`. FinanceBench documents therefore pass
the same encryption, DP, FAISS, deletion, supersession, audit, and KMA path as
Enron; this is not a second RAG implementation.

## Protected query and generation

```text
transient user query
  -> transient embedding + HMAC ProtectedQuery
  -> optional generic RetrievalScope
  -> DP-attested FAISS dense candidates       \
                                             -> rank-safe RRF -> CKKS refinement of dense candidates
  -> trusted in-memory BM25 candidates        /                     -> second RRF with lexical ranks
  -> candidate IDs only
  -> ContextReconstructionService
  -> IAM authentication + PIP/PDP/PEP for every candidate
  -> KMA-mediated authorized decryption only
  -> optional cross-encoder reranking over authorized plaintext only
  -> Ollama generation from authorized context only
  -> citation construction from authorized chunk metadata
  -> PPRG sanitization + output-DP release gate
  -> response, citations, minimized audit events
```

Dense and BM25 scores are never directly added. `ReciprocalRankFusion`
combines ranks. CKKS receives only DP-protected dense vectors whose IDs occur
in the fused candidate set; lexical-only candidates are not forced through
homomorphic arithmetic. The final second RRF combines CKKS semantic rank with
the lexical rank and returns the requested top-K candidate references.

## Trust boundary

Candidate discovery is explicitly non-authoritative. `FaissProtectedVectorIndex`,
`BM25LexicalIndex`, fusion, and CKKS return identifiers and non-content
metadata only. `ContextReconstructionService` resolves each identifier,
checks active/version/deletion state, invokes the PEP, obtains a signed grant,
and then calls KMA-backed storage for decryption. An unauthorized candidate is
discarded before its plaintext can reach a reranker, calculator, Ollama, a
citation builder, or PPRG.

`AuthorizationSafeReranker` validates that its input sequence is exactly the
authorization-approved chunk-ID sequence. Its strict configuration raises if
the configured local model is unavailable; only an explicit fallback setting
preserves the existing authorized ordering. The local
`SentenceTransformersCrossEncoderReranker` uses `local_files_only=True` and
does not download a model.

`AuthorizationSafeCalculator` similarly validates its authorized handoff.
`CalculationHelper` parses a restricted arithmetic AST and rejects arbitrary
code, unsupported operators, division by zero, and operands absent from the
authorized chunks. It is feature-flagged and available to a post-authorization
caller; no automatic LLM calculation planner is enabled in the current runtime.

## Audit and persistence

Audit events retain only allow-listed scalar counts and correlation metadata;
they do not record query text, plaintext context, BM25 tokens, vectors, keys,
or model prompts. BM25 data is deliberately process-memory-only and has no
save/load/snapshot API. A protected process restart therefore requires
controlled re-ingestion to rebuild lexical retrieval, rather than attempting
to recover tokens from encrypted storage or creating a plaintext index at
rest.

## Encrypted Vector Index (HE at indexing time)

Every chunk that enters FAISS also gets a CKKS ciphertext of its exact
embedding (see Two-track vectors below), stored
in `CKKSEncryptedVectorIndex` (`hp_rag/retrieval/vector_index/encrypted_index.py`),
one ciphertext file per chunk plus a manifest, under
`var/local_demo/he_vectors/` in the local demo. Ingestion writes it, supersession
and deletion remove it, and deletion verification checks it
(`he_reference_removed`). At query time the CKKS refinement scores the encrypted
query against these stored ciphertexts instead of re-reading and re-encrypting
plaintext candidate vectors; if the two indexes disagree, retrieval fails closed.

The CKKS context is persisted by `CKKSContextStore`
(`hp_rag/security/homomorphic/context_store.py`): the serialized context
including its secret key is AES-GCM-wrapped with a key derived (HKDF-SHA256)
from the KMA master key, so stored ciphertexts remain usable after a restart.
Galois and relinearization keys are regenerated on load rather than stored.

On startup the bootstrapper backfills missing ciphertexts from the stored DP
vectors and prunes orphans, so a corpus prepared before this index existed is
upgraded without re-embedding. Each ciphertext is about 330 KB at the default
CKKS parameters (poly modulus 8192, dimension up to 4096).

### HE key separation

CKKS is split into two roles with separate TenSEAL contexts
(`hp_rag/security/homomorphic/tenseal_provider.py`):

- `CKKSKeyHolder` (query side) owns the only secret key. It encrypts the query
  vector and decrypts the final scalar scores.
- `CKKSEncryptedScorer` (search side) is built from a public serialization
  (public, Galois and relinearization keys; no secret key) and refuses a
  context that carries one. It encrypts stored vectors at ingestion with the
  public key and computes encrypted dot products, but cannot decrypt.

`CKKSEncryptedVectorIndex`, and so ingestion, is given only the scorer. At
query time the two exchange only serialized ciphertexts: encrypted query →
blind scoring against stored ciphertexts → encrypted scores → decryption by
the key holder. Candidate vectors and intermediate products are never
decrypted. Both roles still run inside one backend process in the local demo;
because their interface is ciphertext bytes, the scorer can be moved to a
separate service without changing the protocol. The scalar scores the key
holder decrypts are the remaining leakage (they reveal similarity, not
vectors).

### Two-track vectors: DP for search, exact-but-encrypted for scoring

Each index gets exactly one protection:

| Track | Stored vector | Query vector | Protection | Used for |
|---|---|---|---|---|
| FAISS (searchable in the clear) | DP-noised embedding | DP-noised query | OpenDP Laplace (local DP) | rough candidate list |
| Encrypted Vector Index | exact embedding, unit-normalized, CKKS-encrypted | exact query, unit-normalized, CKKS-encrypted | CKKS (scorer has no secret key) | accurate re-ranking |

At ingestion the continual-learning service inserts the DP vector into FAISS
and the exact embedding (source `exact`) into the encrypted index. At query
time `QueryProtectionService.prepare` produces the DP query for FAISS
(`OpenDPQueryVectorPrivacy`, `HP_RAG_DP_QUERY_EPSILON`, switchable with
`HP_RAG_DP_QUERY_VECTOR_ENABLED`), and the key holder encrypts the exact query
(`ProtectedQuery.encrypted_query`, excluded from repr). The scorer computes
encrypted cosine similarities against the exact ciphertexts; only the key
holder decrypts the scalar scores.

Why: DP noise at the configured clipping (L1 = 1, epsilon = 1, 768 dims)
dominates the vectors, so noisy vectors alone carry little meaning. Encrypting
an already-noised vector protects it twice and keeps none of the accuracy.
With two tracks, noise only affects which candidates are fetched; their order
comes from exact similarity computed under encryption.

Series variant (ablation): setting `HP_RAG_DP_HE_EPSILON` to a number applies
a separate OpenDP Laplace release (`OpenDPHETrackPrivacy`) to each embedding
before CKKS encryption (Embedding -> DP -> HE -> Encrypted Vector Index; manifest
source `dp_he`). A leaked CKKS key would then expose only DP vectors, at an
accuracy cost: the existing epsilon sweep
(`results/diagnostics/dp_normalization`) shows recall@5 of 0.23 / 0.30 / 0.53 at
epsilon 1 / 100 / 250 against 1.0 without noise. The default is `off` (exact
vectors), because ranking quality only returns at epsilon values that are hard
to defend as a privacy guarantee. Changing the setting changes the DP
configuration id, so the backend asks for a rebuild.

Upgrade path: ciphertexts written before this change mirror DP vectors
(manifest schema 1, source `dp`). They are still scored, with the DP query so
both sides share one geometry, and startup prints how many remain. One
`start-backend.ps1 -Rebuild` re-embeds the documents and replaces them with
exact ciphertexts.

Remaining plaintext, stated plainly: the query text is read by the local
embedding model and by BM25 inside the backend's trusted zone, and the
decrypted similarity scores are visible to the key holder (query side).

### Policy check before search

Before FAISS or BM25 rank anything, `PreSearchAccessFilter`
(`hp_rag/retrieval/access_filter.py`) narrows the searchable rows to chunks the
user could be granted: dataset scope, active lifecycle, clearance, role,
department, every accessibility label, and purpose, which are the same
attributes the PDP checks. Each index entry carries these non-content
`AccessAttributes`. FAISS searches only the eligible rows through an
`IDSelectorBatch`, and BM25 scores only eligible rows. Ineligible chunks
therefore never take a candidate slot, never reach CKKS scoring, and never
show up in ranks or timing.

This is a narrowing step, not the authorization decision. Every surviving
candidate still goes through IAM, then PDP/PEP, a signed grant, and KMA/CP-ABE
before decryption, so a gap in the filter cannot widen access (a regression
test checks the PEP backstop with the filter switched off). FAISS entries
written before this change get their attributes backfilled from the storage
metadata at startup, so no rebuild is needed. The filter can be switched off
with `HP_RAG_RETRIEVAL_PRE_SEARCH_POLICY_ENABLED=false`, for example to compare
evaluation runs.

### DP calibration (sweep results and settings)

`scripts/diagnostics/dp_calibration_sweep.py` measures end-to-end recall@5 of
the candidate pipeline on Enron (30 questions, 330 chunks, 3 noise draws):

- Exact full scan (upper bound) 1.000; BM25 + exact encrypted re-rank 0.933;
  random 0.015.
- FAISS on DP vectors alone stays at chance (0.00-0.04) for every epsilon up
  to 50, with either sensitivity. With up to 50 candidates it reaches only
  0.12-0.19, about what random coverage of 50/330 chunks gives.
- The full pipeline (FAISS + BM25 + exact encrypted re-rank) holds at
  0.93-0.97 regardless of epsilon or sensitivity.

Settings adopted from this:

- **Sensitivity = 2 x L1 clip** by default (replace-one bound: two clipped
  vectors can differ by up to 2C). Startup refuses a smaller value. Earlier
  runs used sensitivity = clip, so their effective epsilon was 2x the stated
  value; results reported before this change should be read that way.
- **Epsilon = 1** for stored embeddings and the query. Accuracy does not depend
  on epsilon in the tested range, so the strongest setting is used.
- **dense_k = 25** (`HP_RAG_RETRIEVAL_DENSE_K`).
- **Encrypted full scan** (`HP_RAG_HE_FULL_SCAN_MAX_CHUNKS`, default 0 = off):
  when at most that many chunks are eligible for the user, every one is scored
  under CKKS, so ranking no longer depends on FAISS or keyword overlap. This
  costs about 27 ms of CKKS work per chunk with the current parameters
  (measured on 768-d vectors), about 9 s per query at 330 chunks.

