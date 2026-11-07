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

Every DP-protected vector that enters FAISS is also CKKS-encrypted and stored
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
