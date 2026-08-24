# Architecture

## Current implementation

The Python package `hp_rag` supplies a stable domain model,
environment-backed settings, exception taxonomy, provider contracts, a local
startup check, IAM, PIP/PDP/PEP, and a KMA/key-hierarchy prototype. IAM
validates injected-key HMAC-SHA-256 bearer credentials and returns active-user
attributes. The PIP gathers identity, resource, and request inputs; the PDP
makes an explicit decision; the PEP blocks every result other than an explicit
allow. The KMA stores only AES-GCM-wrapped per-chunk DEKs in a separate
repository and releases a DEK transiently after policy approval. Data
classification is now implemented with deterministic, local chunk-level PII
detection and a separate configurable sensitivity classifier. A
configuration-selected dataset adapter registry currently supplies an Enron
adapter. Ingestion now normalizes, chunks, classifies, and assigns each chunk
its own resource attributes and policy before persistent storage. Each
prepared chunk is encrypted with AES-GCM under a unique KMA-managed DEK. The
DEK is separately protected with OpenABE CP-ABE under the resource access
policy; only the AES-GCM ciphertext, nonce, non-content authorization metadata,
and OpenABE ciphertext enter the encrypted chunk repository. OpenABE authority
master material and issued attribute keys remain in a protected WSL Linux
directory, not the application database. KMA validates an allow decision and
key lifecycle before the provider issues or reuses an attribute-key reference.
The provider boundary remains replaceable. Phase 8 adds an Ollama embedding
provider behind the embedding contract. It uses plaintext only transiently in
the trusted offline indexing path, records model/dimension/dataset/timestamp/
configuration with each vector, and does not persist raw vectors before Phase
9 applies DP protection. OpenDP vector-Laplace protection now applies at this
boundary with L1 clipping and separate embedding-budget accounting. A separate
HP-RAG FAISS boundary accepts only DP-protected embeddings and returns only
candidate references. The baseline FAISS implementation remains unchanged.
CKKS/HE candidate refinement is implemented through a dedicated TenSEAL
provider. FAISS returns candidate IDs only; trusted CKKS code encrypts and
reranks the candidate vectors, then alone decrypts approximate CKKS scores.
Generation, monitoring, audit,
deletion, continual learning, HTTP API, and frontend implementation remain
pending.

`enron_rag/` remains a separate, preserved baseline. It provides EnronQA
loading, preprocessing, BGE/FAISS and BM25 retrieval, optional reranking,
and local Ollama generation. Its existing privacy hook is a baseline seam;
it is not a security control.

## Target service boundaries

```text
Dataset adapter -> ingestion/chunking -> classification -> policy assignment
    -> KMA + AES-GCM encryption + CP-ABE DEK envelope -> embeddings -> DP -> ANN index -> HE references

Client -> IAM -> PIP -> PDP -> PEP -> ANN candidates -> HE refinement
    -> policy filtering -> KMA authorization -> CP-ABE DEK recovery -> AES-GCM context reconstruction -> LLM -> PPRG

Monitoring and audit observe each boundary. Deletion removes all controlled
representations and records verifiable evidence.
```

The contracts in `hp_rag/interfaces/providers.py` isolate those boundaries:
authentication, policy, key management, encryption, embedding, generation,
differential privacy, homomorphic encryption, audit persistence, and dataset
adapters can be implemented independently.

## Data and trust boundaries

`Document` and `DocumentChunk` always retain dataset identity, a document
identifier, and source reference. The target pipeline chunks before applying
fine-grained classification, policy, and encryption. Plaintext document
content is represented by the domain model only in trusted preparation and
authorized transient reconstruction. The encrypted chunk repository has no
plaintext content field.

Semantic embedding is a separate trusted indexing branch: it receives a
transient plaintext chunk before encryption and must never attempt to embed
AES-GCM ciphertext or a CP-ABE envelope. The resulting raw vectors remain
transient until the Phase 9 privacy boundary produces a protected vector for
permanent storage.

The KMA boundary is separate from storage by contract. Provider contracts do
not expose master-key material to application configuration, vector search,
generation, audit, or a future frontend.

## Planned components

The following architecture elements are planned in phase order: IAM;
PIP/PDP/PEP; KMA; PII and sensitivity classification; Enron adapter;
ingestion and chunking; ABE/AES-GCM; embeddings; DP; FAISS; query privacy;
CKKS/HE; authorized context; Ollama; PPRG; monitoring/audit; deletion;
continual learning; Next.js frontend; and research evaluation.

Implementation status, actual interfaces, and deviations are maintained in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and
[ARCHITECTURAL_DECISIONS.md](ARCHITECTURAL_DECISIONS.md).
