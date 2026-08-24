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
prepared chunk is now encrypted with AES-GCM under a unique KMA-managed DEK;
only ciphertext and non-content authorization metadata enter the encrypted
chunk repository. CP-ABE protection of each DEK is blocked by a missing
compatible provider, so the full envelope-encryption layer remains incomplete.
Charm-Crypto v0.63 could not complete metadata generation on the current
Windows environment; WSL2 service access is also denied. The original OpenABE
option remains the next provider path under Ubuntu rather than a completed
provider switch.
Differential privacy, FAISS, CKKS/HE, generation, monitoring, audit,
deletion, continual learning, HTTP API, and frontend implementation remain
pending.

`enron_rag/` remains a separate, preserved baseline. It provides EnronQA
loading, preprocessing, BGE/FAISS and BM25 retrieval, optional reranking,
and local Ollama generation. Its existing privacy hook is a baseline seam;
it is not a security control.

## Target service boundaries

```text
Dataset adapter -> ingestion/chunking -> classification -> policy assignment
    -> KMA + encryption -> embeddings -> DP -> ANN index -> HE references

Client -> IAM -> PIP -> PDP -> PEP -> ANN candidates -> HE refinement
    -> policy filtering -> KMA release -> context reconstruction -> LLM -> PPRG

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
