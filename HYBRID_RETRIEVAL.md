# Hybrid Retrieval

## Components

`FaissProtectedVectorIndex` remains the dense path. It accepts only
OpenDP-attested embeddings and retains DP vector values plus non-content
identity/descriptive metadata. It now accepts a generic `RetrievalScope`.

`BM25LexicalIndex` is a new local `rank_bm25.BM25Okapi` index. The repository
already includes `rank_bm25==0.2.2` through the preserved Enron baseline
requirements, so no new package was introduced. The index retains tokenized
chunk text, chunk/document IDs, dataset, and descriptive retrieval metadata in
the trusted process only. It deliberately has no persistence, restore, or
snapshot feature and rejects serialization. It is built from transient
controlled-ingestion plaintext; deletion and version supersession remove its
entries alongside FAISS records.

This is an explicit no-plaintext-at-rest decision. It avoids a new persistent
lexical plaintext index, but it means BM25 is unavailable until controlled
ingestion rebuilds it after a process restart. The runtime does not decrypt
stored chunks to rebuild BM25 and does not silently fall back to a plaintext
file.

## Scope filtering

`RetrievalScope` supports a dataset, exact document IDs, and generic
`MetadataPredicate` equality/membership/contains conditions. The request
dataset is always applied to both branches even without a supplied scope.
When metadata filtering is enabled, an API caller may supply:

```json
{
  "retrieval_scope": {
    "dataset": "financebench",
    "document_ids": ["3M_2018_10K:page:59"],
    "metadata": {"company": "3M", "fiscal_year": "2018"}
  }
}
```

Scopes are optional precision hints, not authorization. A caller can omit
them for full-corpus retrieval; every final candidate still goes through PEP
and KMA. `HP_RAG_RETRIEVAL_METADATA_FILTERING_ENABLED=false` disables
optional predicates/document IDs while retaining the request dataset boundary.

## Fusion and CKKS order

`HybridRetrievalConfig` controls:

- `dense_enabled`, `bm25_enabled`, and `metadata_filtering_enabled`;
- `dense_k`, `lexical_k`, and `fused_k`;
- `fusion_strategy=reciprocal_rank_fusion`;
- `dense_weight`, `lexical_weight`, and `rrf_rank_constant`.

The default strategy is reciprocal-rank fusion. It combines ranks, so dense
inner-product scores and BM25 scores are never naïvely added. Fusion records
dense, lexical, and fused ranks in memory for evaluation while audit logging
uses only permitted counts.

The first RRF result bounds CKKS work. TenSEAL refines only fused candidates
that have a current attested dense vector; lexical-only entries remain outside
homomorphic arithmetic. A second rank fusion combines CKKS semantic rank and
lexical rank to choose final protected candidate IDs. Policy authorization is
strictly later than candidate discovery, and plaintext reranking is strictly
later than authorization/decryption.

## Relevant environment variables

```text
HP_RAG_RETRIEVAL_DENSE_ENABLED=true
HP_RAG_RETRIEVAL_BM25_ENABLED=true
HP_RAG_RETRIEVAL_METADATA_FILTERING_ENABLED=true
HP_RAG_RETRIEVAL_FUSION_STRATEGY=reciprocal_rank_fusion
HP_RAG_RETRIEVAL_DENSE_K=20
HP_RAG_RETRIEVAL_LEXICAL_K=20
HP_RAG_RETRIEVAL_FUSED_K=20
HP_RAG_RETRIEVAL_DENSE_WEIGHT=1.0
HP_RAG_RETRIEVAL_LEXICAL_WEIGHT=1.0
HP_RAG_RETRIEVAL_RRF_RANK_CONSTANT=60
```

The exact local Ollama generation model remains `HP_RAG_OLLAMA_MODEL`; no
model name is hard-coded in the generation provider. Reranking is disabled by
default and is controlled by `HP_RAG_RERANKING_ENABLED`,
`HP_RAG_RERANKING_MODEL`, `HP_RAG_RERANKING_TOP_K`, and
`HP_RAG_RERANKING_ALLOW_FALLBACK`.
