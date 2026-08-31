"""
EnronRetriever wraps the FAISS index + optional BM25 index and exposes
retrieve(). Backend is chosen via config.RETRIEVER_BACKEND:

  "dense"  -> FAISS/BGE only
  "bm25"   -> lexical only
  "hybrid" -> Reciprocal Rank Fusion of both (recommended, see bm25_index.py
              for why dense alone underperforms on this benchmark)

retrieval_mode ("single_user" vs "multi_user") is orthogonal to backend and
works exactly as before -- it's applied as a post-filter after ranking.
"""

import concurrent.futures
import json
import pickle

import faiss
import numpy as np

from baselines.enron import config, reranker
from baselines.common.embeddings import EmbeddingProvider, create_embedding_provider
from baselines.common.retrieval import reciprocal_rank_fusion, tokenize


class EnronRetriever:
    def __init__(self, embedding_provider: EmbeddingProvider | None = None):
        self.index = faiss.read_index(config.FAISS_INDEX_PATH)
        with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.embedding_provider = embedding_provider or create_embedding_provider(
            config.EMBEDDING_PROVIDER, config.EMBEDDING_MODEL,
            ollama_base_url=config.OLLAMA_BASE_URL,
            timeout_seconds=config.EMBEDDING_TIMEOUT_SECONDS,
            normalize=config.EMBED_NORMALIZE,
        )
        self._require_compatible_index()

        self.bm25 = None
        if config.RETRIEVER_BACKEND in ("bm25", "hybrid"):
            with open(config.BM25_INDEX_PATH, "rb") as f:
                self.bm25 = pickle.load(f)


    def _embed_query(self, query: str) -> np.ndarray:
        prefix = config.EMBED_QUERY_PREFIX if self.embedding_provider.provider_name == "local_huggingface" else ""
        return np.asarray(self.embedding_provider.embed_query(prefix + query), dtype="float32")

    def _require_compatible_index(self) -> None:
        try:
            with open(config.INDEX_MANIFEST_PATH, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except FileNotFoundError as exc:
            raise FileNotFoundError("Enron index manifest is required to verify embedding compatibility.") from exc
        # Historical BGE manifests predate the provider field.  Treat only
        # that legacy shape as local Hugging Face; never infer it for Ollama.
        recorded_provider = manifest.get("embedding_provider", "local_huggingface")
        if recorded_provider != self.embedding_provider.provider_name or manifest.get("embedding_model") != self.embedding_provider.model_name:
            raise ValueError("Enron index embedding provider/model is incompatible; rebuild the index.")
        dimension = manifest.get("embedding_dimension")
        if not isinstance(dimension, int) or dimension != self.index.d:
            raise ValueError("Enron index manifest embedding dimension is incompatible with FAISS.")

    def _dense_rank(self, query: str, fetch_k: int) -> list[int]:
        query_vec = self._embed_query(query)
        _, idxs = self.index.search(query_vec, fetch_k)
        return [int(i) for i in idxs[0] if i != -1]

    def _bm25_rank(self, query: str, fetch_k: int) -> list[int]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        top_idxs = np.argsort(scores)[::-1][:fetch_k]
        return [int(i) for i in top_idxs]

    def _rrf_fuse(self, list_a: list[int], list_b: list[int]) -> list[int]:
        """Weighted Reciprocal Rank Fusion. list_a = dense, list_b = bm25.
        Weights let a backend known to be more reliable on this dataset
        (BM25, per the paper) count for more without discarding the other
        entirely."""
        return reciprocal_rank_fusion(
            list_a, list_b, dense_weight=config.DENSE_WEIGHT,
            lexical_weight=config.BM25_WEIGHT, rank_constant=config.RRF_K,
        )

    def retrieve(self, query: str, k: int = None, user_id: str | None = None,
                 mode: str | None = None) -> list[dict]:
        k = k or config.TOP_K
        mode = mode or config.RETRIEVAL_MODE
        backend = config.RETRIEVER_BACKEND

        # Extra headroom in single_user mode since most results get filtered
        # out by owner afterward. Reranking (if enabled) also needs a wider
        # pool than k to have anything to select from -- take whichever
        # demands more, so reranking doesn't just re-order the same k
        # candidates the fused ranking would've returned anyway.
        owner_headroom = 4 if mode == "single_user" else 1
        fetch_k = k * owner_headroom
        if config.USE_RERANKER:
            fetch_k = max(fetch_k, config.RERANK_CANDIDATE_POOL)

        if backend == "dense":
            ranked_idxs = self._dense_rank(query, fetch_k)
        elif backend == "bm25":
            ranked_idxs = self._bm25_rank(query, fetch_k)
        else:  # hybrid
            per_backend_k = config.FETCH_K_PER_BACKEND * owner_headroom
            if config.USE_RERANKER:
                per_backend_k = max(per_backend_k,
                                     config.RERANK_CANDIDATE_POOL * owner_headroom)
            # Dense (GPU) and BM25 (CPU/numpy) are independent -- run them
            # concurrently. Both release the GIL during their heavy work
            # (CUDA calls, large numpy ops), so this genuinely overlaps
            # rather than just adding thread overhead.
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                dense_future = ex.submit(self._dense_rank, query, per_backend_k)
                bm25_future = ex.submit(self._bm25_rank, query, per_backend_k)
                dense_ranked = dense_future.result()
                bm25_ranked = bm25_future.result()
            ranked_idxs = self._rrf_fuse(dense_ranked, bm25_ranked)

        candidates = []
        for idx in ranked_idxs:
            item = self.metadata[idx]
            candidates.append(item)

        if mode == "single_user" and user_id is not None:
            candidates = [c for c in candidates if c["user_id"] == user_id]

        # Optional cross-encoder rerank -- narrows the (still wider-than-k)
        # candidate pool down to the final k using joint (query, doc)
        # scoring instead of the fused bi-encoder/BM25 ranking alone. See
        # reranker.py for why this specifically targets the noise pattern
        # already diagnosed in config.py's FETCH_K_PER_BACKEND/BM25_WEIGHT
        # tuning notes.
        if config.USE_RERANKER:
            pool = candidates[:config.RERANK_CANDIDATE_POOL]
            candidates = reranker.rerank(query, pool, k)

        return candidates[:k]
