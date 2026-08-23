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
import torch
from sentence_transformers import SentenceTransformer

import config
import reranker
from bm25_index import tokenize
from privacy_hooks import NoOpPrivacyLayer


class EnronRetriever:
    def __init__(self, privacy_layer=None):
        self.index = faiss.read_index(config.FAISS_INDEX_PATH)
        with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(config.EMBEDDING_MODEL, device=device)

        self.bm25 = None
        if config.RETRIEVER_BACKEND in ("bm25", "hybrid"):
            with open(config.BM25_INDEX_PATH, "rb") as f:
                self.bm25 = pickle.load(f)

        self.privacy_layer = privacy_layer or NoOpPrivacyLayer()

    def _embed_query(self, query: str) -> np.ndarray:
        prefixed = config.EMBED_QUERY_PREFIX + query
        vec = self.model.encode(
            [prefixed],
            normalize_embeddings=config.EMBED_NORMALIZE,
        )
        return np.asarray(vec, dtype="float32")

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
        scores = {}
        for rank, idx in enumerate(list_a):
            scores[idx] = scores.get(idx, 0.0) + \
                config.DENSE_WEIGHT / (config.RRF_K + rank + 1)
        for rank, idx in enumerate(list_b):
            scores[idx] = scores.get(idx, 0.0) + \
                config.BM25_WEIGHT / (config.RRF_K + rank + 1)
        return [idx for idx, _ in sorted(scores.items(), key=lambda kv: -kv[1])]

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
            if self.privacy_layer.is_deleted(item["doc_id"]):
                continue
            candidates.append(item)

        if mode == "single_user" and user_id is not None:
            candidates = [c for c in candidates if c["user_id"] == user_id]

        # Hook point for Layer 1 (ABE access control). No-op today.
        candidates = self.privacy_layer.filter_access(candidates, user_id)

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