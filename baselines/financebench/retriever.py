"""Concrete FAISS, BM25, hybrid, scope-aware plaintext FinanceBench retrieval."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Iterable

import numpy as np

from baselines.common.models import BaselineChunk, RetrievalScope
from baselines.common.embeddings import LocalHuggingFaceEmbeddingProvider, OllamaEmbeddingProvider
from baselines.common.reranking import PlaintextCrossEncoderReranker
from baselines.common.retrieval import reciprocal_rank_fusion, tokenize
from baselines.financebench.config import FinanceBenchBaselineConfig


class FinanceBenchRetriever:
    """Persistent non-private dense/BM25 retrieval over FinanceBench chunks."""

    def __init__(
        self,
        configuration: FinanceBenchBaselineConfig,
        *,
        embedding_model=None, embedding_provider=None,
        faiss_module=None,
        reranker: PlaintextCrossEncoderReranker | None = None,
    ) -> None:
        self.configuration = configuration
        self._embedding_model = embedding_model
        self._embedding_provider = embedding_provider
        self._faiss = faiss_module
        self._index = None
        self._bm25 = None
        self._chunks: list[dict] = []
        self._reranker = reranker

    @property
    def ready(self) -> bool:
        return self._index is not None and self._bm25 is not None and bool(self._chunks)

    def build(self, chunks: Iterable[BaselineChunk], *, overwrite: bool = False) -> None:
        materialized = list(chunks)
        if not materialized:
            raise ValueError("FinanceBench index build requires at least one chunk.")
        outputs = (self.configuration.faiss_index_path, self.configuration.bm25_index_path, self.configuration.metadata_path, self.configuration.manifest_path)
        if any(path.exists() for path in outputs) and not overwrite:
            raise FileExistsError("FinanceBench baseline index artifacts exist; use --rebuild to replace them.")
        embeddings = self._embedder().embed_documents([item.content for item in materialized])
        if embeddings.ndim != 2 or embeddings.shape[0] != len(materialized):
            raise ValueError("FinanceBench embedding provider returned invalid vectors.")
        faiss = self._faiss_module()
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError("FinanceBench BM25 requires the rank-bm25 dependency.") from exc
        self._chunks = [self._serialize(item, row) for row, item in enumerate(materialized)]
        self._bm25 = BM25Okapi([tokenize(item.content) for item in materialized])
        self._index = index
        self.configuration.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.configuration.faiss_index_path))
        with self.configuration.bm25_index_path.open("wb") as handle:
            pickle.dump(self._bm25, handle)
        self.configuration.metadata_path.write_text(json.dumps(self._chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        self.configuration.manifest_path.write_text(json.dumps({"dataset": "financebench", "chunks": len(self._chunks), "embedding_dimension": int(embeddings.shape[1]), "embedding_model": self.configuration.embedding_model, "embedding_provider": self._embedder().provider_name, "configuration": self.configuration.summary()}, indent=2, sort_keys=True), encoding="utf-8")

    def load(self) -> None:
        required = (self.configuration.faiss_index_path, self.configuration.bm25_index_path, self.configuration.metadata_path, self.configuration.manifest_path)
        if any(not path.is_file() for path in required):
            raise FileNotFoundError("FinanceBench baseline index is incomplete; run the baseline runner with --build-index.")
        manifest = json.loads(self.configuration.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("embedding_provider") != self._embedder().provider_name:
            raise ValueError("FinanceBench index embedding provider is incompatible; rebuild the index.")
        if manifest.get("embedding_model") != self.configuration.embedding_model:
            raise ValueError("FinanceBench index embedding model is incompatible; rebuild the index.")
        self._index = self._faiss_module().read_index(str(self.configuration.faiss_index_path))
        dimension = manifest.get("embedding_dimension")
        if not isinstance(dimension, int) or dimension <= 0 or getattr(self._index, "d", None) != dimension:
            raise ValueError("FinanceBench index embedding dimension is incompatible; rebuild the index.")
        with self.configuration.bm25_index_path.open("rb") as handle:
            self._bm25 = pickle.load(handle)
        data = json.loads(self.configuration.metadata_path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            raise ValueError("FinanceBench metadata artifact is invalid.")
        self._chunks = data

    def build_or_load(self, chunks: Iterable[BaselineChunk], *, rebuild: bool = False) -> None:
        if rebuild or not self.configuration.manifest_path.is_file():
            self.build(chunks, overwrite=rebuild)
        else:
            self.load()

    def retrieve(self, query: str, k: int | None = None, *, scope: RetrievalScope | None = None, **_options: object) -> list[dict]:
        if not self.ready:
            raise RuntimeError("FinanceBench retriever is not prepared; build or load its index first.")
        if not query.strip():
            raise ValueError("FinanceBench retrieval requires a non-empty query.")
        final_k = k or self.configuration.top_k
        allowed = self._allowed_rows(scope)
        dense_rows = self._dense_rows(query, allowed)
        lexical_rows = self._lexical_rows(query, allowed)
        if self.configuration.retrieval_backend == "dense":
            rows = dense_rows
        elif self.configuration.retrieval_backend == "bm25":
            rows = lexical_rows
        else:
            rows = reciprocal_rank_fusion(dense_rows, lexical_rows, dense_weight=self.configuration.dense_weight, lexical_weight=self.configuration.lexical_weight, rank_constant=self.configuration.rrf_rank_constant)
        candidates = [self._chunks[row] for row in rows[: self.configuration.fused_k]]
        if self.configuration.reranker_enabled:
            reranker = self._reranker or PlaintextCrossEncoderReranker(self.configuration.reranker_model)
            candidates = reranker.rerank(query, candidates[: self.configuration.reranker_candidate_k], final_k)
        return candidates[:final_k]

    def _dense_rows(self, query: str, allowed: set[int] | None) -> list[int]:
        vector = self._embedder().embed_query((self.configuration.embed_query_prefix if self.configuration.embedding_provider == "local_huggingface" else "") + query)
        if vector.ndim != 2 or vector.shape[1] != getattr(self._index, "d", vector.shape[1]): raise ValueError("FinanceBench query embedding dimension is incompatible with the index.")
        requested = len(self._chunks) if allowed is not None else min(self.configuration.dense_k, len(self._chunks))
        _, indexes = self._index.search(vector, requested)
        rows = [int(row) for row in indexes[0] if int(row) >= 0 and (allowed is None or int(row) in allowed)]
        return rows[: self.configuration.dense_k]

    def _lexical_rows(self, query: str, allowed: set[int] | None) -> list[int]:
        scores = np.asarray(self._bm25.get_scores(tokenize(query)))
        ranked = np.argsort(scores)[::-1]
        rows = [int(row) for row in ranked if allowed is None or int(row) in allowed]
        return rows[: self.configuration.lexical_k]

    def _allowed_rows(self, scope: RetrievalScope | None) -> set[int] | None:
        if scope is None:
            return None
        return {int(item["row_idx"]) for item in self._chunks if item.get("metadata", {}).get("source_document_id") == scope.source_document_id}

    def _embedder(self):
        if self._embedding_provider is not None: return self._embedding_provider
        if self._embedding_model is not None:
            class Legacy:
                provider_name = "local_huggingface"
                model_name = "injected-test-model"
                def __init__(self, model, normalize): self.model, self.normalize = model, normalize
                def embed_documents(self, texts): return np.asarray(self.model.encode(list(texts), batch_size=32, show_progress_bar=True, normalize_embeddings=self.normalize), dtype="float32")
                def embed_query(self, text): return np.asarray(self.model.encode([text], normalize_embeddings=self.normalize), dtype="float32")
            self._embedding_provider = Legacy(self._embedding_model, self.configuration.embedding_normalize)
        elif self.configuration.embedding_provider == "ollama": self._embedding_provider = OllamaEmbeddingProvider(self.configuration.embedding_model, self.configuration.ollama_base_url, self.configuration.embedding_timeout_seconds, self.configuration.embedding_batch_size)
        else: self._embedding_provider = LocalHuggingFaceEmbeddingProvider(self.configuration.embedding_model, self.configuration.embedding_normalize)
        return self._embedding_provider

    def _faiss_module(self):
        if self._faiss is None:
            import faiss
            self._faiss = faiss
        return self._faiss

    @staticmethod
    def _serialize(chunk: BaselineChunk, row: int) -> dict:
        return {"row_idx": row, "doc_id": chunk.chunk_id, "document_id": chunk.document_id, "text": chunk.content, "metadata": dict(chunk.metadata)}
