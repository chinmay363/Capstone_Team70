"""Orchestration for transient plaintext embedding before DP protection."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from collections.abc import Sequence

from hp_rag.domain.models import DocumentChunk, Embedding, LifecycleStatus
from hp_rag.exceptions import ConfigurationError
from hp_rag.interfaces.providers import EmbeddingProvider


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """Transient semantic vectors and chunks associated with their embedding IDs."""

    chunks: tuple[DocumentChunk, ...]
    embeddings: tuple[Embedding, ...]


class EmbeddingService:
    """Associate provider-created embeddings with source chunks without storing raw vectors."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider

    def embed_chunks(self, chunks: Sequence[DocumentChunk]) -> EmbeddingBatch:
        source_chunks = tuple(chunks)
        self._validate_chunks(source_chunks)
        embeddings = tuple(self._provider.embed(source_chunks))
        if len(embeddings) != len(source_chunks):
            raise ConfigurationError("Embedding provider returned a different number of vectors than chunks.")
        enriched_chunks: list[DocumentChunk] = []
        for chunk, embedding in zip(source_chunks, embeddings, strict=True):
            if embedding.metadata.chunk_id != chunk.chunk_id:
                raise ConfigurationError("Embedding provider returned a vector for the wrong chunk.")
            if embedding.metadata.dataset != chunk.dataset:
                raise ConfigurationError("Embedding provider returned a vector for the wrong dataset.")
            if embedding.metadata.dimension != len(embedding.values):
                raise ConfigurationError("Embedding metadata dimension does not match vector values.")
            enriched_chunks.append(replace(chunk, embedding_id=embedding.metadata.vector_id))
        return EmbeddingBatch(tuple(enriched_chunks), embeddings)

    def embed_query(self, dataset: str, request_id: str, query: str) -> tuple[float, ...]:
        """Embed one transient query without creating a stored chunk record."""
        if not dataset.strip() or not request_id.strip() or not query.strip():
            raise ConfigurationError("A dataset, request ID, and query are required for query embedding.")
        transient = DocumentChunk(dataset, "transient-query", f"query:{request_id}", 0, query)
        result = tuple(self._provider.embed((transient,)))
        if len(result) != 1 or result[0].metadata.chunk_id != transient.chunk_id:
            raise ConfigurationError("Embedding provider returned an invalid query embedding.")
        embedding = result[0]
        if embedding.metadata.dataset != dataset or embedding.metadata.dimension != len(embedding.values):
            raise ConfigurationError("Embedding provider returned an invalid query vector.")
        return embedding.values

    @staticmethod
    def _validate_chunks(chunks: Sequence[DocumentChunk]) -> None:
        seen_chunk_ids: set[str] = set()
        for chunk in chunks:
            if chunk.lifecycle_status is not LifecycleStatus.ACTIVE:
                raise ConfigurationError("Only active chunks may enter the embedding pipeline.")
            if not chunk.content.strip():
                raise ConfigurationError("A plaintext chunk is required for semantic embedding.")
            if chunk.chunk_id in seen_chunk_ids:
                raise ConfigurationError("Embedding batches cannot contain duplicate chunk identifiers.")
            seen_chunk_ids.add(chunk.chunk_id)
