"""FAISS index that accepts only DP-protected, non-content vector records."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np

from hp_rag.domain.models import CandidateChunk, DocumentChunk, LifecycleStatus
from hp_rag.exceptions import ConfigurationError
from hp_rag.interfaces.providers import VectorIndexProvider
from hp_rag.privacy.protected_embedding import ProtectedEmbedding, ProtectedEmbeddingAttestor


@dataclass(frozen=True, slots=True)
class IndexedVectorMetadata:
    """Non-sensitive identity retained by the ANN layer for later authorization."""

    vector_id: str
    dataset: str
    document_id: str
    chunk_id: str
    version: int
    embedding_model: str
    dimension: int
    privacy_operation_id: str


class FaissProtectedVectorIndex(VectorIndexProvider):
    """In-memory FlatIP index rebuilt on changes to exclude obsolete vectors.

    It retains only DP vector values and non-content metadata. Key material,
    ABE material, and plaintext chunk content are outside this boundary.
    """

    def __init__(self, dimension: int, attestor: ProtectedEmbeddingAttestor) -> None:
        if dimension <= 0:
            raise ConfigurationError("FAISS index dimension must be positive.")
        self._dimension = dimension
        self._attestor = attestor
        self._records: dict[str, tuple[IndexedVectorMetadata, tuple[float, ...]]] = {}
        self._index = faiss.IndexFlatIP(dimension)
        self._row_chunk_ids: list[str] = []

    def insert(self, chunk: DocumentChunk, embedding: ProtectedEmbedding) -> IndexedVectorMetadata:
        if chunk.lifecycle_status is not LifecycleStatus.ACTIVE:
            raise ConfigurationError("Only active chunks may be indexed.")
        if not isinstance(embedding, ProtectedEmbedding):
            raise ConfigurationError("FAISS accepts only DP-protected embeddings issued by the privacy service.")
        self._attestor.verify(embedding)
        self._validate_vector(embedding.values)
        if embedding.metadata.chunk_id != chunk.chunk_id or embedding.metadata.dataset != chunk.dataset:
            raise ConfigurationError("Embedding identity does not match the indexed chunk.")
        metadata = IndexedVectorMetadata(
            embedding.metadata.vector_id, chunk.dataset, chunk.document_id, chunk.chunk_id,
            chunk.version, embedding.metadata.embedding_model, self._dimension,
            embedding.metadata.privacy_operation_id,
        )
        self._records[chunk.chunk_id] = (metadata, embedding.values)
        self._rebuild()
        return metadata

    def delete(self, chunk_id: str) -> bool:
        if chunk_id not in self._records:
            return False
        del self._records[chunk_id]
        self._rebuild()
        return True

    def synchronize_lifecycle(self, chunk: DocumentChunk) -> bool:
        """Remove a non-active resource from the active index immediately."""
        if chunk.lifecycle_status is LifecycleStatus.ACTIVE:
            return False
        return self.delete(chunk.chunk_id)

    def search(self, query_vector: Sequence[float], top_k: int) -> Sequence[CandidateChunk]:
        if top_k <= 0:
            raise ConfigurationError("FAISS top_k must be positive.")
        self._validate_vector(tuple(query_vector))
        if not self._row_chunk_ids:
            return ()
        scores, rows = self._index.search(np.asarray([query_vector], dtype="float32"), min(top_k, len(self._row_chunk_ids)))
        return tuple(
            CandidateChunk(self._row_chunk_ids[row], float(score), self._records[self._row_chunk_ids[row]][0].vector_id)
            for score, row in zip(scores[0], rows[0], strict=True) if row >= 0
        )

    def metadata_for(self, chunk_id: str) -> IndexedVectorMetadata | None:
        record = self._records.get(chunk_id)
        return None if record is None else record[0]

    def candidate_vectors(self, candidates: Sequence[CandidateChunk]) -> dict[str, tuple[float, ...]]:
        """Return only current DP-protected vectors for an ANN candidate set."""
        result: dict[str, tuple[float, ...]] = {}
        for candidate in candidates:
            record = self._records.get(candidate.chunk_id)
            if record is None or record[0].vector_id != candidate.vector_id:
                continue
            result[candidate.chunk_id] = record[1]
        return result

    def _validate_vector(self, values: Sequence[float]) -> None:
        if len(values) != self._dimension or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ConfigurationError("FAISS vector dimensions and values must be valid finite numbers.")

    def _rebuild(self) -> None:
        self._index = faiss.IndexFlatIP(self._dimension)
        self._row_chunk_ids = list(self._records)
        if self._row_chunk_ids:
            vectors = np.asarray([self._records[item][1] for item in self._row_chunk_ids], dtype="float32")
            self._index.add(vectors)
