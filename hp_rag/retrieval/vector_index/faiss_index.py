"""FAISS index that accepts only DP-protected, non-content vector records."""

from __future__ import annotations

import math
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import faiss
import numpy as np

from hp_rag.core.models import CandidateChunk, DocumentChunk, LifecycleStatus, RetrievalScope
from hp_rag.core.exceptions import ConfigurationError
from hp_rag.core.protocols import VectorIndexProvider
from hp_rag.retrieval.access_filter import AccessAttributes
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
    descriptive_metadata: Mapping[str, str] = field(default_factory=dict)
    # Access requirements for the policy check before search (None: unknown).
    access: AccessAttributes | None = None


class FaissProtectedVectorIndex(VectorIndexProvider):
    """In-memory FlatIP index rebuilt on changes to exclude obsolete vectors.

    It retains only DP vector values and non-content metadata. Key material,
    ABE material, and plaintext chunk content are outside this boundary.
    """

    def __init__(self, dimension: int, attestor: ProtectedEmbeddingAttestor, persistence_path: Path | None = None) -> None:
        if dimension <= 0:
            raise ConfigurationError("FAISS index dimension must be positive.")
        self._dimension = dimension
        self._attestor = attestor
        self._persistence_path = persistence_path
        self._records: dict[str, tuple[IndexedVectorMetadata, tuple[float, ...]]] = {}
        self._index = faiss.IndexFlatIP(dimension)
        self._row_chunk_ids: list[str] = []
        if persistence_path is not None:
            self._records = self._load()
            self._rebuild()

    def insert(self, chunk: DocumentChunk, embedding: ProtectedEmbedding) -> IndexedVectorMetadata:
        metadata = self._stage(chunk, embedding)
        self._rebuild()
        self._persist()
        return metadata

    def insert_many(self, items) -> tuple[IndexedVectorMetadata, ...]:
        """Bulk-load (chunk, protected embedding) pairs with one FAISS rebuild.

        insert() rebuilds the index per chunk, which is quadratic in corpus size.
        Every item gets the same checks as insert().
        """
        metadata = tuple(self._stage(chunk, embedding) for chunk, embedding in items)
        self._rebuild()
        self._persist()
        return metadata

    def _stage(self, chunk: DocumentChunk, embedding: ProtectedEmbedding) -> IndexedVectorMetadata:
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
            embedding.metadata.privacy_operation_id, dict(chunk.descriptive_metadata),
            AccessAttributes.from_resource(chunk),
        )
        self._records[chunk.chunk_id] = (metadata, embedding.values)
        return metadata

    def delete(self, chunk_id: str) -> bool:
        if chunk_id not in self._records:
            return False
        del self._records[chunk_id]
        self._rebuild()
        self._persist()
        return True

    def synchronize_lifecycle(self, chunk: DocumentChunk) -> bool:
        """Remove a non-active resource from the active index immediately."""
        if chunk.lifecycle_status is LifecycleStatus.ACTIVE:
            return False
        return self.delete(chunk.chunk_id)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int,
        scope: RetrievalScope | None = None,
        access_filter: Callable[[str, AccessAttributes | None], bool] | None = None,
    ) -> Sequence[CandidateChunk]:
        if top_k <= 0:
            raise ConfigurationError("FAISS top_k must be positive.")
        self._validate_vector(tuple(query_vector))
        if not self._row_chunk_ids:
            return ()
        query = np.asarray([query_vector], dtype="float32")
        if access_filter is None:
            scores, rows = self._index.search(query, len(self._row_chunk_ids))
        else:
            # Policy check before search: only rows the user could be granted
            # are handed to FAISS, so ineligible chunks are never ranked.
            eligible = [
                row for row, chunk_id in enumerate(self._row_chunk_ids)
                if access_filter(self._records[chunk_id][0].dataset, self._records[chunk_id][0].access)
            ]
            if not eligible:
                return ()
            parameters = faiss.SearchParameters()
            parameters.sel = faiss.IDSelectorBatch(np.asarray(eligible, dtype="int64"))
            scores, rows = self._index.search(query, len(eligible), params=parameters)
        candidates: list[CandidateChunk] = []
        for rank, (score, row) in enumerate(zip(scores[0], rows[0], strict=True), start=1):
            if row < 0:
                continue
            chunk_id = self._row_chunk_ids[row]
            metadata = self._records[chunk_id][0]
            if scope is not None and not scope.matches(metadata.dataset, metadata.document_id, metadata.descriptive_metadata):
                continue
            candidates.append(CandidateChunk(chunk_id, float(score), metadata.vector_id, dense_rank=rank))
            if len(candidates) == top_k:
                break
        return tuple(candidates)

    def metadata_for(self, chunk_id: str) -> IndexedVectorMetadata | None:
        record = self._records.get(chunk_id)
        return None if record is None else record[0]

    def missing_access_chunk_ids(self) -> tuple[str, ...]:
        return tuple(chunk_id for chunk_id, (metadata, _) in self._records.items() if metadata.access is None)

    def set_access(self, updates: Mapping[str, AccessAttributes]) -> int:
        """Backfill access attributes for entries written before they existed."""
        changed = 0
        for chunk_id, access in updates.items():
            record = self._records.get(chunk_id)
            if record is not None and record[0].access != access:
                self._records[chunk_id] = (replace(record[0], access=access), record[1])
                changed += 1
        if changed:
            self._persist()
        return changed

    def indexed_chunk_ids(self) -> tuple[str, ...]:
        """Return non-content identities for persistent-state integrity checks."""
        return tuple(self._records)

    def stored_vector(self, chunk_id: str) -> tuple[float, ...]:
        """Return the DP-protected vector for one chunk (for HE index mirroring)."""
        record = self._records.get(chunk_id)
        if record is None:
            raise ConfigurationError("No DP-protected vector is indexed for the chunk.")
        return record[1]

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

    def _load(self) -> dict[str, tuple[IndexedVectorMetadata, tuple[float, ...]]]:
        if self._persistence_path is None or not self._persistence_path.exists():
            return {}
        try:
            payload = json.loads(self._persistence_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("index snapshot must be an object")
            records = {}
            for chunk_id, item in payload.items():
                if not isinstance(chunk_id, str) or not isinstance(item, dict):
                    raise ValueError("index snapshot entry is malformed")
                metadata = IndexedVectorMetadata(
                    str(item["vector_id"]), str(item["dataset"]), str(item["document_id"]), chunk_id,
                    int(item["version"]), str(item["embedding_model"]), int(item["dimension"]), str(item["privacy_operation_id"]),
                    self._string_mapping(item.get("descriptive_metadata", {})),
                    AccessAttributes.from_json(item["access"]) if isinstance(item.get("access"), dict) else None,
                )
                values = tuple(float(value) for value in item["values"])
                if metadata.dimension != self._dimension:
                    raise ValueError("index snapshot dimension does not match configuration")
                self._validate_vector(values)
                records[chunk_id] = (metadata, values)
            return records
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError("Local protected FAISS snapshot could not be read safely.") from exc

    def _persist(self) -> None:
        if self._persistence_path is None:
            return
        self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            chunk_id: {
                "vector_id": metadata.vector_id, "dataset": metadata.dataset, "document_id": metadata.document_id,
                "version": metadata.version, "embedding_model": metadata.embedding_model,
                "dimension": metadata.dimension, "privacy_operation_id": metadata.privacy_operation_id,
                "descriptive_metadata": dict(metadata.descriptive_metadata),
                "access": None if metadata.access is None else metadata.access.to_json(),
                "values": list(values),
            }
            for chunk_id, (metadata, values) in self._records.items()
        }
        temporary = self._persistence_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._persistence_path)

    @staticmethod
    def _string_mapping(value: object) -> dict[str, str]:
        if not isinstance(value, dict) or any(not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()):
            raise ValueError("Index metadata mappings must contain strings.")
        return dict(value)
