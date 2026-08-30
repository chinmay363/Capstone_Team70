"""Reproducible adapter-driven handoff into the existing protected ingestion path."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from hp_rag.interfaces.providers import DatasetAdapter


@dataclass(frozen=True, slots=True)
class DatasetIngestionResult:
    dataset: str
    document_count: int
    chunk_count: int
    document_ids: tuple[str, ...]


class DatasetIngestionRunner:
    """Send normalized adapter documents through continual protected ingestion.

    The deterministic request ID is derived only from public dataset/document
    identity and version.  `ContinualLearningService` still binds retries to
    the complete document securely before it permits an idempotent resume.
    """

    def ingest(self, adapter: DatasetAdapter, continual_service: object, requested_by: str, credential: str) -> DatasetIngestionResult:
        document_ids: list[str] = []
        chunk_count = 0
        for document in adapter.iter_documents():
            result = continual_service.ingest(  # type: ignore[attr-defined]
                self._request_id(document.dataset, document.document_id, document.version),
                document,
                requested_by,
                credential,
            )
            document_ids.append(result.document_id)
            chunk_count += len(result.chunk_ids)
        return DatasetIngestionResult(adapter.dataset_name, len(document_ids), chunk_count, tuple(document_ids))

    @staticmethod
    def _request_id(dataset: str, document_id: str, version: int) -> str:
        digest = hashlib.sha256(f"{dataset}:{document_id}:v{version}".encode("utf-8")).hexdigest()[:24]
        return f"dataset-ingest:{dataset}:{digest}"
