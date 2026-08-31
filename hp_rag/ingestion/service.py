"""Trusted indexing preparation: normalize, chunk, classify, then assign policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from hp_rag.ingestion.classification.sensitivity import ChunkClassificationService
from hp_rag.core.models import Document, DocumentChunk, Policy
from hp_rag.ingestion.chunking import TextChunker
from hp_rag.core.protocols import DatasetAdapter
from hp_rag.policy.assignment import PolicyAssignmentService


@dataclass(frozen=True, slots=True)
class PreparedDocument:
    """Transient indexing output before encryption and persistent storage."""

    document: Document
    chunks: tuple[DocumentChunk, ...]
    policies: tuple[Policy, ...]


class DocumentIngestionService:
    """Implements the mandatory chunk-first preparation order."""

    def __init__(
        self,
        chunker: TextChunker,
        classifier: ChunkClassificationService,
        policy_assigner: PolicyAssignmentService,
    ):
        self._chunker = chunker
        self._classifier = classifier
        self._policy_assigner = policy_assigner

    def prepare_adapter(self, adapter: DatasetAdapter) -> Iterable[PreparedDocument]:
        for document in adapter.iter_documents():
            yield self.prepare_document(adapter.normalize_document(document))

    def prepare_document(self, document: Document) -> PreparedDocument:
        assigned_chunks = []
        policies = []
        for unclassified_chunk in self._chunker.chunk(document):
            classified_chunk = self._with_classification(unclassified_chunk)
            assignment = self._policy_assigner.assign(classified_chunk)
            assigned_chunks.append(assignment.chunk)
            policies.append(assignment.policy)
        return PreparedDocument(document=document, chunks=tuple(assigned_chunks), policies=tuple(policies))

    def _with_classification(self, chunk: DocumentChunk) -> DocumentChunk:
        from dataclasses import replace

        return replace(chunk, classification=self._classifier.classify(chunk))
