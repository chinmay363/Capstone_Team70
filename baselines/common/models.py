"""Plaintext baseline records; deliberately independent of HP-RAG models."""

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, slots=True)
class BaselineDocument:
    document_id: str
    content: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BaselineChunk:
    """Plaintext retrieval unit with provenance retained for citations."""

    chunk_id: str
    document_id: str
    content: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BaselineCitation:
    chunk_id: str
    document_id: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BaselineQuestion:
    question_id: str
    question: str
    answer: str
    source_document_id: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalScope:
    """Optional non-security corpus restriction used for benchmark modes."""

    source_document_id: str


@dataclass(frozen=True, slots=True)
class BaselinePrediction:
    """Stable non-private prediction artifact record."""

    question_id: str
    question: str
    answer: str
    source_document_id: str
    retrieved_document_ids: tuple[str, ...]
    citations: tuple[BaselineCitation, ...]
    retrieval_mode: str
    model: str
    timings: Mapping[str, float]
    configuration: Mapping[str, str | int | float | bool]

    def as_dict(self) -> dict[str, object]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "answer": self.answer,
            "source_document_id": self.source_document_id,
            "retrieved_document_ids": list(self.retrieved_document_ids),
            "citations": [
                {"chunk_id": item.chunk_id, "document_id": item.document_id, "metadata": dict(item.metadata)}
                for item in self.citations
            ],
            "retrieval_mode": self.retrieval_mode,
            "model": self.model,
            "timings": dict(self.timings),
            "configuration": dict(self.configuration),
        }
