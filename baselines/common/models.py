"""Plaintext baseline records; deliberately independent of HP-RAG models."""

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, slots=True)
class BaselineDocument:
    document_id: str
    content: str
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
