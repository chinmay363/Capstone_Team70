"""Deterministic text chunking before classification or policy assignment."""

from __future__ import annotations

import re
from dataclasses import dataclass

from hp_rag.domain.models import Document, DocumentChunk


@dataclass(frozen=True, slots=True)
class ChunkingConfiguration:
    chunk_size_words: int
    chunk_overlap_words: int = 0
    prefer_paragraph_boundaries: bool = True

    def __post_init__(self) -> None:
        if self.chunk_size_words < 1:
            raise ValueError("Chunk size must be positive.")
        if not 0 <= self.chunk_overlap_words < self.chunk_size_words:
            raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")


class TextChunker:
    """Splits normalized documents into deterministic word-window chunks."""

    def __init__(self, configuration: ChunkingConfiguration):
        self._configuration = configuration

    def chunk(self, document: Document) -> tuple[DocumentChunk, ...]:
        if self._configuration.prefer_paragraph_boundaries:
            paragraphs = tuple(
                item.strip() for item in re.split(r"\n\s*\n+", document.content) if item.strip()
            )
            if len(paragraphs) > 1:
                return self._chunk_paragraphs(document, paragraphs)
        words = re.findall(r"\S+", document.content)
        if not words:
            return ()
        chunks: list[DocumentChunk] = []
        position = 0
        index = 0
        stride = self._configuration.chunk_size_words - self._configuration.chunk_overlap_words
        while position < len(words):
            content = " ".join(words[position : position + self._configuration.chunk_size_words])
            chunks.append(
                DocumentChunk(
                    dataset=document.dataset,
                    document_id=document.document_id,
                    # Version-scoping prevents an updated document from
                    # overwriting (or being confused with) an earlier
                    # encrypted/indexed representation before supersession is
                    # complete.
                    chunk_id=f"{document.document_id}:v{document.version}:chunk:{index}",
                    chunk_index=index,
                    content=content,
                    version=document.version,
                    descriptive_metadata=dict(document.metadata),
                    source_security_metadata=dict(document.security_metadata),
                )
            )
            position += stride
            index += 1
        return tuple(chunks)

    def _chunk_paragraphs(self, document: Document, paragraphs: tuple[str, ...]) -> tuple[DocumentChunk, ...]:
        """Keep natural source blocks together until a configured size forces a split."""
        chunks: list[DocumentChunk] = []
        pending: list[str] = []
        pending_size = 0

        def emit(parts: list[str]) -> None:
            if not parts:
                return
            chunks.append(
                DocumentChunk(
                    dataset=document.dataset,
                    document_id=document.document_id,
                    chunk_id=f"{document.document_id}:v{document.version}:chunk:{len(chunks)}",
                    chunk_index=len(chunks),
                    content="\n\n".join(parts),
                    version=document.version,
                    descriptive_metadata=dict(document.metadata),
                    source_security_metadata=dict(document.security_metadata),
                )
            )

        for paragraph in paragraphs:
            words = re.findall(r"\S+", paragraph)
            if not words:
                continue
            if len(words) > self._configuration.chunk_size_words:
                emit(pending)
                pending, pending_size = [], 0
                emit(self._word_windows(words))
                continue
            if pending and pending_size + len(words) > self._configuration.chunk_size_words:
                emit(pending)
                pending, pending_size = [], 0
            pending.append(paragraph)
            pending_size += len(words)
        emit(pending)
        return tuple(chunks)

    def _word_windows(self, words: list[str]) -> list[str]:
        pieces: list[str] = []
        position = 0
        stride = self._configuration.chunk_size_words - self._configuration.chunk_overlap_words
        while position < len(words):
            pieces.append(" ".join(words[position : position + self._configuration.chunk_size_words]))
            position += stride
        return pieces
