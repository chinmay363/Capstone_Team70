"""Deterministic text chunking before classification or policy assignment."""

from __future__ import annotations

import re
from dataclasses import dataclass

from hp_rag.domain.models import Document, DocumentChunk


@dataclass(frozen=True, slots=True)
class ChunkingConfiguration:
    chunk_size_words: int
    chunk_overlap_words: int = 0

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
                )
            )
            position += stride
            index += 1
        return tuple(chunks)
