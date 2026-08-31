"""Trusted-process BM25 retrieval with no plaintext-at-rest persistence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence

from rank_bm25 import BM25Okapi

from hp_rag.core.models import CandidateChunk, DocumentChunk, LifecycleStatus, RetrievalScope
from hp_rag.core.exceptions import ConfigurationError


def tokenize(text: str) -> tuple[str, ...]:
    """Use a deterministic lexical representation without retaining raw chunks."""
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass(frozen=True, slots=True)
class LexicalChunkMetadata:
    """Non-content identifiers and retrieval metadata retained beside BM25 tokens."""

    dataset: str
    document_id: str
    chunk_id: str
    descriptive_metadata: Mapping[str, str]


class BM25LexicalIndex:
    """An explicitly non-persistent index rebuilt from controlled ingestion.

    Tokens exist only in this trusted process to support lexical candidate
    discovery.  The class intentionally exposes no save/load/snapshot API,
    so it cannot create a new plaintext-at-rest representation.
    """

    def __init__(self) -> None:
        self._records: dict[str, tuple[LexicalChunkMetadata, tuple[str, ...]]] = {}
        self._index: BM25Okapi | None = None
        self._row_chunk_ids: tuple[str, ...] = ()

    def insert(self, chunk: DocumentChunk) -> LexicalChunkMetadata:
        if chunk.lifecycle_status is not LifecycleStatus.ACTIVE:
            raise ConfigurationError("Only active chunks may be inserted into the lexical index.")
        tokens = tokenize(chunk.content)
        if not tokens:
            raise ConfigurationError("Lexical indexing requires non-empty chunk text.")
        metadata = LexicalChunkMetadata(
            chunk.dataset, chunk.document_id, chunk.chunk_id, dict(chunk.descriptive_metadata)
        )
        self._records[chunk.chunk_id] = (metadata, tokens)
        self._rebuild()
        return metadata

    def delete(self, chunk_id: str) -> bool:
        if chunk_id not in self._records:
            return False
        del self._records[chunk_id]
        self._rebuild()
        return True

    def synchronize_lifecycle(self, chunk: DocumentChunk) -> bool:
        return False if chunk.lifecycle_status is LifecycleStatus.ACTIVE else self.delete(chunk.chunk_id)

    def search(
        self,
        query: str,
        top_k: int,
        scope: RetrievalScope | None = None,
    ) -> Sequence[CandidateChunk]:
        if top_k <= 0:
            raise ConfigurationError("BM25 top_k must be positive.")
        query_tokens = tokenize(query)
        if not query_tokens or self._index is None:
            return ()
        scores = self._index.get_scores(list(query_tokens))
        ranked = sorted(
            enumerate(scores),
            key=lambda item: (-float(item[1]), self._row_chunk_ids[item[0]]),
        )
        results: list[CandidateChunk] = []
        for rank, (row, score) in enumerate(ranked, start=1):
            chunk_id = self._row_chunk_ids[row]
            metadata = self._records[chunk_id][0]
            if scope is not None and not scope.matches(metadata.dataset, metadata.document_id, metadata.descriptive_metadata):
                continue
            results.append(CandidateChunk(chunk_id, float(score), f"lexical:{chunk_id}", lexical_rank=rank))
            if len(results) == top_k:
                break
        return tuple(results)

    def metadata_for(self, chunk_id: str) -> LexicalChunkMetadata | None:
        record = self._records.get(chunk_id)
        return None if record is None else record[0]

    def __getstate__(self):
        raise TypeError("BM25 lexical state is intentionally non-persistent.")

    def _rebuild(self) -> None:
        self._row_chunk_ids = tuple(sorted(self._records))
        self._index = (
            BM25Okapi([list(self._records[chunk_id][1]) for chunk_id in self._row_chunk_ids])
            if self._row_chunk_ids
            else None
        )
