"""Trusted-process BM25 retrieval with no plaintext-at-rest persistence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from rank_bm25 import BM25Okapi

from hp_rag.core.models import CandidateChunk, DocumentChunk, LifecycleStatus, RetrievalScope
from hp_rag.core.exceptions import ConfigurationError
from hp_rag.retrieval.access_filter import AccessAttributes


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
    access: AccessAttributes | None = None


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
            chunk.dataset, chunk.document_id, chunk.chunk_id, dict(chunk.descriptive_metadata),
            AccessAttributes.from_resource(chunk),
        )
        self._records[chunk.chunk_id] = (metadata, tokens)
        self._rebuild()
        return metadata

    def insert_many(self, chunks: Sequence[DocumentChunk]) -> int:
        """Bulk-load chunks with a single BM25 rebuild (insert() rebuilds per chunk).

        Chunks without any alphanumeric token cannot be matched lexically and are
        skipped; the number actually inserted is returned.
        """
        staged: dict[str, tuple[LexicalChunkMetadata, tuple[str, ...]]] = {}
        for chunk in chunks:
            if chunk.lifecycle_status is not LifecycleStatus.ACTIVE:
                raise ConfigurationError("Only active chunks may be inserted into the lexical index.")
            tokens = tokenize(chunk.content)
            if not tokens:
                continue
            staged[chunk.chunk_id] = (
                LexicalChunkMetadata(
                    chunk.dataset, chunk.document_id, chunk.chunk_id, dict(chunk.descriptive_metadata),
                    AccessAttributes.from_resource(chunk),
                ),
                tokens,
            )
        self._records.update(staged)
        self._rebuild()
        return len(staged)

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
        access_filter: Callable[[str, AccessAttributes | None], bool] | None = None,
    ) -> Sequence[CandidateChunk]:
        if top_k <= 0:
            raise ConfigurationError("BM25 top_k must be positive.")
        query_tokens = tokenize(query)
        if not query_tokens or self._index is None:
            return ()
        if access_filter is None:
            rows = list(range(len(self._row_chunk_ids)))
            scores = list(self._index.get_scores(list(query_tokens)))
        else:
            # Policy check before search: score only eligible chunks.
            rows = [
                row for row, chunk_id in enumerate(self._row_chunk_ids)
                if access_filter(self._records[chunk_id][0].dataset, self._records[chunk_id][0].access)
            ]
            if not rows:
                return ()
            scores = list(self._index.get_batch_scores(list(query_tokens), rows))
        ranked = sorted(
            zip(rows, scores),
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
