"""Secure candidate retrieval from transient query vectors and DP vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from hp_rag.domain.models import CandidateChunk, RetrievalRequest
from hp_rag.exceptions import ConfigurationError
from hp_rag.interfaces.providers import HomomorphicEncryptionProvider
from hp_rag.query_protection.service import ProtectedQuery, QueryProtectionService
from hp_rag.vector_index.faiss_index import FaissProtectedVectorIndex


@dataclass(frozen=True, slots=True)
class ProtectedRetrieval:
    """Non-content candidate references produced by protected retrieval."""

    protected_query: ProtectedQuery
    ann_candidates: tuple[CandidateChunk, ...]
    refined_candidates: tuple[CandidateChunk, ...]


class SecureRetrievalService:
    """Orchestrates transient query handling, ANN, and CKKS candidate refinement."""

    def __init__(
        self,
        query_protection: QueryProtectionService,
        vector_index: FaissProtectedVectorIndex,
        he_provider: HomomorphicEncryptionProvider,
    ) -> None:
        self._query_protection = query_protection
        self._vector_index = vector_index
        self._he_provider = he_provider

    def retrieve(self, request: RetrievalRequest, query_vector: Sequence[float]) -> ProtectedRetrieval:
        if not query_vector:
            raise ConfigurationError("A transient query embedding is required for protected retrieval.")
        protected_query = self._query_protection.protect(request)
        ann_candidates = self._query_protection.candidates(
            protected_query, tuple(query_vector), self._vector_index
        )
        candidate_vectors = self._vector_index.candidate_vectors(ann_candidates)
        refined = self._he_provider.refine_candidates(query_vector, candidate_vectors, request.top_k)
        return ProtectedRetrieval(protected_query, tuple(ann_candidates), tuple(refined))
