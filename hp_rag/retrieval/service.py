"""Secure candidate retrieval from transient query vectors and DP vectors."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Sequence

from hp_rag.domain.models import CandidateChunk, RetrievalRequest
from hp_rag.audit import ObservabilityService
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
        observability: ObservabilityService | None = None,
    ) -> None:
        self._query_protection = query_protection
        self._vector_index = vector_index
        self._he_provider = he_provider
        self._observability = observability

    def retrieve(self, request: RetrievalRequest, query_vector: Sequence[float]) -> ProtectedRetrieval:
        if not query_vector:
            raise ConfigurationError("A transient query embedding is required for protected retrieval.")
        started = perf_counter()
        try:
            protected_query = self._query_protection.protect(request)
            ann_candidates = self._query_protection.candidates(
                protected_query, tuple(query_vector), self._vector_index
            )
            candidate_vectors = self._vector_index.candidate_vectors(ann_candidates)
            refined = self._he_provider.refine_candidates(query_vector, candidate_vectors, request.top_k)
        except Exception as exc:
            self._record("HE_RETRIEVAL", "failure", request, error_type=type(exc).__name__, latency_ms=int((perf_counter() - started) * 1000))
            raise
        self._record(
            "HE_RETRIEVAL",
            "success",
            request,
            candidate_count=len(ann_candidates),
            refined_count=len(refined),
            latency_ms=int((perf_counter() - started) * 1000),
        )
        return ProtectedRetrieval(protected_query, tuple(ann_candidates), tuple(refined))

    def _record(
        self,
        event_type: str,
        outcome: str,
        request: RetrievalRequest,
        *,
        candidate_count: int | None = None,
        refined_count: int | None = None,
        latency_ms: int | None = None,
        error_type: str | None = None,
    ) -> None:
        if self._observability is not None:
            metadata: dict[str, str | int] = {"request_id": request.request_id, "dataset": request.dataset, "purpose": request.purpose, "top_k": request.top_k}
            if candidate_count is not None:
                metadata["candidate_count"] = candidate_count
            if refined_count is not None:
                metadata["refined_count"] = refined_count
            if latency_ms is not None:
                metadata["latency_ms"] = latency_ms
            if error_type:
                metadata["error_type"] = error_type
            self._observability.record(event_type, service="retrieval", outcome=outcome, actor_id=request.user.user_id, resource_id=request.request_id, metadata=metadata)
