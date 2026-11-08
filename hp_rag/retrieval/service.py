"""Secure candidate retrieval from transient query vectors and DP vectors."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Sequence

from hp_rag.core.models import CandidateChunk, RetrievalRequest, RetrievalScope
from hp_rag.audit import ObservabilityService
from hp_rag.core.exceptions import ConfigurationError
from hp_rag.core.protocols import HomomorphicEncryptionProvider
from hp_rag.retrieval.query_protection.service import ProtectedQuery, QueryProtectionService
from hp_rag.retrieval.fusion import HybridRetrievalConfig, ReciprocalRankFusion
from hp_rag.retrieval.access_filter import PreSearchAccessFilter
from hp_rag.retrieval.lexical import BM25LexicalIndex
from hp_rag.retrieval.vector_index.faiss_index import FaissProtectedVectorIndex
from hp_rag.retrieval.vector_index.encrypted_index import SCORED_WITH_EXACT_QUERY, CKKSEncryptedVectorIndex, unit_vector


@dataclass(frozen=True, slots=True)
class ProtectedRetrieval:
    """Non-content candidate references produced by protected retrieval."""

    protected_query: ProtectedQuery
    ann_candidates: tuple[CandidateChunk, ...]
    refined_candidates: tuple[CandidateChunk, ...]
    lexical_candidates: tuple[CandidateChunk, ...] = ()
    fused_candidates: tuple[CandidateChunk, ...] = ()
    # Policy check before search: rows the user could never be granted.
    pre_search_excluded: int = 0


class SecureRetrievalService:
    """Orchestrates protected dense, lexical, fusion, and CKKS candidate stages."""

    def __init__(
        self,
        query_protection: QueryProtectionService,
        vector_index: FaissProtectedVectorIndex,
        he_provider: HomomorphicEncryptionProvider,
        observability: ObservabilityService | None = None,
        lexical_index: BM25LexicalIndex | None = None,
        configuration: HybridRetrievalConfig | None = None,
        fusion: ReciprocalRankFusion | None = None,
        encrypted_index: CKKSEncryptedVectorIndex | None = None,
    ) -> None:
        self._query_protection = query_protection
        self._vector_index = vector_index
        self._he_provider = he_provider
        self._observability = observability
        self._lexical_index = lexical_index
        self._configuration = configuration or HybridRetrievalConfig(
            bm25_enabled=lexical_index is not None,
        )
        if self._configuration.bm25_enabled and lexical_index is None:
            raise ConfigurationError("BM25 retrieval is enabled but no trusted lexical index is configured.")
        self._fusion = fusion or ReciprocalRankFusion()
        self._encrypted_index = encrypted_index

    def retrieve(self, request: RetrievalRequest, query_vector: Sequence[float]) -> ProtectedRetrieval:
        if not query_vector:
            raise ConfigurationError("A transient query embedding is required for protected retrieval.")
        started = perf_counter()
        try:
            scope = self._effective_scope(request)
            # Two tracks: FAISS (searchable in the clear) only gets the
            # DP-noised query; the exact query is encrypted by the key holder
            # and scored only as ciphertext against exact stored ciphertexts.
            protected_query, search_vector = self._query_protection.prepare(request, tuple(query_vector))
            encrypt_query = getattr(self._he_provider, "encrypt_query", None)
            if encrypt_query is not None and self._encrypted_index is not None:
                protected_query = replace(protected_query, encrypted_query=encrypt_query(unit_vector(query_vector)))
            access_filter = (
                PreSearchAccessFilter(request.user, request.dataset, request.purpose)
                if self._configuration.pre_search_policy_enabled else None
            )
            ann_candidates = self._dense_candidates(protected_query, search_vector, scope, access_filter)
            lexical_candidates = self._lexical_candidates(request.query, scope, access_filter)
            fused = self._with_index_vector_ids(self._fusion.fuse(ann_candidates, lexical_candidates, self._configuration))
            pool = fused + self._full_scan_pool(fused, search_vector, scope, request, protected_query.encrypted_query)
            refined = self._refine_fused(search_vector, pool, lexical_candidates, request.top_k, protected_query.encrypted_query)
        except Exception as exc:
            self._record("HE_RETRIEVAL", "failure", request, error_type=type(exc).__name__, latency_ms=int((perf_counter() - started) * 1000))
            raise
        self._record(
            "HE_RETRIEVAL",
            "success",
            request,
            candidate_count=len(ann_candidates),
            refined_count=len(refined),
            lexical_count=len(lexical_candidates),
            fused_count=len(fused),
            latency_ms=int((perf_counter() - started) * 1000),
        )
        return ProtectedRetrieval(
            protected_query, tuple(ann_candidates), tuple(refined),
            tuple(lexical_candidates), tuple(fused),
            0 if access_filter is None else access_filter.excluded,
        )

    def _with_index_vector_ids(self, candidates: tuple[CandidateChunk, ...]) -> tuple[CandidateChunk, ...]:
        """BM25-only candidates carry a lexical placeholder vector id; give them
        the vector id the index holds so they are scored under encryption too
        (otherwise candidate_vectors drops them and they never get an HE rank)."""
        resolved: list[CandidateChunk] = []
        for candidate in candidates:
            metadata = self._vector_index.metadata_for(candidate.chunk_id) if candidate.dense_rank is None else None
            resolved.append(replace(candidate, vector_id=metadata.vector_id) if metadata is not None else candidate)
        return tuple(resolved)

    def _full_scan_pool(self, fused, search_vector, scope, request: RetrievalRequest, encrypted_query: bytes | None) -> tuple[CandidateChunk, ...]:
        """Every eligible chunk FAISS did not already propose, if the corpus is
        small enough for an encrypted full scan (HE_FULL_SCAN_MAX_CHUNKS)."""
        limit = self._configuration.he_full_scan_max_chunks
        if limit <= 0 or encrypted_query is None or self._encrypted_index is None:
            return ()
        scan_filter = (
            PreSearchAccessFilter(request.user, request.dataset, request.purpose)
            if self._configuration.pre_search_policy_enabled else None
        )
        if scan_filter is None:
            eligible = tuple(self._vector_index.search(tuple(search_vector), limit + 1, scope))
        else:
            eligible = tuple(self._vector_index.search(tuple(search_vector), limit + 1, scope, access_filter=scan_filter))
        if len(eligible) > limit:
            return ()  # too many to score under encryption; keep the candidate pool
        proposed = {candidate.chunk_id for candidate in fused}
        return tuple(candidate for candidate in eligible if candidate.chunk_id not in proposed)

    def _dense_candidates(
        self,
        protected_query: ProtectedQuery,
        query_vector: Sequence[float],
        scope: RetrievalScope | None,
        access_filter: PreSearchAccessFilter | None = None,
    ) -> tuple[CandidateChunk, ...]:
        if not self._configuration.dense_enabled:
            return ()
        return self._query_protection.candidates(
            protected_query, tuple(query_vector), self._vector_index,
            top_k=self._configuration.dense_k, scope=scope, access_filter=access_filter,
        )

    def _lexical_candidates(self, query: str, scope: RetrievalScope | None, access_filter: PreSearchAccessFilter | None = None) -> tuple[CandidateChunk, ...]:
        if not self._configuration.bm25_enabled or self._lexical_index is None:
            return ()
        if access_filter is None:
            return tuple(self._lexical_index.search(query, self._configuration.lexical_k, scope))
        return tuple(self._lexical_index.search(query, self._configuration.lexical_k, scope, access_filter=access_filter))

    def _refine_fused(
        self,
        query_vector: Sequence[float],
        fused: tuple[CandidateChunk, ...],
        lexical_candidates: tuple[CandidateChunk, ...],
        top_k: int,
        encrypted_query: bytes | None = None,
    ) -> tuple[CandidateChunk, ...]:
        if not fused:
            return ()
        candidate_vectors = self._vector_index.candidate_vectors(fused)
        if not candidate_vectors:
            return tuple(fused[:top_k])
        if self._encrypted_index is not None:
            # Score against the stored CKKS ciphertexts (Encrypted Vector
            # Index); candidate vectors are not re-read in plaintext here.
            current = {
                chunk_id for chunk_id in candidate_vectors
                if self._encrypted_index.vector_id_for(chunk_id) == self._vector_index.metadata_for(chunk_id).vector_id
            }
            if current != set(candidate_vectors):
                raise ConfigurationError("Encrypted vector index is out of step with the DP vector index.")
            ciphertexts = self._encrypted_index.ciphertexts(tuple(candidate_vectors))
            exact_ids = {
                chunk_id for chunk_id in ciphertexts
                if self._encrypted_index.source_for(chunk_id) in SCORED_WITH_EXACT_QUERY
            } if encrypted_query is not None else set()
            legacy = {chunk_id: value for chunk_id, value in ciphertexts.items() if chunk_id not in exact_ids}
            exact_ranked: tuple[CandidateChunk, ...] = ()
            if exact_ids:
                exact_ranked = self._he_provider.refine_with_encrypted_query(
                    encrypted_query, {chunk_id: ciphertexts[chunk_id] for chunk_id in exact_ids}, len(exact_ids)
                )
            legacy_ranked: tuple[CandidateChunk, ...] = ()
            if legacy:
                # Legacy ciphertexts mirror DP vectors, so they are scored with
                # the DP query to stay in one geometry (a rebuild or re-upload
                # upgrades them). They are ranked after the exact entries: a
                # few legacy chunks must not push the whole pool onto the noisy
                # DP query, and their noisy scores are not comparable anyway.
                legacy_ranked = self._he_provider.refine_encrypted(query_vector, legacy, len(legacy))
            refined = exact_ranked + legacy_ranked
        else:
            refined = self._he_provider.refine_candidates(query_vector, candidate_vectors, len(candidate_vectors))
        fused_by_id = {candidate.chunk_id: candidate for candidate in fused}
        semantic_candidates = tuple(
            CandidateChunk(
                candidate.chunk_id,
                candidate.score,
                fused_by_id[candidate.chunk_id].vector_id,
                dense_rank=rank,
                lexical_rank=fused_by_id[candidate.chunk_id].lexical_rank,
                fused_rank=fused_by_id[candidate.chunk_id].fused_rank,
            )
            for rank, candidate in enumerate(refined, start=1)
            if candidate.chunk_id in fused_by_id
        )
        lexical_fused = tuple(
            candidate for candidate in lexical_candidates if candidate.chunk_id in fused_by_id
        )
        return self._fusion.fuse(semantic_candidates, lexical_fused, self._configuration, limit=top_k)

    def _effective_scope(self, request: RetrievalRequest) -> RetrievalScope:
        scope = request.scope if self._configuration.metadata_filtering_enabled else None
        scope = scope or RetrievalScope(dataset=request.dataset)
        if scope.dataset is not None and scope.dataset != request.dataset:
            raise ConfigurationError("Retrieval scope dataset must match the request dataset.")
        return scope

    def _record(
        self,
        event_type: str,
        outcome: str,
        request: RetrievalRequest,
        *,
        candidate_count: int | None = None,
        refined_count: int | None = None,
        lexical_count: int | None = None,
        fused_count: int | None = None,
        latency_ms: int | None = None,
        error_type: str | None = None,
    ) -> None:
        if self._observability is not None:
            metadata: dict[str, str | int] = {"request_id": request.request_id, "dataset": request.dataset, "purpose": request.purpose, "top_k": request.top_k}
            if candidate_count is not None:
                metadata["candidate_count"] = candidate_count
            if refined_count is not None:
                metadata["refined_count"] = refined_count
            if lexical_count is not None:
                metadata["lexical_count"] = lexical_count
            if fused_count is not None:
                metadata["fused_count"] = fused_count
            if latency_ms is not None:
                metadata["latency_ms"] = latency_ms
            if error_type:
                metadata["error_type"] = error_type
            self._observability.record(event_type, service="retrieval", outcome=outcome, actor_id=request.user.user_id, resource_id=request.request_id, metadata=metadata)
