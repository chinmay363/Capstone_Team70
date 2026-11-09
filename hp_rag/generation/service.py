"""Generation orchestration that cannot bypass context authorization."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Sequence

from hp_rag.domain.models import ContextCitation, DocumentChunk, GenerationRequest, GenerationResult, RetrievalRequest
from hp_rag.audit import ObservabilityService
from hp_rag.interfaces.providers import LLMProvider
from hp_rag.retrieval import ContextReconstructionService
from hp_rag.retrieval.service import ProtectedRetrieval
from hp_rag.generation.privacy import ResponsePrivacyService
from hp_rag.reranking import AuthorizationSafeReranker


class GenerationService:
    """Generate only from the authenticated Phase 13 authorized context result."""

    def __init__(
        self,
        context_reconstruction: ContextReconstructionService,
        provider: LLMProvider,
        response_privacy: ResponsePrivacyService,
        observability: ObservabilityService | None = None,
        reranker: AuthorizationSafeReranker | None = None,
        citation_metadata_builder: Callable[[DocumentChunk], Mapping[str, str]] | None = None,
    ) -> None:
        self._context_reconstruction = context_reconstruction
        self._provider = provider
        self._response_privacy = response_privacy
        self._observability = observability
        self._reranker = reranker
        self._citation_metadata_builder = citation_metadata_builder

    def generate(
        self,
        request: RetrievalRequest,
        credential: str,
        query_vector: Sequence[float],
        *,
        retrieval: ProtectedRetrieval | None = None,
    ) -> GenerationResult:
        """Generate from authorized context only.

        ``retrieval`` lets a caller that already ran protected retrieval for this
        exact request reuse it instead of searching twice. It carries candidate
        references only: the context is still authenticated, bound to the
        request, authorized chunk by chunk by the PEP and decrypted through the
        KMA inside ``reconstruct``, so passing it cannot widen access.
        """
        try:
            if retrieval is None:
                reconstructed = self._context_reconstruction.retrieve_and_reconstruct(
                    request,
                    credential,
                    query_vector,
                )
            else:
                reconstructed = self._context_reconstruction.reconstruct(request, credential, retrieval)
        except Exception as exc:
            self._record("LLM_GENERATION", "failure", request, error_type=type(exc).__name__)
            raise
        authorized_chunks = reconstructed.chunks
        if not authorized_chunks:
            self._record("LLM_GENERATION", "not_invoked", request, authorized_count=0)
            return GenerationResult(request.request_id, "I don't know.", "not-invoked", release_outcome="no_authorized_context")
        try:
            if self._reranker is not None:
                authorized_chunks = self._reranker.rerank(
                    request.query, authorized_chunks, reconstructed.authorized_chunk_ids
                )
            generated = self._provider.generate(
                GenerationRequest(request.request_id, request.user, request.query, authorized_chunks)
            )
            generated = replace(generated, citations=tuple(self._citation_for(chunk) for chunk in authorized_chunks))
            protected = self._response_privacy.protect(generated, authorized_chunks, request.dataset)
        except Exception as exc:
            self._record("LLM_GENERATION", "failure", request, authorized_count=len(authorized_chunks), error_type=type(exc).__name__)
            raise
        self._record("LLM_GENERATION", "success", request, authorized_count=len(authorized_chunks))
        return protected

    def _record(self, event_type: str, outcome: str, request: RetrievalRequest, *, authorized_count: int | None = None, error_type: str | None = None) -> None:
        if self._observability is not None:
            metadata: dict[str, str | int] = {"request_id": request.request_id, "dataset": request.dataset, "purpose": request.purpose}
            if authorized_count is not None:
                metadata["authorized_count"] = authorized_count
            if error_type:
                metadata["error_type"] = error_type
            self._observability.record(event_type, service="generation", outcome=outcome, actor_id=request.user.user_id, resource_id=request.request_id, metadata=metadata)

    def _citation_for(self, chunk: DocumentChunk) -> ContextCitation:
        return ContextCitation(
            dataset=chunk.dataset,
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            version=chunk.version,
            metadata=(
                dict(self._citation_metadata_builder(chunk))
                if self._citation_metadata_builder is not None
                else {}
            ),
        )
