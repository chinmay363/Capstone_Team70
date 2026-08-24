"""Generation orchestration that cannot bypass context authorization."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from hp_rag.domain.models import ContextCitation, DocumentChunk, GenerationRequest, GenerationResult, RetrievalRequest
from hp_rag.audit import ObservabilityService
from hp_rag.interfaces.providers import LLMProvider
from hp_rag.retrieval import ContextReconstructionService
from hp_rag.generation.privacy import ResponsePrivacyService


class GenerationService:
    """Generate only from the authenticated Phase 13 authorized context result."""

    def __init__(
        self,
        context_reconstruction: ContextReconstructionService,
        provider: LLMProvider,
        response_privacy: ResponsePrivacyService,
        observability: ObservabilityService | None = None,
    ) -> None:
        self._context_reconstruction = context_reconstruction
        self._provider = provider
        self._response_privacy = response_privacy
        self._observability = observability

    def generate(
        self,
        request: RetrievalRequest,
        credential: str,
        query_vector: Sequence[float],
    ) -> GenerationResult:
        try:
            reconstructed = self._context_reconstruction.retrieve_and_reconstruct(
                request,
                credential,
                query_vector,
            )
        except Exception as exc:
            self._record("LLM_GENERATION", "failure", request, error_type=type(exc).__name__)
            raise
        if not reconstructed.chunks:
            self._record("LLM_GENERATION", "not_invoked", request, authorized_count=0)
            return GenerationResult(request.request_id, "I don't know.", "not-invoked")
        try:
            generated = self._provider.generate(
                GenerationRequest(request.request_id, request.user, request.query, reconstructed.chunks)
            )
            generated = replace(generated, citations=tuple(self._citation_for(chunk) for chunk in reconstructed.chunks))
            protected = self._response_privacy.protect(generated, reconstructed.chunks, request.dataset)
        except Exception as exc:
            self._record("LLM_GENERATION", "failure", request, authorized_count=len(reconstructed.chunks), error_type=type(exc).__name__)
            raise
        self._record("LLM_GENERATION", "success", request, authorized_count=len(reconstructed.chunks))
        return protected

    def _record(self, event_type: str, outcome: str, request: RetrievalRequest, *, authorized_count: int | None = None, error_type: str | None = None) -> None:
        if self._observability is not None:
            metadata: dict[str, str | int] = {"request_id": request.request_id, "dataset": request.dataset, "purpose": request.purpose}
            if authorized_count is not None:
                metadata["authorized_count"] = authorized_count
            if error_type:
                metadata["error_type"] = error_type
            self._observability.record(event_type, service="generation", outcome=outcome, actor_id=request.user.user_id, resource_id=request.request_id, metadata=metadata)

    @staticmethod
    def _citation_for(chunk: DocumentChunk) -> ContextCitation:
        return ContextCitation(
            dataset=chunk.dataset,
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            version=chunk.version,
        )
