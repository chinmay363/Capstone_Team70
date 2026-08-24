"""Generation orchestration that cannot bypass context authorization."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from hp_rag.domain.models import ContextCitation, DocumentChunk, GenerationRequest, GenerationResult, RetrievalRequest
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
    ) -> None:
        self._context_reconstruction = context_reconstruction
        self._provider = provider
        self._response_privacy = response_privacy

    def generate(
        self,
        request: RetrievalRequest,
        credential: str,
        query_vector: Sequence[float],
    ) -> GenerationResult:
        reconstructed = self._context_reconstruction.retrieve_and_reconstruct(
            request,
            credential,
            query_vector,
        )
        if not reconstructed.chunks:
            return GenerationResult(request.request_id, "I don't know.", "not-invoked")
        generated = self._provider.generate(
            GenerationRequest(request.request_id, request.user, request.query, reconstructed.chunks)
        )
        generated = replace(generated, citations=tuple(self._citation_for(chunk) for chunk in reconstructed.chunks))
        return self._response_privacy.protect(generated, reconstructed.chunks, request.dataset)

    @staticmethod
    def _citation_for(chunk: DocumentChunk) -> ContextCitation:
        return ContextCitation(
            dataset=chunk.dataset,
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            version=chunk.version,
        )
