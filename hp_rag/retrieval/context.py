"""Chunk-level authorization and minimal context reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from hp_rag.domain.models import DocumentChunk, RetrievalRequest
from hp_rag.encryption import EncryptedChunkStorageService
from hp_rag.exceptions import AuthenticationError, AuthorizationDeniedError, ResourceNotFoundError
from hp_rag.identity import IAMService
from hp_rag.policy import PolicyEnforcementPoint, PolicyRepository
from hp_rag.retrieval.service import ProtectedRetrieval, SecureRetrievalService


@dataclass(frozen=True, slots=True)
class ContextReconstructionResult:
    """Plaintext context that passed per-chunk PEP and KMA enforcement."""

    request_id: str
    authorized_chunk_ids: tuple[str, ...]
    chunks: tuple[DocumentChunk, ...]


class ContextReconstructionService:
    """Connect authenticated retrieval candidates to authorized plaintext context.

    Candidate selection is deliberately non-authoritative. Every candidate is
    resolved from encrypted metadata, evaluated by PIP/PDP/PEP, granted by the
    PEP, and only then decrypted through the KMA-backed storage service.
    """

    def __init__(
        self,
        iam: IAMService,
        retrieval: SecureRetrievalService,
        pep: PolicyEnforcementPoint,
        storage: EncryptedChunkStorageService,
        policies: PolicyRepository,
    ) -> None:
        self._iam = iam
        self._retrieval = retrieval
        self._pep = pep
        self._storage = storage
        self._policies = policies

    def retrieve_and_reconstruct(
        self,
        request: RetrievalRequest,
        credential: str,
        query_vector: Sequence[float],
    ) -> ContextReconstructionResult:
        """Run protected retrieval before reconstructing minimal authorized context."""
        authenticated_request = self._authenticated_request(request, credential)
        retrieval = self._retrieval.retrieve(authenticated_request, query_vector)
        return self._reconstruct_authenticated(authenticated_request, retrieval)

    def reconstruct(
        self,
        request: RetrievalRequest,
        credential: str,
        retrieval: ProtectedRetrieval,
    ) -> ContextReconstructionResult:
        """Reconstruct context from a previously completed protected retrieval."""
        authenticated_request = self._authenticated_request(request, credential)
        self._validate_retrieval_binding(authenticated_request, retrieval)
        return self._reconstruct_authenticated(authenticated_request, retrieval)

    def _reconstruct_authenticated(
        self,
        request: RetrievalRequest,
        retrieval: ProtectedRetrieval,
    ) -> ContextReconstructionResult:
        chunks: list[DocumentChunk] = []
        seen_chunk_ids: set[str] = set()
        request_attributes = {"dataset": request.dataset, "purpose": request.purpose}
        for candidate in retrieval.refined_candidates:
            if candidate.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(candidate.chunk_id)
            try:
                resource = self._storage.authorization_resource(candidate.chunk_id)
            except ResourceNotFoundError:
                continue
            if not resource.access_policy_id:
                continue
            policy = self._policies.get(resource.access_policy_id)
            if policy is None:
                continue
            try:
                authorization = self._pep.authorize(request.user, resource, request_attributes, policy)
            except AuthorizationDeniedError:
                continue
            chunks.append(self._storage.decrypt_authorized(candidate.chunk_id, authorization))
        return ContextReconstructionResult(
            request_id=request.request_id,
            authorized_chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
            chunks=tuple(chunks),
        )

    def _authenticated_request(self, request: RetrievalRequest, credential: str) -> RetrievalRequest:
        authenticated = self._iam.authenticate(credential)
        if request.user != authenticated:
            raise AuthenticationError("Retrieval request identity does not match the authenticated credential.")
        return replace(request, user=authenticated)

    @staticmethod
    def _validate_retrieval_binding(request: RetrievalRequest, retrieval: ProtectedRetrieval) -> None:
        protected = retrieval.protected_query
        if (
            protected.request_id != request.request_id
            or protected.subject_id != request.user.user_id
            or protected.dataset != request.dataset
            or protected.purpose != request.purpose
            or protected.top_k != request.top_k
        ):
            raise AuthorizationDeniedError("Protected retrieval does not match the authenticated request.")
