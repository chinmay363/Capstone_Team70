"""Chunk-level authorization and minimal context reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

from hp_rag.core.models import DocumentChunk, RetrievalRequest, RetrievalScope
from hp_rag.audit import ObservabilityService
from hp_rag.lifecycle.deletion.repositories import DeletionOperationRepository
from hp_rag.lifecycle.continual import DocumentVersionRepository
from hp_rag.security.encryption import EncryptedChunkStorageService
from hp_rag.core.exceptions import AuthenticationError, AuthorizationDeniedError, ResourceNotFoundError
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
        observability: ObservabilityService | None = None,
        deletion_operations: DeletionOperationRepository | None = None,
        versions: DocumentVersionRepository | None = None,
        *,
        chunk_neighbors: Callable[[str], Sequence[str]] | None = None,
        neighbor_top: int = 0,
    ) -> None:
        self._iam = iam
        self._retrieval = retrieval
        self._pep = pep
        self._storage = storage
        self._policies = policies
        self._observability = observability
        self._deletion_operations = deletion_operations
        self._versions = versions
        # Optional context widening: for the top ``neighbor_top`` candidates, also
        # reconstruct the adjacent chunks of the same document (in document order).
        # Each neighbour goes through the same policy check and decryption as a
        # retrieved chunk, so nothing unauthorized is added.
        if neighbor_top < 0:
            raise ValueError("neighbor_top cannot be negative.")
        self._chunk_neighbors = chunk_neighbors
        self._neighbor_top = neighbor_top if chunk_neighbors is not None else 0

    def retrieve_and_reconstruct(
        self,
        request: RetrievalRequest,
        credential: str,
        query_vector: Sequence[float],
    ) -> ContextReconstructionResult:
        """Run protected retrieval before reconstructing minimal authorized context."""
        try:
            authenticated_request = self._authenticated_request(request, credential)
            retrieval = self._retrieval.retrieve(authenticated_request, query_vector)
            return self._reconstruct_authenticated(authenticated_request, retrieval)
        except Exception as exc:
            self._record_failure(request, type(exc).__name__)
            raise

    def reconstruct(
        self,
        request: RetrievalRequest,
        credential: str,
        retrieval: ProtectedRetrieval,
    ) -> ContextReconstructionResult:
        """Reconstruct context from a previously completed protected retrieval."""
        try:
            authenticated_request = self._authenticated_request(request, credential)
            self._validate_retrieval_binding(authenticated_request, retrieval)
            return self._reconstruct_authenticated(authenticated_request, retrieval)
        except Exception as exc:
            self._record_failure(request, type(exc).__name__)
            raise

    def _reconstruct_authenticated(
        self,
        request: RetrievalRequest,
        retrieval: ProtectedRetrieval,
    ) -> ContextReconstructionResult:
        chunks: list[DocumentChunk] = []
        seen_chunk_ids: set[str] = set()
        request_attributes = {"dataset": request.dataset, "purpose": request.purpose, "request_id": request.request_id}
        for chunk_id in self._context_chunk_ids(retrieval):
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            try:
                resource = self._storage.authorization_resource(chunk_id)
            except ResourceNotFoundError:
                self._record_denial(request, chunk_id, "ResourceNotFoundError")
                continue
            if self._deletion_operations is not None and self._deletion_operations.document_is_unavailable(resource.dataset, resource.document_id):
                self._record_denial(request, resource.chunk_id, "DeletionInProgress")
                continue
            if self._versions is not None and not self._versions.is_retrievable(resource.dataset, resource.document_id, resource.version):
                self._record_denial(request, resource.chunk_id, "InactiveDocumentVersion")
                continue
            if not resource.access_policy_id:
                self._record_denial(request, resource.chunk_id, "MissingPolicyAssignment")
                continue
            policy = self._policies.get(resource.access_policy_id)
            if policy is None:
                self._record_denial(request, resource.chunk_id, "MissingPolicy")
                continue
            try:
                authorization = self._pep.authorize(request.user, resource, request_attributes, policy)
            except AuthorizationDeniedError:
                continue
            chunks.append(self._storage.decrypt_authorized(chunk_id, authorization))
        self._record(request, len(chunks), len(retrieval.refined_candidates))
        return ContextReconstructionResult(
            request_id=request.request_id,
            authorized_chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
            chunks=tuple(chunks),
        )

    def _context_chunk_ids(self, retrieval: ProtectedRetrieval) -> list[str]:
        ordered: list[str] = []
        for position, candidate in enumerate(retrieval.refined_candidates):
            if position < self._neighbor_top and self._chunk_neighbors is not None:
                window = list(self._chunk_neighbors(candidate.chunk_id))
                ordered.extend(window if candidate.chunk_id in window else [candidate.chunk_id, *window])
            else:
                ordered.append(candidate.chunk_id)
        return ordered

    def _record(self, request: RetrievalRequest, authorized_count: int, refined_count: int) -> None:
        if self._observability is not None:
            self._observability.record(
                "DOCUMENT_ACCESSED",
                service="context_reconstruction",
                outcome="success",
                actor_id=request.user.user_id,
                resource_id=request.request_id,
                metadata={"request_id": request.request_id, "dataset": request.dataset, "purpose": request.purpose, "authorized_count": authorized_count, "refined_count": refined_count},
            )

    def _record_failure(self, request: RetrievalRequest, error_type: str) -> None:
        if self._observability is not None:
            self._observability.record(
                "CONTEXT_RECONSTRUCTION",
                service="context_reconstruction",
                outcome="failure",
                actor_id=request.user.user_id,
                resource_id=request.request_id,
                metadata={"request_id": request.request_id, "dataset": request.dataset, "purpose": request.purpose, "error_type": error_type},
            )

    def _record_denial(self, request: RetrievalRequest, resource_id: str, error_type: str) -> None:
        if self._observability is not None:
            self._observability.record(
                "AUTHORIZATION_DENIED",
                service="context_reconstruction",
                outcome="denied",
                actor_id=request.user.user_id,
                resource_id=resource_id,
                metadata={"request_id": request.request_id, "dataset": request.dataset, "purpose": request.purpose, "error_type": error_type},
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
            or (
                protected.scope is not None
                and protected.scope != (request.scope or RetrievalScope(dataset=request.dataset))
            )
        ):
            raise AuthorizationDeniedError("Protected retrieval does not match the authenticated request.")
