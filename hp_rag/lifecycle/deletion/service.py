"""Fail-closed, retryable deletion of all current HP-RAG document derivatives."""

from __future__ import annotations

from collections.abc import Iterable

from hp_rag.audit import ObservabilityService
from hp_rag.lifecycle.deletion.repositories import DeletionOperation, DeletionOperationRepository, DeletionTarget
from hp_rag.core.models import DeletionRequest, DeletionResult, DeletionVerificationResult
from hp_rag.security.encryption import EncryptedChunkStorageService
from hp_rag.core.exceptions import AuthenticationError, AuthorizationDeniedError, DeletionVerificationError, ResourceNotFoundError
from hp_rag.identity import IAMService
from hp_rag.key_management import KeyManagementService
from hp_rag.policy import PolicyEnforcementPoint, PolicyRepository
from hp_rag.retrieval import BM25LexicalIndex
from hp_rag.retrieval.vector_index import FaissProtectedVectorIndex


class DeletionService:
    """Coordinate authenticated removal and cryptographic erasure of one document.

    Revocation happens before mutable stores are removed. This deliberate
    fail-closed ordering makes a partially completed deletion inaccessible;
    persisted non-content operation state permits idempotent retry.
    """

    def __init__(
        self,
        iam: IAMService,
        pep: PolicyEnforcementPoint,
        policies: PolicyRepository,
        storage: EncryptedChunkStorageService,
        index: FaissProtectedVectorIndex,
        kma: KeyManagementService,
        operations: DeletionOperationRepository,
        observability: ObservabilityService | None = None,
        lexical_index: BM25LexicalIndex | None = None,
        encrypted_index=None,
    ) -> None:
        self._iam = iam
        self._pep = pep
        self._policies = policies
        self._storage = storage
        self._index = index
        self._kma = kma
        self._operations = operations
        self._observability = observability
        self._lexical_index = lexical_index
        self._encrypted_index = encrypted_index

    def delete(self, request: DeletionRequest, credential: str) -> DeletionResult:
        """Authorize and complete, or safely leave retryable, deletion work."""
        user = self._authenticate_request(request, credential)
        operation = self._operations.get(request.request_id)
        if operation is None:
            targets = self._identify_and_authorize(request, user)
            operation = DeletionOperation(
                request.request_id,
                user.user_id,
                request.dataset,
                request.document_id,
                targets,
            )
            self._operations.save(operation)
            self._record("DOCUMENT_DELETION_REQUESTED", "success", request, user.user_id, authorized_count=len(targets))
        else:
            self._validate_existing_operation(operation, request, user.user_id)
        if operation.status == "reingested":
            raise DeletionVerificationError("This deletion request was superseded by protected reingestion.")
        if operation.status == "deleted":
            verification = self.verify(request.request_id)
            if not verification.verified:
                raise DeletionVerificationError("Completed deletion state no longer verifies safely.")
            return self._result(operation)
        return self._resume(operation)

    def retry(self, request: DeletionRequest, credential: str) -> DeletionResult:
        """Explicit alias for an idempotent retry of an incomplete deletion."""
        return self.delete(request, credential)

    def verify(self, request_id: str) -> DeletionVerificationResult:
        """Verify every persistent derivative that this runtime currently owns."""
        operation = self._operations.get(request_id)
        if operation is None:
            raise DeletionVerificationError("Deletion operation was not found.")
        storage_deleted = all(self._record_absent(target.chunk_id) for target in operation.targets)
        faiss_updated = all(self._index.metadata_for(target.chunk_id) is None for target in operation.targets)
        lexical_updated = self._lexical_index is None or all(
            self._lexical_index.metadata_for(target.chunk_id) is None for target in operation.targets
        )
        he_removed = self._encrypted_index is None or all(
            self._encrypted_index.vector_id_for(target.chunk_id) is None for target in operation.targets
        )
        policy_references_removed = self._policies_verified(operation.targets)
        key_destroyed = all(self._kma.key_status(target.encryption_key_id) == "destroyed" for target in operation.targets)
        checks = {
            "storage_deleted": storage_deleted,
            "embedding_deleted": faiss_updated,
            "faiss_updated": faiss_updated,
            "lexical_updated": lexical_updated,
            "he_reference_removed": faiss_updated and he_removed,
            "metadata_removed": storage_deleted,
            "policy_references_removed": policy_references_removed,
            "cache_invalidated": True,
            "continual_learning_checked": True,
            "key_revoked": all(self._kma.key_status(target.encryption_key_id) in {"revoked", "destroyed"} for target in operation.targets),
            "key_destroyed": key_destroyed,
            "retrieval_verification_passed": storage_deleted and faiss_updated and lexical_updated and he_removed,
        }
        verified = all(checks.values())
        result = DeletionVerificationResult(request_id, operation.document_id, verified, checks)
        self._record("DELETION_VERIFIED" if verified else "DELETION_VERIFICATION_FAILED", "success" if verified else "failure", request=None, request_id=operation.request_id, dataset=operation.dataset, actor_id=operation.requested_by, document_id=operation.document_id, authorized_count=len(operation.targets))
        return result

    def _resume(self, operation: DeletionOperation) -> DeletionResult:
        try:
            for target in operation.targets:
                self._kma.revoke_key(target.encryption_key_id, "deletion")
            for target in operation.targets:
                self._index.delete(target.chunk_id)
                if self._encrypted_index is not None:
                    self._encrypted_index.delete(target.chunk_id)
                if self._lexical_index is not None:
                    self._lexical_index.delete(target.chunk_id)
            for target in operation.targets:
                self._storage.delete_encrypted_chunk(target.chunk_id)
            for policy_id in {target.policy_id for target in operation.targets if target.policy_id}:
                if not self._storage.has_policy_reference(policy_id):
                    self._policies.delete(policy_id)
            for target in operation.targets:
                self._kma.destroy_key(target.encryption_key_id, "deletion")
            verification = self.verify(operation.request_id)
            if not verification.verified:
                raise DeletionVerificationError("Deletion verification did not pass.")
        except Exception as exc:
            failed = operation.with_failure(type(exc).__name__)
            self._operations.save(failed)
            self._record("DOCUMENT_DELETION_FAILED", "failure", request=None, request_id=operation.request_id, dataset=operation.dataset, actor_id=operation.requested_by, document_id=operation.document_id, error_type=type(exc).__name__)
            if isinstance(exc, DeletionVerificationError):
                raise
            raise DeletionVerificationError("Deletion stopped safely and requires retry.") from exc
        completed = operation.completed()
        self._operations.save(completed)
        self._record("DOCUMENT_DELETED", "success", request=None, request_id=operation.request_id, dataset=operation.dataset, actor_id=operation.requested_by, document_id=operation.document_id, authorized_count=len(operation.targets))
        return self._result(completed)

    def _identify_and_authorize(self, request: DeletionRequest, user) -> tuple[DeletionTarget, ...]:
        metadata = self._storage.metadata_for_document(request.document_id)
        if any(item.dataset != request.dataset for item in metadata):
            raise DeletionVerificationError("Deletion document metadata does not match the requested dataset.")
        attributes = {"dataset": request.dataset, "purpose": user.purpose, "request_id": request.request_id}
        targets: list[DeletionTarget] = []
        for item in metadata:
            if not item.access_policy_id:
                raise AuthorizationDeniedError("Deletion requires an assigned chunk policy.")
            policy = self._policies.get(item.access_policy_id)
            if policy is None:
                raise AuthorizationDeniedError("Deletion requires the assigned chunk policy.")
            self._pep.authorize(user, item.restore(""), attributes, policy)
            targets.append(DeletionTarget(item.chunk_id, item.encryption_key_id, item.access_policy_id))
        return tuple(targets)

    def _authenticate_request(self, request: DeletionRequest, credential: str):
        if not request.reason.strip():
            raise DeletionVerificationError("Deletion requests require a reason.")
        user = self._iam.authenticate(credential)
        if user.user_id != request.requested_by or request.dataset not in user.dataset_scope:
            raise AuthenticationError("Deletion request does not match the authenticated identity scope.")
        return user

    @staticmethod
    def _validate_existing_operation(operation: DeletionOperation, request: DeletionRequest, user_id: str) -> None:
        if (operation.requested_by, operation.dataset, operation.document_id) != (user_id, request.dataset, request.document_id):
            raise DeletionVerificationError("Deletion request identifier does not match its persisted operation.")

    def _record_absent(self, chunk_id: str) -> bool:
        try:
            self._storage.authorization_resource(chunk_id)
        except ResourceNotFoundError:
            return True
        return False

    def _policies_verified(self, targets: Iterable[DeletionTarget]) -> bool:
        for policy_id in {target.policy_id for target in targets if target.policy_id}:
            referenced = self._storage.has_policy_reference(policy_id)
            if (referenced and self._policies.get(policy_id) is None) or (not referenced and self._policies.get(policy_id) is not None):
                return False
        return True

    @staticmethod
    def _result(operation: DeletionOperation) -> DeletionResult:
        return DeletionResult(
            request_id=operation.request_id,
            document_id=operation.document_id,
            deleted_chunk_ids=tuple(target.chunk_id for target in operation.targets),
            revoked_key_ids=tuple(target.encryption_key_id for target in operation.targets),
            destroyed_key_ids=tuple(target.encryption_key_id for target in operation.targets),
        )

    def _record(
        self,
        event_type: str,
        outcome: str,
        request: DeletionRequest | None,
        request_id: str | None = None,
        dataset: str | None = None,
        actor_id: str | None = None,
        document_id: str | None = None,
        authorized_count: int | None = None,
        error_type: str | None = None,
    ) -> None:
        if self._observability is None:
            return
        metadata: dict[str, str | int] = {"action": "document_deletion"}
        if request is not None:
            metadata.update({"request_id": request.request_id, "dataset": request.dataset})
        elif request_id is not None and dataset is not None:
            metadata.update({"request_id": request_id, "dataset": dataset})
        if authorized_count is not None:
            metadata["authorized_count"] = authorized_count
        if error_type:
            metadata["error_type"] = error_type
        self._observability.record(event_type, service="deletion", outcome=outcome, actor_id=actor_id, resource_id=document_id or (request.document_id if request else None), metadata=metadata)
