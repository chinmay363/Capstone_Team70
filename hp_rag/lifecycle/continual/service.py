"""Fail-closed additions and superseding updates through the protected pipeline."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, replace

from hp_rag.audit import ObservabilityService
from hp_rag.lifecycle.continual.repositories import (
    ContinualOperation, ContinualOperationRepository, ContinualTarget,
    DocumentVersionRepository, DocumentVersionState,
)
from hp_rag.lifecycle.deletion import DeletionOperationRepository
from hp_rag.core.models import Document
from hp_rag.retrieval.dense import EmbeddingService
from hp_rag.security.encryption import EncryptedChunkStorageService
from hp_rag.core.exceptions import AuthenticationError, ConfigurationError, PolicyEvaluationError, ResourceNotFoundError
from hp_rag.identity import IAMService
from hp_rag.ingestion import DocumentIngestionService
from hp_rag.key_management import KeyManagementService
from hp_rag.policy import PolicyEnforcementPoint, PolicyRepository
from hp_rag.privacy import EmbeddingPrivacyService
from hp_rag.retrieval import BM25LexicalIndex
from hp_rag.retrieval.vector_index import FaissProtectedVectorIndex


@dataclass(frozen=True, slots=True)
class ContinualLearningResult:
    request_id: str
    document_id: str
    version: int
    chunk_ids: tuple[str, ...]
    status: str


class ContinualLearningService:
    """Evolve the protected corpus/index; it never performs LLM fine-tuning.

    The version gate is set to ``updating`` before any mutable operation.  It
    remains closed until every new chunk has been classified, authorized,
    encrypted, DP-protected, and indexed *and* all predecessor derivatives
    have been cryptographically erased.  A failed operation is therefore
    retryable but not retrievable.
    """

    def __init__(
        self,
        iam: IAMService,
        ingestion: DocumentIngestionService,
        pep: PolicyEnforcementPoint,
        policies: PolicyRepository,
        storage: EncryptedChunkStorageService,
        embeddings: EmbeddingService,
        privacy: EmbeddingPrivacyService,
        index: FaissProtectedVectorIndex,
        kma: KeyManagementService,
        versions: DocumentVersionRepository,
        operations: ContinualOperationRepository,
        deletion_operations: DeletionOperationRepository | None = None,
        observability: ObservabilityService | None = None,
        request_binding_key: bytes | None = None,
        lexical_index: BM25LexicalIndex | None = None,
        encrypted_index=None,
        he_track_privacy=None,
    ) -> None:
        self._iam = iam
        self._ingestion = ingestion
        self._pep = pep
        self._policies = policies
        self._storage = storage
        self._embeddings = embeddings
        self._privacy = privacy
        self._index = index
        self._kma = kma
        self._versions = versions
        self._operations = operations
        self._deletion_operations = deletion_operations
        self._observability = observability
        self._lexical_index = lexical_index
        self._encrypted_index = encrypted_index
        self._he_track_privacy = he_track_privacy
        if request_binding_key is None or len(request_binding_key) < 32:
            raise ConfigurationError("Continual-learning request binding key must contain at least 32 bytes.")
        self._request_binding_key = request_binding_key

    def ingest(self, request_id: str, document: Document, requested_by: str, credential: str) -> ContinualLearningResult:
        """Add a document or atomically supersede its currently active version."""
        self._validate_request(request_id, document, requested_by)
        user = self._iam.authenticate(credential)
        if user.user_id != requested_by or document.dataset not in user.dataset_scope:
            raise AuthenticationError("Continual-learning request does not match the authenticated identity scope.")
        if self._operations.get(request_id) is None:
            # Validate attributes and the uploader's own access before any
            # state is written, so a rejected upload cannot leave the document
            # stuck in an incomplete "updating" state.
            self._preflight(document, user, request_id)
        operation = self._operation_for(request_id, document, user.user_id)
        if operation.status == "active":
            return self._result(operation)
        try:
            prepared = self._ingestion.prepare_document(document)
            self._persist_policies(prepared.policies)
            operation = self._stage_encrypted_records(operation, prepared.chunks, user)
            self._stage_protected_embeddings(prepared.chunks)
            self._stage_lexical_index(prepared.chunks)
            self._erase_predecessors(operation)
            self._activate(operation)
        except Exception as exc:
            failed = self._operations.get(request_id) or operation
            failed = failed.failed(type(exc).__name__)
            self._operations.save(failed)
            self._record("CONTINUAL_LEARNING_FAILED", "failure", failed, error_type=type(exc).__name__)
            raise
        completed = operation.completed()
        self._operations.save(completed)
        self._record("CONTINUAL_LEARNING_COMPLETED", "success", completed, authorized_count=len(completed.targets))
        return self._result(completed)

    def retry(self, request_id: str, document: Document, requested_by: str, credential: str) -> ContinualLearningResult:
        """Explicit idempotent alias; the request ID binds the recovery work."""
        return self.ingest(request_id, document, requested_by, credential)

    def _preflight(self, document: Document, user, request_id: str) -> None:
        try:
            prepared = self._ingestion.prepare_document(document)
        except PolicyEvaluationError as exc:
            raise ConfigurationError(f"Upload rejected: {exc}") from exc
        policies = {policy.policy_id: policy for policy in prepared.policies}
        attributes = {"dataset": document.dataset, "purpose": user.purpose, "request_id": request_id}
        for chunk in prepared.chunks:
            decision = self._pep.decide(user, chunk, attributes, policies.get(chunk.access_policy_id or ""))
            if not decision.is_allowed:
                raise ConfigurationError(
                    "Upload rejected: you would not be allowed to read this document yourself ("
                    + decision.reason.rstrip(".") + "). Check its roles, departments, clearance and labels."
                )

    def _operation_for(self, request_id: str, document: Document, user_id: str) -> ContinualOperation:
        existing = self._operations.get(request_id)
        document_binding = self._document_binding(document)
        if existing is not None:
            if (existing.requested_by, existing.dataset, existing.document_id, existing.version) != (
                user_id, document.dataset, document.document_id, document.version,
            ):
                raise ConfigurationError("Continual-learning request identifier does not match its recovery state.")
            if not hmac.compare_digest(existing.document_binding, document_binding):
                raise ConfigurationError("Continual-learning retry document does not match its protected recovery state.")
            return existing
        state = self._versions.get(document.dataset, document.document_id)
        if state is not None and state.status == "updating":
            raise ConfigurationError("Another protected update is still incomplete for this document.")
        if state is not None and state.active_version is not None and document.version <= state.active_version:
            raise ConfigurationError("A document update must use a strictly newer version.")
        previous = tuple(
            ContinualTarget(item.chunk_id, item.encryption_key_id, item.access_policy_id)
            for item in self._storage.metadata_for_document(document.document_id)
            if item.dataset == document.dataset and item.version < document.version
        )
        operation = ContinualOperation(request_id, user_id, document.dataset, document.document_id, document.version, document_binding, previous_targets=previous)
        self._versions.save(DocumentVersionState(
            document.dataset, document.document_id,
            active_version=(state.active_version if state is not None else None),
            pending_version=document.version, request_id=request_id, status="updating",
        ))
        self._operations.save(operation)
        self._record("CONTINUAL_LEARNING_STARTED", "success", operation)
        return operation

    def _persist_policies(self, policies) -> None:
        for policy in policies:
            current = self._policies.get(policy.policy_id)
            if current is None:
                self._policies.create(policy)
            elif current != policy:
                raise ConfigurationError("Existing assigned policy differs from the protected update policy.")

    def _stage_encrypted_records(self, operation: ContinualOperation, chunks, user) -> ContinualOperation:
        attributes = {"dataset": operation.dataset, "purpose": user.purpose, "request_id": operation.request_id}
        for chunk in chunks:
            if not chunk.access_policy_id:
                raise ConfigurationError("Continual learning requires chunk policy assignment.")
            policy = self._policies.get(chunk.access_policy_id)
            if policy is None:
                raise ConfigurationError("Continual learning requires persisted assigned policies.")
            authorization = self._pep.authorize(user, chunk, attributes, policy)
            try:
                resource = self._storage.authorization_resource(chunk.chunk_id)
            except ResourceNotFoundError:
                record = self._storage.encrypt_and_store(chunk, authorization)
                target = ContinualTarget(chunk.chunk_id, record.metadata.encryption_key_id, chunk.access_policy_id)
            else:
                if (resource.dataset, resource.document_id, resource.version, resource.access_policy_id) != (
                    chunk.dataset, chunk.document_id, chunk.version, chunk.access_policy_id,
                ):
                    raise ConfigurationError("Existing encrypted record does not match continual-learning update identity.")
                target = ContinualTarget(chunk.chunk_id, resource.encryption_key_id or "", chunk.access_policy_id)
            operation = operation.with_target(target)
            self._operations.save(operation)
        return operation

    def _stage_protected_embeddings(self, chunks) -> None:
        missing = tuple(chunk for chunk in chunks if self._index.metadata_for(chunk.chunk_id) is None)
        if not missing:
            self._stage_encrypted_vectors(chunks)
            return
        batch = self._embeddings.embed_chunks(missing)
        for chunk, embedding in zip(batch.chunks, batch.embeddings, strict=True):
            if chunk.classification is None:
                raise ConfigurationError("DP embedding requires completed chunk classification.")
            protected = self._privacy.protect(embedding, chunk.classification.privacy_level)
            self._index.insert(chunk, protected)
            if self._encrypted_index is not None:
                # Series layering: Embedding -> DP Module -> HE Module ->
                # Encrypted Vector Index. The HE track gets its own, lighter
                # DP release (HP_RAG_DP_HE_EPSILON) so encrypted ranking stays
                # useful, and a leaked CKKS key still exposes only DP vectors.
                # Without HE-track DP configured the exact vector is stored
                # (ablation baseline).
                from hp_rag.retrieval.vector_index.encrypted_index import DP_HE, EXACT
                if self._he_track_privacy is not None:
                    released, _ = self._he_track_privacy.release(f"dp:he:{protected.metadata.vector_id}", embedding.values)
                    self._encrypted_index.insert(chunk.chunk_id, protected.metadata.vector_id, released, source=DP_HE)
                else:
                    self._encrypted_index.insert(chunk.chunk_id, protected.metadata.vector_id, embedding.values, source=EXACT)
        self._stage_encrypted_vectors(chunks)

    def _stage_encrypted_vectors(self, chunks) -> None:
        """Backfill any chunk the encrypted index is missing (legacy DP mirror)."""
        if self._encrypted_index is None:
            return
        from hp_rag.retrieval.vector_index.encrypted_index import synchronize_encrypted_index
        synchronize_encrypted_index(self._index, self._encrypted_index, tuple(chunk.chunk_id for chunk in chunks))

    def _stage_lexical_index(self, chunks) -> None:
        """Build the trusted in-memory lexical branch from transient ingestion text."""
        if self._lexical_index is None:
            return
        for chunk in chunks:
            if self._lexical_index.metadata_for(chunk.chunk_id) is None:
                self._lexical_index.insert(chunk)

    def _erase_predecessors(self, operation: ContinualOperation) -> None:
        """Erase old keys before opening the new version to prevent stale access."""
        for target in operation.previous_targets:
            status = self._kma.key_status(target.encryption_key_id)
            if status == "active":
                self._kma.revoke_key(target.encryption_key_id, "superseded_version")
        for target in operation.previous_targets:
            self._index.delete(target.chunk_id)
            if self._encrypted_index is not None:
                self._encrypted_index.delete(target.chunk_id)
            if self._lexical_index is not None:
                self._lexical_index.delete(target.chunk_id)
            self._storage.delete_encrypted_chunk(target.chunk_id)
        for policy_id in {item.policy_id for item in operation.previous_targets if item.policy_id}:
            if not self._storage.has_policy_reference(policy_id):
                self._policies.delete(policy_id)
        for target in operation.previous_targets:
            if self._kma.key_status(target.encryption_key_id) != "destroyed":
                self._kma.destroy_key(target.encryption_key_id, "superseded_version")

    def _activate(self, operation: ContinualOperation) -> None:
        state = self._versions.get(operation.dataset, operation.document_id)
        if state is None or state.request_id != operation.request_id:
            raise ConfigurationError("Document version state no longer permits safe activation.")
        if state.status == "updating":
            self._versions.save(replace(
                state, active_version=operation.version, pending_version=None,
                status="active", last_error_type=None,
            ))
        elif state.status != "active" or state.active_version != operation.version:
            raise ConfigurationError("Document version state no longer permits safe activation.")
        if self._deletion_operations is not None:
            self._deletion_operations.release_for_reingestion(operation.dataset, operation.document_id)

    @staticmethod
    def _validate_request(request_id: str, document: Document, requested_by: str) -> None:
        if not request_id.strip() or not requested_by.strip() or document.version < 1:
            raise ConfigurationError("Continual-learning requests require identity, request ID, and a positive document version.")

    def _document_binding(self, document: Document) -> str:
        """Opaque request binding; recovery state never stores source values."""
        payload = json.dumps(
            {
                "dataset": document.dataset, "document_id": document.document_id,
                "source_reference": document.source_reference, "content": document.content,
                "metadata": dict(sorted(document.metadata.items())),
                "security_metadata": dict(sorted(document.security_metadata.items())),
                "version": document.version,
            },
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(self._request_binding_key, payload, hashlib.sha256).hexdigest()

    def _record(self, event_type: str, outcome: str, operation: ContinualOperation, *, authorized_count: int | None = None, error_type: str | None = None) -> None:
        if self._observability is None:
            return
        metadata: dict[str, str | int] = {
            "action": "protected_corpus_index_update", "request_id": operation.request_id,
            "dataset": operation.dataset, "version": operation.version,
        }
        if authorized_count is not None:
            metadata["authorized_count"] = authorized_count
        if error_type is not None:
            metadata["error_type"] = error_type
        self._observability.record(event_type, service="continual_learning", outcome=outcome, actor_id=operation.requested_by, resource_id=operation.document_id, metadata=metadata)

    @staticmethod
    def _result(operation: ContinualOperation) -> ContinualLearningResult:
        return ContinualLearningResult(operation.request_id, operation.document_id, operation.version, tuple(item.chunk_id for item in operation.targets), operation.status)
