"""Phase 17 deletion, cryptographic erasure, and recovery security tests."""

from __future__ import annotations

from datetime import timedelta

import pytest

from hp_rag.audit import AuditIntegrityService, AuditService, InMemoryAuditRepository, MonitoringService, ObservabilityService
from hp_rag.deletion import DeletionService, FileDeletionOperationRepository, InMemoryDeletionOperationRepository
from hp_rag.domain.models import (
    CandidateChunk,
    ClearanceLevel,
    DecisionEffect,
    DeletionRequest,
    DocumentChunk,
    Embedding,
    Policy,
    PolicyDecision,
    PrivacyOperation,
    PrivacyBudget,
    RetrievalRequest,
    Role,
    User,
    VectorMetadata,
)
from hp_rag.encryption import EncryptedChunkStorageService, InMemoryEncryptedChunkRepository
from hp_rag.encryption import MinioEncryptedChunkRepository
from hp_rag.exceptions import AuthorizationDeniedError, DeletionVerificationError, EncryptionError, KeyUnavailableError, ResourceNotFoundError
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer, InMemoryPolicyRepository, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import OutputPrivacyConfiguration, PrivacyBudgetManager, ProtectedEmbeddingAttestor
from hp_rag.query_protection import ProtectedQuery
from hp_rag.retrieval import ContextReconstructionService, ProtectedRetrieval
from hp_rag.vector_index import FaissProtectedVectorIndex
from hp_rag.generation import GenerationService, ResponsePrivacyService


PLAINTEXT = "PHASE17_PRIVATE_EMAIL_BODY_709"


class FailOnceDeleteRepository(InMemoryEncryptedChunkRepository):
    def __init__(self) -> None:
        super().__init__()
        self._fail_once = True

    def delete(self, chunk_id: str) -> bool:
        if self._fail_once:
            self._fail_once = False
            raise EncryptionError("simulated storage failure")
        return super().delete(chunk_id)


class _MissingMinioObject(Exception):
    code = "NoSuchKey"


class _MinioResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def close(self) -> None:
        return None

    def release_conn(self) -> None:
        return None


class InMemoryMinio:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def stat_object(self, bucket: str, name: str):
        if name not in self.objects:
            raise _MissingMinioObject()
        return object()

    def put_object(self, bucket: str, name: str, data, length: int, **kwargs) -> None:
        self.objects[name] = data.read(length)

    def get_object(self, bucket: str, name: str) -> _MinioResponse:
        if name not in self.objects:
            raise _MissingMinioObject()
        return _MinioResponse(self.objects[name])

    def remove_object(self, bucket: str, name: str) -> None:
        self.objects.pop(name, None)

    def list_objects(self, bucket: str, prefix: str, recursive: bool):
        return tuple(type("Object", (), {"object_name": name})() for name in self.objects if name.startswith(prefix))


class StaticDeletedCandidateRetrieval:
    def __init__(self, request_data: RetrievalRequest, chunk_id: str) -> None:
        query = ProtectedQuery(
            request_data.request_id,
            request_data.user.user_id,
            request_data.dataset,
            request_data.purpose,
            request_data.top_k,
            "opaque-deletion-query",
            None,
        )
        candidate = CandidateChunk(chunk_id, 1.0, "vector:delete")
        self._result = ProtectedRetrieval(query, (candidate,), (candidate,))

    def retrieve(self, request_data: RetrievalRequest, query_vector) -> ProtectedRetrieval:
        return self._result


class NeverCalledProvider:
    def generate(self, request_data):
        raise AssertionError("Deleted context must not be sent to generation.")


def identity(role: str = "researcher") -> User:
    return User("delete-user", Role(role), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")


def chunk() -> DocumentChunk:
    return DocumentChunk(
        "enron",
        "doc-delete",
        "chunk:delete:0",
        0,
        PLAINTEXT,
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"researcher"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
        access_policy_id="policy:delete:0",
        version=2,
    )


def make_services(tmp_path, repository: InMemoryEncryptedChunkRepository | None = None, file_operations: bool = False):
    audit_repository = InMemoryAuditRepository()
    observability = ObservabilityService(
        AuditService(AuditIntegrityService(audit_repository), b"p" * 32),
        MonitoringService(),
    )
    user = identity()
    grants = AuthorizationGrantIssuer(b"a" * 32)
    iam = IAMService(
        InMemoryUserRepository((user,)),
        HMACTokenCodec(b"i" * 32, "deletion-test", timedelta(minutes=5)),
        observability,
    )
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants, observability)
    key_repository = InMemoryProtectedKeyRepository()
    kma = KeyManagementService(LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"), key_repository, grants, observability)
    encrypted_repository = repository or InMemoryEncryptedChunkRepository()
    storage = EncryptedChunkStorageService(kma, encrypted_repository, observability=observability)
    resource = chunk()
    assigned_policy = Policy(resource.access_policy_id or "", "delete policy", ())
    policies = InMemoryPolicyRepository((assigned_policy,))
    grant = pep.authorize(user, resource, {"dataset": "enron", "purpose": "research", "request_id": "index-delete"}, assigned_policy)
    record = storage.encrypt_and_store(resource, grant)
    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    index = FaissProtectedVectorIndex(2, attestor)
    operation = PrivacyOperation("dp:delete", "opendp_vector_laplace", 1.0, 0.0)
    embedding = Embedding(VectorMetadata("vector:delete", resource.chunk_id, "model", 2, dataset="enron", privacy_operation_id=operation.operation_id), (1.0, 0.0))
    index.insert(resource, attestor.attest(embedding, operation))
    operations = FileDeletionOperationRepository(tmp_path / "deletion" / "operations.json") if file_operations else InMemoryDeletionOperationRepository()
    deletion = DeletionService(iam, pep, policies, storage, index, kma, operations, observability)
    request = DeletionRequest("delete-request", user.user_id, "enron", resource.document_id, "subject request")
    credential = iam.issue_token(user.user_id).access_token
    return deletion, request, credential, storage, index, kma, policies, audit_repository, record, operations


def test_deletion_removes_storage_policy_dp_faiss_and_key_material(tmp_path) -> None:
    deletion, request, credential, storage, index, kma, policies, audit_repository, record, _ = make_services(tmp_path)

    result = deletion.delete(request, credential)
    verification = deletion.verify(request.request_id)

    assert result.deleted_chunk_ids == ("chunk:delete:0",)
    assert result.revoked_key_ids == (record.metadata.encryption_key_id,)
    assert result.destroyed_key_ids == (record.metadata.encryption_key_id,)
    assert verification.verified
    assert all(verification.checks.values())
    assert index.search((1.0, 0.0), 1) == ()
    assert index.metadata_for(record.metadata.chunk_id) is None
    assert policies.get("policy:delete:0") is None
    assert kma.key_status(record.metadata.encryption_key_id) == "destroyed"
    with pytest.raises(ResourceNotFoundError):
        storage.authorization_resource(record.metadata.chunk_id)
    with pytest.raises(ResourceNotFoundError):
        storage.decrypt_authorized(record.metadata.chunk_id, object())  # type: ignore[arg-type]
    events = tuple(audit_repository.iter_events())
    assert {"DOCUMENT_DELETION_REQUESTED", "DOCUMENT_DELETED", "DELETION_VERIFIED", "KEY_REVOCATION", "KEY_DESTRUCTION"}.issubset({event.event_type for event in events})
    assert PLAINTEXT not in repr(events)
    assert "subject request" not in repr(events)


def test_deleted_chunk_cannot_reenter_context_or_generation_candidate_paths(tmp_path) -> None:
    deletion, request, credential, storage, index, _, policies, _, record, _ = make_services(tmp_path)
    deletion.delete(request, credential)

    assert index.search((1.0, 0.0), 5) == ()
    with pytest.raises(ResourceNotFoundError):
        storage.decrypt(record.metadata.chunk_id, object())  # type: ignore[arg-type]
    retrieval_request = RetrievalRequest("deleted-retrieval", identity(), "private email", "enron", "research", 1)
    context = ContextReconstructionService(
        deletion._iam,  # type: ignore[attr-defined]
        StaticDeletedCandidateRetrieval(retrieval_request, record.metadata.chunk_id),
        deletion._pep,  # type: ignore[attr-defined]
        storage,
        policies,
    )
    result = context.retrieve_and_reconstruct(retrieval_request, credential, (1.0, 0.0))
    assert result.chunks == ()
    generator = GenerationService(
        context,
        NeverCalledProvider(),  # type: ignore[arg-type]
        ResponsePrivacyService(
            object(),  # type: ignore[arg-type]
            PrivacyBudgetManager((PrivacyBudget("output:enron", "output", 1.0, delta_limit=0.0),)),
            OutputPrivacyConfiguration(1.0, 1, 100),
        ),
    )
    generated = generator.generate(retrieval_request, credential, (1.0, 0.0))
    assert generated.response == "I don't know."


def test_repeated_deletion_is_idempotent_and_returns_same_noncontent_result(tmp_path) -> None:
    deletion, request, credential, _, _, _, _, _, _, _ = make_services(tmp_path)

    first = deletion.delete(request, credential)
    second = deletion.retry(request, credential)

    assert first.deleted_chunk_ids == second.deleted_chunk_ids
    assert first.destroyed_key_ids == second.destroyed_key_ids
    assert deletion.verify(request.request_id).verified


def test_minio_encrypted_repository_exposes_noncontent_lifecycle_metadata_and_deletes_record(tmp_path) -> None:
    _, _, _, _, _, _, _, _, record, _ = make_services(tmp_path)
    client = InMemoryMinio()
    repository = MinioEncryptedChunkRepository(client, "test-bucket", "protected")
    repository.create(record)

    assert repository.iter_metadata() == (record.metadata,)
    assert PLAINTEXT not in repr(client.objects)
    assert repository.delete(record.metadata.chunk_id)
    assert not repository.delete(record.metadata.chunk_id)
    assert repository.iter_metadata() == ()


def test_partial_storage_failure_revokes_access_then_persists_retryable_recovery(tmp_path) -> None:
    repository = FailOnceDeleteRepository()
    deletion, request, credential, storage, _, kma, _, audit_repository, record, operations = make_services(
        tmp_path,
        repository,
        file_operations=True,
    )

    with pytest.raises(DeletionVerificationError):
        deletion.delete(request, credential)

    assert operations.get(request.request_id) is not None
    assert operations.get(request.request_id).status == "deleting"  # type: ignore[union-attr]
    assert kma.key_status(record.metadata.encryption_key_id) == "revoked"
    with pytest.raises(KeyUnavailableError):
        storage.decrypt(record.metadata.chunk_id, object())  # type: ignore[arg-type]
    retrieval_request = RetrievalRequest("partial-delete-retrieval", identity(), "private email", "enron", "research", 1)
    context = ContextReconstructionService(
        deletion._iam,  # type: ignore[attr-defined]
        StaticDeletedCandidateRetrieval(retrieval_request, record.metadata.chunk_id),
        deletion._pep,  # type: ignore[attr-defined]
        storage,
        deletion._policies,  # type: ignore[attr-defined]
        deletion_operations=operations,
    )
    assert context.retrieve_and_reconstruct(retrieval_request, credential, (1.0, 0.0)).chunks == ()
    assert "DOCUMENT_DELETION_FAILED" in {event.event_type for event in audit_repository.iter_events()}
    assert PLAINTEXT not in repr(tuple(audit_repository.iter_events()))
    assert "subject request" not in (tmp_path / "deletion" / "operations.json").read_text(encoding="utf-8")

    recovered = deletion.retry(request, credential)
    assert recovered.deleted_chunk_ids == (record.metadata.chunk_id,)
    assert deletion.verify(request.request_id).verified


def test_deletion_denial_leaves_all_derivatives_intact(tmp_path) -> None:
    deletion, request, credential, storage, index, _, policies, _, record, _ = make_services(tmp_path)
    denied_request = DeletionRequest(request.request_id, request.requested_by, "enron", request.document_id, "subject request")
    policy = policies.get("policy:delete:0")
    assert policy is not None
    policies.delete(policy.policy_id)

    with pytest.raises(AuthorizationDeniedError):
        deletion.delete(denied_request, credential)

    assert index.metadata_for(record.metadata.chunk_id) is not None
    assert storage.authorization_resource(record.metadata.chunk_id).chunk_id == record.metadata.chunk_id
