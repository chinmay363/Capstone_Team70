"""Integration tests for the composed HP-RAG security and retrieval boundaries."""

from __future__ import annotations

import io
from dataclasses import replace

import pytest

from hp_rag.domain.models import (
    ClearanceLevel,
    DecisionEffect,
    DocumentChunk,
    Embedding,
    LifecycleStatus,
    Policy,
    PolicyDecision,
    PolicyRule,
    PrivacyBudget,
    PrivacyLevel,
    RetrievalRequest,
    Role,
    User,
    VectorMetadata,
)
from hp_rag.encryption import EncryptedChunkStorageService, InMemoryEncryptedChunkRepository, MinioEncryptedChunkRepository
from hp_rag.exceptions import AuthorizationDeniedError, ConfigurationError
from hp_rag.he import TenSEALCKKSProvider
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import (
    AdaptiveEmbeddingPrivacyConfiguration,
    EmbeddingPrivacyConfiguration,
    EmbeddingPrivacyService,
    OpenDPEmbeddingPrivacyProvider,
    PrivacyBudgetManager,
    ProtectedEmbeddingAttestor,
)
from hp_rag.query_protection import QueryProtectionService
from hp_rag.retrieval import SecureRetrievalService
from hp_rag.vector_index import FaissProtectedVectorIndex


def user(**changes: object) -> User:
    value = User("usr-1", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    return replace(value, **changes)


def chunk() -> DocumentChunk:
    return DocumentChunk(
        "enron", "doc-1", "doc-1:0", 0, "Sensitive context",
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"researcher"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
        access_policy_id="policy:doc-1:0",
    )


def policy() -> Policy:
    return Policy("policy:doc-1:0", "test", (PolicyRule("request.purpose", "equals", "research"),))


def security_services(tmp_path):
    grants = AuthorizationGrantIssuer(b"a" * 32)
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants)
    kma = KeyManagementService(LocalFileMasterKeyProvider(tmp_path / "master.key"), InMemoryProtectedKeyRepository(), grants)
    return pep, kma, EncryptedChunkStorageService(kma, InMemoryEncryptedChunkRepository())


def request_attributes() -> dict[str, str]:
    return {"dataset": "enron", "purpose": "research"}


def test_authenticated_pep_capability_controls_kma_and_storage(tmp_path) -> None:
    identity = user()
    iam = IAMService(InMemoryUserRepository((identity,)), HMACTokenCodec(b"i" * 32, "issuer", __import__("datetime").timedelta(minutes=5)))
    authenticated = iam.authenticate(iam.issue_token(identity.user_id).access_token)
    pep, kma, storage = security_services(tmp_path)
    resource = chunk()
    authorization = pep.authorize(authenticated, resource, request_attributes(), policy())

    record = storage.encrypt_and_store(resource, authorization)
    assert storage.decrypt(record.metadata.chunk_id, authorization).content == "Sensitive context"
    assert record.ciphertext != b"Sensitive context"
    assert not hasattr(record, "dek")

    with pytest.raises(AuthorizationDeniedError):
        kma.release_key(record.metadata.encryption_key_id, PolicyDecision(DecisionEffect.ALLOW, resource.access_policy_id, "forged"))


@pytest.mark.parametrize(
    "changes,request_data",
    [
        ({"role": Role("viewer")}, request_attributes()),
        ({"department": "legal"}, request_attributes()),
        ({"clearance_level": ClearanceLevel.L1}, request_attributes()),
        ({}, {"dataset": "enron", "purpose": "operations"}),
    ],
)
def test_pep_rejects_wrong_access_context(tmp_path, changes, request_data) -> None:
    pep, _, _ = security_services(tmp_path)
    with pytest.raises(AuthorizationDeniedError):
        pep.authorize(user(**changes), chunk(), request_data, policy())


def privacy_service() -> tuple[EmbeddingPrivacyService, ProtectedEmbeddingAttestor]:
    parameters = EmbeddingPrivacyConfiguration(1.0, 0.0, 1.0, 1.0)
    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    return (
        EmbeddingPrivacyService(
            OpenDPEmbeddingPrivacyProvider(1.0, 1.0),
            PrivacyBudgetManager((PrivacyBudget("embedding:enron", "embedding", 4.0, delta_limit=0.0),)),
            AdaptiveEmbeddingPrivacyConfiguration({level: parameters for level in PrivacyLevel}),
            attestor,
        ),
        attestor,
    )


def test_dp_faiss_and_ckks_retrieval_are_composed() -> None:
    privacy, attestor = privacy_service()
    index = FaissProtectedVectorIndex(2, attestor)
    first = DocumentChunk("enron", "doc-1", "chunk-1", 0, "never indexed")
    second = DocumentChunk("enron", "doc-2", "chunk-2", 0, "never indexed")
    first_embedding = Embedding(VectorMetadata("v1", "chunk-1", "model", 2, dataset="enron"), (0.1, 0.0))
    second_embedding = Embedding(VectorMetadata("v2", "chunk-2", "model", 2, dataset="enron"), (0.9, 0.0))
    index.insert(first, privacy.protect(first_embedding, PrivacyLevel.LOW))
    index.insert(second, privacy.protect(second_embedding, PrivacyLevel.LOW))

    retrieval = SecureRetrievalService(QueryProtectionService(b"q" * 32), index, TenSEALCKKSProvider(2))
    result = retrieval.retrieve(RetrievalRequest("r1", user(), "private salary", "enron", "research", 2), (1.0, 0.0))

    assert result.ann_candidates
    assert result.refined_candidates
    assert {item.chunk_id for item in result.refined_candidates} == {item.chunk_id for item in result.ann_candidates}
    assert "private salary" not in repr(result.protected_query)
    assert not hasattr(index, "_context")
    assert index.synchronize_lifecycle(replace(second, lifecycle_status=LifecycleStatus.DELETED))
    assert "chunk-2" not in {item.chunk_id for item in index.search((1.0, 0.0), 2)}


class _MissingObject(Exception):
    code = "NoSuchKey"


class FakeMinioResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def close(self) -> None:
        return None

    def release_conn(self) -> None:
        return None


class FakeMinio:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def stat_object(self, bucket: str, name: str):
        if name not in self.objects:
            raise _MissingObject()
        return object()

    def put_object(self, bucket: str, name: str, data: io.BytesIO, length: int, **kwargs):
        self.objects[name] = data.read(length)

    def get_object(self, bucket: str, name: str) -> FakeMinioResponse:
        if name not in self.objects:
            raise _MissingObject()
        return FakeMinioResponse(self.objects[name])


def test_minio_repository_persists_only_encrypted_record(tmp_path) -> None:
    grants = AuthorizationGrantIssuer(b"m" * 32)
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants)
    resource = chunk()
    authorization = pep.authorize(user(), resource, request_attributes(), policy())
    kma = KeyManagementService(LocalFileMasterKeyProvider(tmp_path / "minio.key"), InMemoryProtectedKeyRepository(), grants)
    client = FakeMinio()
    storage = EncryptedChunkStorageService(kma, MinioEncryptedChunkRepository(client, "hp-rag"))
    record = storage.encrypt_and_store(resource, authorization)
    persisted = next(iter(client.objects.values())).decode("utf-8")
    assert "Sensitive context" not in persisted
    assert storage.decrypt(record.metadata.chunk_id, authorization).content == "Sensitive context"
