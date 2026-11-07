"""Phase 18 protected corpus/index continual-learning tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from hp_rag.audit import AuditIntegrityService, AuditService, InMemoryAuditRepository, MonitoringService, ObservabilityService
from hp_rag.classification import ChunkClassificationService, ClassificationPolicy, EntityPIIDetector, PIIDetectionAggregator, RegexPIIDetector, RuleBasedSensitivityClassifier
from hp_rag.continual import ContinualLearningService, InMemoryContinualOperationRepository, InMemoryDocumentVersionRepository
from hp_rag.deletion import DeletionService, InMemoryDeletionOperationRepository
from hp_rag.domain.models import ClearanceLevel, Document, Embedding, PrivacyBudget, PrivacyLevel, PrivacyOperation, Role, SensitivityLevel, User, VectorMetadata
from hp_rag.embeddings import EmbeddingService
from hp_rag.encryption import EncryptedChunkStorageService, InMemoryEncryptedChunkRepository
from hp_rag.exceptions import ConfigurationError, ExternalServiceError, ResourceNotFoundError
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer, InMemoryPolicyRepository, PolicyAssignmentConfiguration, PolicyAssignmentService, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration, EmbeddingPrivacyService, PrivacyBudgetManager, ProtectedEmbeddingAttestor
from hp_rag.retrieval import ContextReconstructionService, ProtectedRetrieval
from hp_rag.query_protection import ProtectedQuery
from hp_rag.vector_index import FaissProtectedVectorIndex
from hp_rag.domain.models import CandidateChunk, DeletionRequest, RetrievalRequest


PLAINTEXT_V1 = "PHASE18_CONFIDENTIAL_VERSION_ONE"
PLAINTEXT_V2 = "PHASE18_CONFIDENTIAL_VERSION_TWO"


class DeterministicEmbeddingProvider:
    def __init__(self) -> None:
        self.fail = False

    def embed(self, chunks):
        if self.fail:
            raise ExternalServiceError("simulated embedding outage")
        return tuple(
            Embedding(VectorMetadata(f"vector:{chunk.chunk_id}", chunk.chunk_id, "test-embedding", 2, dataset=chunk.dataset), (1.0, 0.0))
            for chunk in chunks
        )


class DeterministicDPProvider:
    def protect_embedding(self, embedding, budget, parameters=None):
        epsilon = parameters.epsilon
        return embedding, PrivacyOperation(f"provider:{embedding.metadata.vector_id}", "opendp_vector_laplace", epsilon, 0.0)


class StaticRetrieval:
    def __init__(self, request: RetrievalRequest, chunk_id: str):
        query = ProtectedQuery(request.request_id, request.user.user_id, request.dataset, request.purpose, request.top_k, "opaque", None)
        candidate = CandidateChunk(chunk_id, 1.0, f"vector:{chunk_id}")
        self._result = ProtectedRetrieval(query, (candidate,), (candidate,))

    def retrieve(self, request, query_vector):
        return self._result


def user() -> User:
    return User("continual-user", Role("researcher"), "research", ClearanceLevel.L3, frozenset({"enron"}), "research", "active")


def ingestion() -> DocumentIngestionService:
    classifier = ChunkClassificationService(
        PIIDetectionAggregator((RegexPIIDetector(), EntityPIIDetector()), 0.8),
        RuleBasedSensitivityClassifier(ClassificationPolicy(
            high_confidence_threshold=0.9, high_risk_pii_categories=frozenset({"identifier"}),
            high_sensitivity_terms=frozenset({"confidential"}), medium_sensitivity_terms=frozenset(),
            privacy_by_sensitivity={level: PrivacyLevel.LOW for level in SensitivityLevel},
        )),
    )
    assignment = PolicyAssignmentService(PolicyAssignmentConfiguration(
        clearance_by_sensitivity={SensitivityLevel.LOW: ClearanceLevel.L1, SensitivityLevel.MEDIUM: ClearanceLevel.L2, SensitivityLevel.HIGH: ClearanceLevel.L3},
        allowed_roles=frozenset({"researcher"}), allowed_departments=frozenset({"research"}),
        purpose="research", retention_policy="phase18-retention",
    ))
    return DocumentIngestionService(TextChunker(ChunkingConfiguration(20)), classifier, assignment)


def services(tmp_path):
    audit_repository = InMemoryAuditRepository()
    observability = ObservabilityService(AuditService(AuditIntegrityService(audit_repository), b"p" * 32), MonitoringService())
    principal = user()
    grants = AuthorizationGrantIssuer(b"a" * 32)
    iam = IAMService(InMemoryUserRepository((principal,)), HMACTokenCodec(b"i" * 32, "phase18", timedelta(minutes=5)), observability)
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants, observability)
    kma = KeyManagementService(LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"), InMemoryProtectedKeyRepository(), grants, observability)
    repository = InMemoryEncryptedChunkRepository()
    storage = EncryptedChunkStorageService(kma, repository, observability=observability)
    policies = InMemoryPolicyRepository()
    provider = DeterministicEmbeddingProvider()
    embeddings = EmbeddingService(provider)
    config = EmbeddingPrivacyConfiguration(0.1, 0.0, 1.0, 1.0)
    privacy = EmbeddingPrivacyService(
        DeterministicDPProvider(), PrivacyBudgetManager((PrivacyBudget("embedding:enron", "embedding", 5.0, delta_limit=0.0),), observability),
        AdaptiveEmbeddingPrivacyConfiguration({level: config for level in PrivacyLevel}), ProtectedEmbeddingAttestor(b"d" * 32),
    )
    index = FaissProtectedVectorIndex(2, ProtectedEmbeddingAttestor(b"d" * 32))
    versions = InMemoryDocumentVersionRepository()
    deletion_operations = InMemoryDeletionOperationRepository()
    continual = ContinualLearningService(
        iam, ingestion(), pep, policies, storage, embeddings, privacy, index, kma, versions,
        InMemoryContinualOperationRepository(), deletion_operations, observability, b"b" * 32,
    )
    credential = iam.issue_token(principal.user_id).access_token
    return continual, principal, credential, storage, repository, index, kma, policies, versions, deletion_operations, provider, audit_repository, iam, pep


def document(version: int, content: str) -> Document:
    return Document("enron", "continual-doc", "maildir/continual", content, version=version)


def test_addition_completes_protected_pipeline_without_persisting_plaintext_or_secrets(tmp_path) -> None:
    continual, principal, credential, storage, repository, index, kma, policies, versions, _, _, audit, _, _ = services(tmp_path)

    result = continual.ingest("add-v1", document(1, PLAINTEXT_V1), principal.user_id, credential)

    assert result.status == "active"
    assert versions.is_retrievable("enron", "continual-doc", 1)
    assert len(result.chunk_ids) == 1
    record = repository.get(result.chunk_ids[0])
    assert record.ciphertext != PLAINTEXT_V1.encode()
    assert PLAINTEXT_V1 not in repr(record)
    assert record.abe_protected_dek is None  # unit fixture is non-ABE; production composition is CP-ABE.
    assert index.metadata_for(result.chunk_ids[0]) is not None
    assert policies.get(record.metadata.access_policy_id or "") is not None
    assert kma.key_status(record.metadata.encryption_key_id) == "active"
    events = tuple(audit.iter_events())
    assert {"CONTINUAL_LEARNING_STARTED", "CONTINUAL_LEARNING_COMPLETED"}.issubset({event.event_type for event in events})
    assert PLAINTEXT_V1 not in repr(events)


def test_update_supersedes_old_version_and_old_candidate_never_enters_context(tmp_path) -> None:
    continual, principal, credential, storage, _, index, kma, _, versions, _, _, _, iam, pep = services(tmp_path)
    first = continual.ingest("update-v1", document(1, PLAINTEXT_V1), principal.user_id, credential)
    old_chunk = first.chunk_ids[0]
    old_key = storage.authorization_resource(old_chunk).encryption_key_id

    second = continual.ingest("update-v2", document(2, PLAINTEXT_V2), principal.user_id, credential)

    assert versions.is_retrievable("enron", "continual-doc", 2)
    assert not versions.is_retrievable("enron", "continual-doc", 1)
    assert old_chunk not in second.chunk_ids
    assert index.metadata_for(old_chunk) is None
    assert kma.key_status(old_key or "") == "destroyed"
    with pytest.raises(ResourceNotFoundError):
        storage.authorization_resource(old_chunk)
    request = RetrievalRequest("old-candidate", principal, "question", "enron", "research", 1)
    context = ContextReconstructionService(iam, StaticRetrieval(request, old_chunk), pep, storage, continual._policies, versions=versions)  # type: ignore[attr-defined]
    assert context.retrieve_and_reconstruct(request, credential, (1.0, 0.0)).chunks == ()


def test_partial_update_blocks_old_context_then_retry_is_idempotent(tmp_path) -> None:
    continual, principal, credential, storage, _, index, _, policies, versions, _, provider, audit, iam, pep = services(tmp_path)
    first = continual.ingest("partial-v1", document(1, PLAINTEXT_V1), principal.user_id, credential)
    provider.fail = True
    with pytest.raises(ExternalServiceError):
        continual.ingest("partial-v2", document(2, PLAINTEXT_V2), principal.user_id, credential)
    assert not versions.is_retrievable("enron", "continual-doc", 1)
    old_request = RetrievalRequest("blocked-old", principal, "question", "enron", "research", 1)
    context = ContextReconstructionService(iam, StaticRetrieval(old_request, first.chunk_ids[0]), pep, storage, policies, versions=versions)
    assert context.retrieve_and_reconstruct(old_request, credential, (1.0, 0.0)).chunks == ()
    provider.fail = False
    result = continual.retry("partial-v2", document(2, PLAINTEXT_V2), principal.user_id, credential)
    assert result.status == "active"
    assert len(result.chunk_ids) == 1
    assert index.metadata_for(result.chunk_ids[0]) is not None
    assert {"CONTINUAL_LEARNING_FAILED", "CONTINUAL_LEARNING_COMPLETED"}.issubset({event.event_type for event in audit.iter_events()})
    assert PLAINTEXT_V2 not in repr(tuple(audit.iter_events()))


def test_retry_rejects_altered_document_without_persisting_plaintext_binding(tmp_path) -> None:
    continual, principal, credential, _, _, _, _, _, _, _, provider, _, _, _ = services(tmp_path)
    continual.ingest("binding-v1", document(1, PLAINTEXT_V1), principal.user_id, credential)
    provider.fail = True
    with pytest.raises(ExternalServiceError):
        continual.ingest("binding-v2", document(2, PLAINTEXT_V2), principal.user_id, credential)
    provider.fail = False

    with pytest.raises(ConfigurationError, match="retry document"):
        continual.retry("binding-v2", document(2, "altered retry content"), principal.user_id, credential)

    operation = continual._operations.get("binding-v2")  # type: ignore[attr-defined]
    assert operation is not None
    assert PLAINTEXT_V2 not in repr(operation)


def test_deleted_document_can_be_reingested_only_after_complete_protected_processing(tmp_path) -> None:
    continual, principal, credential, storage, _, index, kma, policies, versions, deletion_operations, _, _, iam, pep = services(tmp_path)
    first = continual.ingest("delete-v1", document(1, PLAINTEXT_V1), principal.user_id, credential)
    deletion = DeletionService(iam, pep, policies, storage, index, kma, deletion_operations)
    deletion.delete(DeletionRequest("delete-request", principal.user_id, "enron", "continual-doc", "retention request"), credential)
    assert deletion_operations.document_is_unavailable("enron", "continual-doc")

    result = continual.ingest("reingest-v2", document(2, PLAINTEXT_V2), principal.user_id, credential)

    assert result.status == "active"
    assert not deletion_operations.document_is_unavailable("enron", "continual-doc")
    assert versions.is_retrievable("enron", "continual-doc", 2)
    with pytest.raises(ResourceNotFoundError):
        storage.authorization_resource(first.chunk_ids[0])


def test_encrypted_vector_index_follows_ingest_supersede_and_delete(tmp_path) -> None:
    from hp_rag.he import TenSEALCKKSProvider
    from hp_rag.vector_index import CKKSEncryptedVectorIndex

    continual, principal, credential, storage, _, index, kma, policies, _, deletion_operations, _, _, iam, pep = services(tmp_path)
    encrypted = CKKSEncryptedVectorIndex(TenSEALCKKSProvider(2).scorer, tmp_path / "he")
    continual._encrypted_index = encrypted  # type: ignore[attr-defined]

    first = continual.ingest("he-v1", document(1, PLAINTEXT_V1), principal.user_id, credential)
    assert encrypted.indexed_chunk_ids() == first.chunk_ids
    assert encrypted.vector_id_for(first.chunk_ids[0]) == index.metadata_for(first.chunk_ids[0]).vector_id

    second = continual.ingest("he-v2", document(2, PLAINTEXT_V2), principal.user_id, credential)
    assert encrypted.indexed_chunk_ids() == second.chunk_ids

    deletion = DeletionService(iam, pep, policies, storage, index, kma, deletion_operations, encrypted_index=encrypted)
    result = deletion.delete(DeletionRequest("he-delete", principal.user_id, "enron", "continual-doc", "retention request"), credential)
    assert encrypted.indexed_chunk_ids() == ()
    assert deletion.verify(result.request_id).checks["he_reference_removed"] is True
    assert not list((tmp_path / "he").glob("*.ckks"))


def test_series_layering_stores_a_light_dp_release_in_the_encrypted_index(tmp_path) -> None:
    from hp_rag.he import TenSEALCKKSProvider
    from hp_rag.privacy import OpenDPHETrackPrivacy
    from hp_rag.vector_index import CKKSEncryptedVectorIndex
    from hp_rag.retrieval.vector_index.encrypted_index import DP_HE

    continual, principal, credential, *_ = services(tmp_path)
    encrypted = CKKSEncryptedVectorIndex(TenSEALCKKSProvider(2).scorer, tmp_path / "he")
    released = []

    class RecordingPrivacy(OpenDPHETrackPrivacy):
        def release(self, operation_id, values):
            result = super().release(operation_id, values)
            released.append((operation_id, tuple(values), result[0]))
            return result

    continual._encrypted_index = encrypted  # type: ignore[attr-defined]
    continual._he_track_privacy = RecordingPrivacy(250.0, 1.0, 1.0)  # type: ignore[attr-defined]

    result = continual.ingest("he-dp-v1", document(1, PLAINTEXT_V1), principal.user_id, credential)

    assert {encrypted.source_for(chunk_id) for chunk_id in result.chunk_ids} == {DP_HE}
    assert len(released) == len(result.chunk_ids)
    assert all(operation_id.startswith("dp:he:") and noised != exact for operation_id, exact, noised in released)
    assert CKKSEncryptedVectorIndex(TenSEALCKKSProvider(2).scorer, tmp_path / "he").source_counts() == {DP_HE: len(result.chunk_ids)}


def test_upload_the_uploader_cannot_read_is_rejected_without_leaving_stuck_state(tmp_path) -> None:
    continual, principal, credential, _, repository, _, _, _, versions, _, _, _, _, _ = services(tmp_path)
    blocked = Document("enron", "legal-001", "local", PLAINTEXT_V1, security_metadata={"allowed_departments": "legal"})

    with pytest.raises(ConfigurationError, match="Upload rejected.*department"):
        continual.ingest("legal-attempt-1", blocked, principal.user_id, credential)
    assert versions.get("enron", "legal-001") is None
    assert continual._operations.get("legal-attempt-1") is None  # type: ignore[attr-defined]

    fixed = Document("enron", "legal-001", "local", PLAINTEXT_V1, security_metadata={"allowed_departments": "Research"})
    assert continual.ingest("legal-attempt-2", fixed, principal.user_id, credential).status == "active"


def test_unknown_label_is_rejected_as_a_validation_error(tmp_path) -> None:
    continual, principal, credential, *_ = services(tmp_path)
    continual._ingestion._policy_assigner._configuration = PolicyAssignmentConfiguration(  # type: ignore[attr-defined]
        clearance_by_sensitivity={level: ClearanceLevel.L1 for level in SensitivityLevel},
        allowed_roles=frozenset({"researcher"}), allowed_departments=frozenset({"research"}),
        purpose="research", retention_policy="r", known_labels=frozenset({"legal"}),
    )
    with pytest.raises(ConfigurationError, match="Unknown accessibility label"):
        continual.ingest("label-attempt", Document("enron", "x", "local", PLAINTEXT_V1, security_metadata={"security_labels": "secret"}), principal.user_id, credential)
