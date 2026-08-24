"""Phase 16 monitoring and tamper-evident audit security tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from hp_rag.audit import (
    AuditAccessService,
    AuditIntegrityService,
    AuditService,
    FileAuditRepository,
    InMemoryAuditRepository,
    MonitoringService,
    ObservabilityService,
)
from hp_rag.domain.models import (
    ClearanceLevel,
    DocumentChunk,
    Policy,
    PrivacyBudget,
    PrivacyOperation,
    Role,
    User,
)
from hp_rag.encryption import EncryptedChunkStorageService, InMemoryEncryptedChunkRepository
from hp_rag.exceptions import AuditIntegrityError, AuthorizationDeniedError, PrivacyBudgetExhaustedError
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import PrivacyBudgetManager


PLAINTEXT = "ULTRA_PRIVATE_CHUNK_CONTENT_791"
SECRET = "KMA_ROOT_SECRET_592"


def make_observability() -> tuple[ObservabilityService, InMemoryAuditRepository, AuditIntegrityService, MonitoringService]:
    repository = InMemoryAuditRepository()
    integrity = AuditIntegrityService(repository)
    monitoring = MonitoringService()
    return ObservabilityService(AuditService(integrity, b"p" * 32), monitoring), repository, integrity, monitoring


def identity() -> User:
    return User("audit-user", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")


def protected_chunk(*, role: str = "researcher") -> DocumentChunk:
    return DocumentChunk(
        "enron",
        "doc-audit",
        "chunk:audit",
        0,
        PLAINTEXT,
        access_policy_id="policy:audit",
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({role}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
        version=3,
    )


def request_attributes() -> dict[str, str]:
    return {"dataset": "enron", "purpose": "research", "request_id": "request-audit"}


def event_types(repository: InMemoryAuditRepository) -> tuple[str, ...]:
    return tuple(event.event_type for event in repository.iter_events())


def test_audit_chain_is_pseudonymous_and_refuses_tampered_append() -> None:
    observability, repository, integrity, _ = make_observability()

    observability.record(
        "AUTHORIZATION_ALLOWED",
        service="pep",
        outcome="success",
        actor_id="real-user@example.test",
        resource_id=PLAINTEXT,
        metadata={"policy_id": "policy:audit", "request_id": "request-audit"},
    )
    event = tuple(repository.iter_events())[0]

    assert event.actor_id != "real-user@example.test"
    assert event.resource_id != PLAINTEXT
    assert PLAINTEXT not in repr(event)
    assert integrity.verify_chain()

    repository._events[0] = replace(event, outcome="tampered")
    assert not integrity.verify_chain()
    with pytest.raises(AuditIntegrityError):
        observability.record("SERVICE_FAILURE", service="storage", outcome="failure", metadata={"error_type": "OSError"})


def test_audit_rejects_sensitive_metadata_before_persistence() -> None:
    observability, repository, _, _ = make_observability()

    with pytest.raises(AuditIntegrityError):
        observability.record(
            "DOCUMENT_ACCESSED",
            service="storage",
            outcome="success",
            metadata={"content": PLAINTEXT},
        )

    assert tuple(repository.iter_events()) == ()


def test_file_audit_repository_survives_reopen_without_sensitive_payloads(tmp_path) -> None:
    path = tmp_path / "audit" / "events.jsonl"
    integrity = AuditIntegrityService(FileAuditRepository(path))
    audit = AuditService(integrity, b"p" * 32)

    audit.record(
        "DOCUMENT_INGESTED",
        actor_id="audit-user",
        resource_id="chunk:audit",
        outcome="success",
        metadata={"dataset": "enron", "policy_id": "policy:audit", "version": 3},
    )

    persisted = path.read_text(encoding="utf-8")
    assert PLAINTEXT not in persisted
    assert SECRET not in persisted
    reopened = AuditIntegrityService(FileAuditRepository(path))
    assert reopened.verify_chain()
    assert len(reopened.iter_events()) == 1


def test_protected_service_events_cover_allow_deny_key_storage_and_budget_without_payloads(tmp_path) -> None:
    observability, repository, integrity, monitoring = make_observability()
    user = identity()
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    iam = IAMService(
        InMemoryUserRepository((user,)),
        HMACTokenCodec(b"i" * 32, "audit-test", timedelta(minutes=5)),
        observability,
    )
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), issuer, observability)
    chunk = protected_chunk()
    policy = Policy("policy:audit", "audit", ())
    grant = pep.authorize(user, chunk, request_attributes(), policy)
    storage = EncryptedChunkStorageService(
        KeyManagementService(
            LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"),
            InMemoryProtectedKeyRepository(),
            issuer,
            observability,
        ),
        InMemoryEncryptedChunkRepository(),
        observability=observability,
    )

    credential = iam.issue_token(user.user_id).access_token
    storage.encrypt_and_store(chunk, grant)
    assert storage.decrypt_authorized(chunk.chunk_id, grant).content == PLAINTEXT
    with pytest.raises(AuthorizationDeniedError):
        pep.enforce(user, protected_chunk(role="legal"), request_attributes(), policy)

    budgets = PrivacyBudgetManager((PrivacyBudget("output:enron", "output", 1.0, delta_limit=0.0),), observability)
    operation = PrivacyOperation("operation-audit", "output_release_gate", 0.5, 0.0)
    budgets.consume("output:enron", operation)
    with pytest.raises(PrivacyBudgetExhaustedError):
        budgets.consume("output:enron", PrivacyOperation("operation-blocked", "output_release_gate", 0.75, 0.0))

    assert credential not in repr(tuple(repository.iter_events()))
    stored = repr(tuple(repository.iter_events()))
    assert PLAINTEXT not in stored
    assert SECRET not in stored
    assert "master.key" not in stored
    assert {"LOGIN_SUCCESS", "AUTHORIZATION_ALLOWED", "AUTHORIZATION_DENIED", "KEY_CREATED", "KEY_REQUEST", "KEY_RELEASE", "DOCUMENT_INGESTED", "CONTEXT_DECRYPTED", "PRIVACY_BUDGET_CONSUMED"}.issubset(event_types(repository))
    assert integrity.verify_chain()
    snapshot = monitoring.snapshot()
    assert snapshot.event_counts["pep:AUTHORIZATION_ALLOWED"] == 1
    assert snapshot.failure_counts["pep:AUTHORIZATION_DENIED"] == 1
    assert PLAINTEXT not in repr(snapshot)


def test_failed_storage_operation_is_auditable_without_plaintext(tmp_path) -> None:
    observability, repository, integrity, _ = make_observability()
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    chunk = protected_chunk()
    storage = EncryptedChunkStorageService(
        KeyManagementService(
            LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"),
            InMemoryProtectedKeyRepository(),
            issuer,
            observability,
        ),
        InMemoryEncryptedChunkRepository(),
        observability=observability,
    )

    with pytest.raises(AuthorizationDeniedError):
        storage.encrypt_and_store(chunk, authorization=object())  # type: ignore[arg-type]

    assert "DOCUMENT_INGESTED" in event_types(repository)
    failed = tuple(repository.iter_events())[-1]
    assert failed.outcome == "failure"
    assert failed.metadata["error_type"] == "AuthorizationDeniedError"
    assert PLAINTEXT not in repr(failed)
    assert integrity.verify_chain()


def test_audit_reads_are_iam_and_pep_authorized_and_the_read_is_audited() -> None:
    observability, repository, integrity, _ = make_observability()
    user = identity()
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    iam = IAMService(
        InMemoryUserRepository((user,)),
        HMACTokenCodec(b"i" * 32, "audit-test", timedelta(minutes=5)),
        observability,
    )
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), issuer, observability)
    resource = protected_chunk()
    service = AuditAccessService(iam, pep, integrity, observability)

    events = service.read_events(
        iam.issue_token(user.user_id).access_token,
        resource,
        request_attributes(),
        Policy("policy:audit", "audit", ()),
    )

    assert events[-1].event_type == "AUDIT_ACCESS"
    assert events[-1].actor_id != user.user_id
    assert integrity.verify_chain()
