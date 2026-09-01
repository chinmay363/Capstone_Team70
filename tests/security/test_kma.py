from pathlib import Path

import pytest

from hp_rag.domain.models import ClearanceLevel, DecisionEffect, DocumentChunk, PolicyDecision, Role, User
from hp_rag.exceptions import AuthorizationDeniedError, KeyManagementError, KeyUnavailableError
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer


def make_service(tmp_path: Path) -> tuple[KeyManagementService, InMemoryProtectedKeyRepository, Path, AuthorizationGrantIssuer]:
    key_path = tmp_path / "kma" / "master.key"
    repository = InMemoryProtectedKeyRepository()
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    return KeyManagementService(LocalFileMasterKeyProvider(key_path), repository, issuer), repository, key_path, issuer


def make_chunk(policy_id: str = "policy-1") -> DocumentChunk:
    return DocumentChunk("enron", "doc-1", "doc-1:0", 0, "Sensitive context", access_policy_id=policy_id)


def decision(policy_id: str = "policy-1") -> PolicyDecision:
    return PolicyDecision(DecisionEffect.ALLOW, policy_id, "Authorized by PDP")


def grant(issuer: AuthorizationGrantIssuer, chunk: DocumentChunk):
    user = User("usr-1", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    return issuer.issue(user, chunk, decision(chunk.access_policy_id or ""))


def test_kma_creates_wrapped_dek_and_releases_only_after_allow(tmp_path: Path) -> None:
    service, repository, master_key_path, issuer = make_service(tmp_path)
    chunk = make_chunk()
    key = service.create_chunk_key(chunk, "policy-1")

    material = service.release_key(key.metadata.key_id, grant(issuer, chunk))
    record = repository.get(key.metadata.key_id)

    assert len(material) == 32
    assert record.wrapped_dek is not None
    assert record.wrapped_dek != material
    assert master_key_path.read_bytes() != material


def test_kma_denies_key_release_without_pdp_allow(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path)
    key = service.create_chunk_key(make_chunk(), "policy-1")

    with pytest.raises(AuthorizationDeniedError):
        service.release_key(key.metadata.key_id, PolicyDecision(DecisionEffect.ALLOW, "policy-1", "forged"))


def test_kma_denies_policy_mismatch(tmp_path: Path) -> None:
    service, _, _, issuer = make_service(tmp_path)
    key = service.create_chunk_key(make_chunk(), "policy-1")
    other_policy_allow = grant(issuer, make_chunk("policy-2"))

    with pytest.raises(AuthorizationDeniedError):
        service.release_key(key.metadata.key_id, other_policy_allow)


def test_rotation_preserves_dek_but_changes_protected_version(tmp_path: Path) -> None:
    service, _, _, issuer = make_service(tmp_path)
    chunk = make_chunk()
    key = service.create_chunk_key(chunk, "policy-1")
    authorization = grant(issuer, chunk)
    first_material = service.release_key(key.metadata.key_id, authorization)

    rotated = service.rotate_key(key.metadata.key_id, authorization)

    assert rotated.metadata.version.version == 2
    assert service.release_key(key.metadata.key_id, authorization) == first_material


@pytest.mark.parametrize("operation", ["revoke", "destroy"])
def test_revoked_or_destroyed_keys_cannot_be_released(tmp_path: Path, operation: str) -> None:
    service, _, _, issuer = make_service(tmp_path)
    chunk = make_chunk()
    key = service.create_chunk_key(chunk, "policy-1")

    if operation == "revoke":
        service.revoke_key(key.metadata.key_id, "Deletion request")
    else:
        service.destroy_key(key.metadata.key_id, "Deletion request")

    with pytest.raises(KeyUnavailableError):
        service.release_key(key.metadata.key_id, grant(issuer, chunk))


def test_kma_rejects_invalid_lifecycle_inputs_and_reports_missing_status(tmp_path: Path) -> None:
    service, _, _, issuer = make_service(tmp_path)
    chunk = make_chunk()

    with pytest.raises(KeyManagementError):
        service.create_chunk_key(chunk, "")
    key = service.create_chunk_key(chunk, "policy-1")
    with pytest.raises(KeyManagementError):
        service.revoke_key(key.metadata.key_id, "   ")
    with pytest.raises(KeyManagementError):
        service.destroy_key(key.metadata.key_id, "")
    assert service.key_status("unavailable") is None

    wrong_resource = grant(issuer, DocumentChunk("enron", "other", "other:0", 0, "context", access_policy_id="policy-1"))
    with pytest.raises(AuthorizationDeniedError):
        service.release_key(key.metadata.key_id, wrong_resource)


def test_local_master_key_rejects_tampered_key_material(tmp_path: Path) -> None:
    path = tmp_path / "kma" / "master.key"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not-a-256-bit-key")

    with pytest.raises(KeyManagementError):
        LocalFileMasterKeyProvider(path).current_key()
