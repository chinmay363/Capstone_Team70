from pathlib import Path

import pytest

from hp_rag.domain.models import DecisionEffect, DocumentChunk, PolicyDecision
from hp_rag.exceptions import AuthorizationDeniedError, KeyUnavailableError
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider


def make_service(tmp_path: Path) -> tuple[KeyManagementService, InMemoryProtectedKeyRepository, Path]:
    key_path = tmp_path / "kma" / "master.key"
    repository = InMemoryProtectedKeyRepository()
    return KeyManagementService(LocalFileMasterKeyProvider(key_path), repository), repository, key_path


def make_chunk() -> DocumentChunk:
    return DocumentChunk("enron", "doc-1", "doc-1:0", 0, "Sensitive context")


def allow() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.ALLOW, "policy-1", "Authorized by PDP")


def deny() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.DENY, "policy-1", "Denied by PDP")


def test_kma_creates_wrapped_dek_and_releases_only_after_allow(tmp_path: Path) -> None:
    service, repository, master_key_path = make_service(tmp_path)
    key = service.create_chunk_key(make_chunk(), "policy-1")

    material = service.release_key(key.metadata.key_id, allow())
    record = repository.get(key.metadata.key_id)

    assert len(material) == 32
    assert record.wrapped_dek is not None
    assert record.wrapped_dek != material
    assert master_key_path.read_bytes() != material


def test_kma_denies_key_release_without_pdp_allow(tmp_path: Path) -> None:
    service, _, _ = make_service(tmp_path)
    key = service.create_chunk_key(make_chunk(), "policy-1")

    with pytest.raises(AuthorizationDeniedError):
        service.release_key(key.metadata.key_id, deny())


def test_kma_denies_policy_mismatch(tmp_path: Path) -> None:
    service, _, _ = make_service(tmp_path)
    key = service.create_chunk_key(make_chunk(), "policy-1")
    other_policy_allow = PolicyDecision(DecisionEffect.ALLOW, "policy-2", "Other policy")

    with pytest.raises(AuthorizationDeniedError):
        service.release_key(key.metadata.key_id, other_policy_allow)


def test_rotation_preserves_dek_but_changes_protected_version(tmp_path: Path) -> None:
    service, _, _ = make_service(tmp_path)
    key = service.create_chunk_key(make_chunk(), "policy-1")
    first_material = service.release_key(key.metadata.key_id, allow())

    rotated = service.rotate_key(key.metadata.key_id, allow())

    assert rotated.metadata.version.version == 2
    assert service.release_key(key.metadata.key_id, allow()) == first_material


@pytest.mark.parametrize("operation", ["revoke", "destroy"])
def test_revoked_or_destroyed_keys_cannot_be_released(tmp_path: Path, operation: str) -> None:
    service, _, _ = make_service(tmp_path)
    key = service.create_chunk_key(make_chunk(), "policy-1")

    if operation == "revoke":
        service.revoke_key(key.metadata.key_id, "Deletion request")
    else:
        service.destroy_key(key.metadata.key_id, "Deletion request")

    with pytest.raises(KeyUnavailableError):
        service.release_key(key.metadata.key_id, allow())
