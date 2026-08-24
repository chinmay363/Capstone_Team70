"""Real OpenABE CP-ABE envelope-encryption integration tests.

Set HP_RAG_OPENABE_ROOT to the absolute WSL path of a verified OpenABE build
to run these tests. They intentionally skip instead of substituting a mock.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pytest

from hp_rag.domain.models import DecisionEffect, DocumentChunk, PolicyDecision
from hp_rag.encryption import (
    EncryptedChunkStorageService,
    InMemoryEncryptedChunkRepository,
    OpenABECommandProvider,
)
from hp_rag.exceptions import AuthorizationDeniedError, EncryptionError, KeyUnavailableError
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider


OPENABE_ROOT = os.environ.get("HP_RAG_OPENABE_ROOT")
pytestmark = pytest.mark.skipif(
    not OPENABE_ROOT,
    reason="Requires HP_RAG_OPENABE_ROOT pointing to a real WSL OpenABE build.",
)


def allow() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.ALLOW, "policy:enron:doc-1:chunk:0:v1", "PDP approved")


def deny() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.DENY, allow().policy_id, "PDP denied")


def make_storage(tmp_path: Path) -> tuple[EncryptedChunkStorageService, KeyManagementService, OpenABECommandProvider]:
    kma = KeyManagementService(
        LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"),
        InMemoryProtectedKeyRepository(),
    )
    provider = OpenABECommandProvider(
        openabe_root=OPENABE_ROOT or "",
        authority_directory=f"/home/chinmay/.hp-rag-openabe-tests/{uuid4()}",
    )
    return EncryptedChunkStorageService(kma, InMemoryEncryptedChunkRepository(), provider), kma, provider


def chunk(index: int = 0, content: str = "Sensitive email body") -> DocumentChunk:
    return DocumentChunk(
        "enron",
        "doc-1",
        f"doc-1:chunk:{index}",
        index,
        content,
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )


def test_openabe_setup_authorized_recovery_and_unauthorized_failure(tmp_path: Path) -> None:
    storage, _, provider = make_storage(tmp_path)
    provider.setup()
    assert provider.has_authority_material()
    record = storage.encrypt_and_store(chunk(), allow(), "analyst and confidential")

    recovered = storage.decrypt_with_attributes(
        record.metadata.chunk_id,
        allow(),
        "user-authorized",
        ("analyst", "confidential"),
    )

    assert record.abe_protected_dek is not None
    assert record.abe_protected_dek != b"Sensitive email body"
    assert recovered.content == "Sensitive email body"
    with pytest.raises(EncryptionError):
        storage.decrypt_with_attributes(record.metadata.chunk_id, allow(), "user-viewer", ("viewer",))


def test_envelope_uses_independent_deks_per_chunk(tmp_path: Path) -> None:
    storage, kma, _ = make_storage(tmp_path)
    first = storage.encrypt_and_store(chunk(0, "First sensitive body"), allow(), "analyst")
    second = storage.encrypt_and_store(chunk(1, "Second sensitive body"), allow(), "analyst")

    first_dek = kma.release_key(first.metadata.encryption_key_id, allow())
    second_dek = kma.release_key(second.metadata.encryption_key_id, allow())

    assert first.metadata.encryption_key_id != second.metadata.encryption_key_id
    assert first_dek != second_dek
    assert first.abe_protected_dek != second.abe_protected_dek


def test_kma_denial_prevents_attribute_key_issuance(tmp_path: Path) -> None:
    storage, _, provider = make_storage(tmp_path)
    record = storage.encrypt_and_store(chunk(), allow(), "analyst")

    assert not provider.has_issued_user_key("user-denied", ("analyst",))
    with pytest.raises(AuthorizationDeniedError):
        storage.decrypt_with_attributes(record.metadata.chunk_id, deny(), "user-denied", ("analyst",))
    assert not provider.has_issued_user_key("user-denied", ("analyst",))


@pytest.mark.parametrize("operation", ["revoke", "destroy"])
def test_revoked_or_destroyed_kma_key_blocks_abe_decryption(tmp_path: Path, operation: str) -> None:
    storage, kma, _ = make_storage(tmp_path)
    record = storage.encrypt_and_store(chunk(), allow(), "analyst")
    if operation == "revoke":
        kma.revoke_key(record.metadata.encryption_key_id, "test revocation")
    else:
        kma.destroy_key(record.metadata.encryption_key_id, "test destruction")

    with pytest.raises(KeyUnavailableError):
        storage.decrypt_with_attributes(record.metadata.chunk_id, allow(), "user-authorized", ("analyst",))
