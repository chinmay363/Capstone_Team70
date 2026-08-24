"""Real OpenABE CP-ABE envelope-encryption integration tests.

Set HP_RAG_OPENABE_ROOT to the absolute WSL path of a verified OpenABE build
to run these tests. They intentionally skip instead of substituting a mock.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pytest

from hp_rag.domain.models import ClearanceLevel, DecisionEffect, DocumentChunk, PolicyDecision, Role, User
from hp_rag.encryption import (
    EncryptedChunkStorageService,
    InMemoryEncryptedChunkRepository,
    OpenABECommandProvider,
    CPABEPolicyTranslator,
)
from hp_rag.exceptions import AuthorizationDeniedError, EncryptionError, KeyUnavailableError
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer


OPENABE_ROOT = os.environ.get("HP_RAG_OPENABE_ROOT")
pytestmark = pytest.mark.skipif(
    not OPENABE_ROOT,
    reason="Requires HP_RAG_OPENABE_ROOT pointing to a real WSL OpenABE build.",
)


def allow() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.ALLOW, "policy:enron:doc-1:chunk:0:v1", "PDP approved")


def deny() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.DENY, allow().policy_id, "PDP denied")


def make_storage(tmp_path: Path) -> tuple[EncryptedChunkStorageService, KeyManagementService, OpenABECommandProvider, AuthorizationGrantIssuer]:
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    kma = KeyManagementService(
        LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"),
        InMemoryProtectedKeyRepository(),
        issuer,
    )
    provider = OpenABECommandProvider(
        openabe_root=OPENABE_ROOT or "",
        authority_directory=f"/home/chinmay/.hp-rag-openabe-tests/{uuid4()}",
    )
    return EncryptedChunkStorageService(kma, InMemoryEncryptedChunkRepository(), provider, CPABEPolicyTranslator(), protected_mode=True), kma, provider, issuer


def chunk(index: int = 0, content: str = "Sensitive email body") -> DocumentChunk:
    return DocumentChunk(
        "enron",
        "doc-1",
        f"doc-1:chunk:{index}",
        index,
        content,
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"researcher"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
    )


def grant(issuer: AuthorizationGrantIssuer, resource: DocumentChunk):
    user = User("user-authorized", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    return issuer.issue(user, resource, allow())


def test_openabe_setup_authorized_recovery_and_unauthorized_failure(tmp_path: Path) -> None:
    storage, _, provider, issuer = make_storage(tmp_path)
    provider.setup()
    assert provider.has_authority_material()
    resource = chunk()
    record = storage.encrypt_and_store(resource, grant(issuer, resource))

    recovered = storage.decrypt_with_attributes(
        record.metadata.chunk_id,
        grant(issuer, resource),
    )

    assert record.abe_protected_dek is not None
    assert record.abe_protected_dek != b"Sensitive email body"
    assert recovered.content == "Sensitive email body"
    with pytest.raises(EncryptionError):
        storage.decrypt_with_attributes(record.metadata.chunk_id, issuer.issue(
            User("user-viewer", Role("viewer"), "other", ClearanceLevel.L0, frozenset({"enron"}), "research", "active"),
            resource,
            allow(),
        ))


def test_envelope_uses_independent_deks_per_chunk(tmp_path: Path) -> None:
    storage, kma, _, issuer = make_storage(tmp_path)
    first_chunk = chunk(0, "First sensitive body")
    second_chunk = chunk(1, "Second sensitive body")
    first = storage.encrypt_and_store(first_chunk, grant(issuer, first_chunk))
    second = storage.encrypt_and_store(second_chunk, grant(issuer, second_chunk))

    first_dek = kma.release_key(first.metadata.encryption_key_id, grant(issuer, first_chunk))
    second_dek = kma.release_key(second.metadata.encryption_key_id, grant(issuer, second_chunk))

    assert first.metadata.encryption_key_id != second.metadata.encryption_key_id
    assert first_dek != second_dek
    assert first.abe_protected_dek != second.abe_protected_dek


def test_kma_denial_prevents_attribute_key_issuance(tmp_path: Path) -> None:
    storage, _, provider, issuer = make_storage(tmp_path)
    resource = chunk()
    record = storage.encrypt_and_store(resource, grant(issuer, resource))

    assert not provider.has_issued_user_key("user-denied", ("analyst",))
    with pytest.raises(AuthorizationDeniedError):
        storage.decrypt_with_attributes(record.metadata.chunk_id, deny())
    assert not provider.has_issued_user_key("user-denied", ("analyst",))


@pytest.mark.parametrize("operation", ["revoke", "destroy"])
def test_revoked_or_destroyed_kma_key_blocks_abe_decryption(tmp_path: Path, operation: str) -> None:
    storage, kma, _, issuer = make_storage(tmp_path)
    resource = chunk()
    record = storage.encrypt_and_store(resource, grant(issuer, resource))
    if operation == "revoke":
        kma.revoke_key(record.metadata.encryption_key_id, "test revocation")
    else:
        kma.destroy_key(record.metadata.encryption_key_id, "test destruction")

    with pytest.raises(KeyUnavailableError):
        storage.decrypt_with_attributes(record.metadata.chunk_id, grant(issuer, resource))
