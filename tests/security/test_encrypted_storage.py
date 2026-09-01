from dataclasses import replace
from pathlib import Path

import pytest

from hp_rag.domain.models import ClearanceLevel, DecisionEffect, DocumentChunk, PolicyDecision, Role, User
from hp_rag.encryption import (
    EncryptedChunkStorageService,
    FileEncryptedChunkRepository,
    InMemoryEncryptedChunkRepository,
)
from hp_rag.exceptions import AuthorizationDeniedError, EncryptionError
from hp_rag.kma import (
    FileProtectedKeyRepository,
    InMemoryProtectedKeyRepository,
    KeyManagementService,
    LocalFileMasterKeyProvider,
)
from hp_rag.policy import AuthorizationGrantIssuer


def make_storage(tmp_path: Path) -> tuple[EncryptedChunkStorageService, InMemoryEncryptedChunkRepository, AuthorizationGrantIssuer]:
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    kma = KeyManagementService(
        LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"),
        InMemoryProtectedKeyRepository(),
        issuer,
    )
    repository = InMemoryEncryptedChunkRepository()
    return EncryptedChunkStorageService(kma, repository), repository, issuer


def allow() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.ALLOW, "policy:enron:doc-1:chunk:0:v1", "PDP approved")


def grant(issuer: AuthorizationGrantIssuer, chunk: DocumentChunk):
    user = User("usr-1", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    return issuer.issue(user, chunk, PolicyDecision(DecisionEffect.ALLOW, chunk.access_policy_id, "PDP approved"))


def test_each_chunk_is_aes_gcm_encrypted_without_plaintext_storage(tmp_path: Path) -> None:
    storage, repository, issuer = make_storage(tmp_path)
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )

    authorization = grant(issuer, chunk)
    record = storage.encrypt_and_store(chunk, authorization)

    assert record.ciphertext != chunk.content.encode("utf-8")
    assert not hasattr(record, "content")
    assert "Sensitive email body" not in repr(record)
    assert repository.get(chunk.chunk_id) == record
    assert storage.decrypt(chunk.chunk_id, authorization).content == "Sensitive email body"


def test_decryption_requires_matching_pdp_allow(tmp_path: Path) -> None:
    storage, _, issuer = make_storage(tmp_path)
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )
    storage.encrypt_and_store(chunk, grant(issuer, chunk))
    denied = PolicyDecision(DecisionEffect.DENY, allow().policy_id, "PDP denied")

    with pytest.raises(AuthorizationDeniedError):
        storage.decrypt(chunk.chunk_id, denied)


def test_ciphertext_tampering_fails_authenticated_decryption(tmp_path: Path) -> None:
    storage, repository, issuer = make_storage(tmp_path)
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )
    record = storage.encrypt_and_store(chunk, grant(issuer, chunk))
    replacement = b"\x00" if record.ciphertext[-1:] != b"\x00" else b"\x01"
    repository._records[chunk.chunk_id] = replace(record, ciphertext=record.ciphertext[:-1] + replacement)

    with pytest.raises(EncryptionError):
        storage.decrypt(chunk.chunk_id, grant(issuer, chunk))


def test_file_repository_persists_ciphertext_without_plaintext_content(tmp_path: Path) -> None:
    master_keys = LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key")
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    key_records = FileProtectedKeyRepository(tmp_path / "kma" / "protected_keys.json")
    encrypted_records = tmp_path / "storage" / "chunks.json"
    storage = EncryptedChunkStorageService(
        KeyManagementService(master_keys, key_records, issuer),
        FileEncryptedChunkRepository(encrypted_records),
    )
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )

    authorization = grant(issuer, chunk)
    storage.encrypt_and_store(chunk, authorization)
    reopened = EncryptedChunkStorageService(
        KeyManagementService(master_keys, FileProtectedKeyRepository(tmp_path / "kma" / "protected_keys.json"), issuer),
        FileEncryptedChunkRepository(encrypted_records),
    )

    assert "Sensitive email body" not in encrypted_records.read_text(encoding="utf-8")
    assert reopened.decrypt(chunk.chunk_id, authorization).content == "Sensitive email body"
