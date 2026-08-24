from dataclasses import replace
from pathlib import Path

import pytest

from hp_rag.domain.models import DecisionEffect, DocumentChunk, PolicyDecision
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


def make_storage(tmp_path: Path) -> tuple[EncryptedChunkStorageService, InMemoryEncryptedChunkRepository]:
    kma = KeyManagementService(
        LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"),
        InMemoryProtectedKeyRepository(),
    )
    repository = InMemoryEncryptedChunkRepository()
    return EncryptedChunkStorageService(kma, repository), repository


def allow() -> PolicyDecision:
    return PolicyDecision(DecisionEffect.ALLOW, "policy:enron:doc-1:chunk:0:v1", "PDP approved")


def test_each_chunk_is_aes_gcm_encrypted_without_plaintext_storage(tmp_path: Path) -> None:
    storage, repository = make_storage(tmp_path)
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )

    record = storage.encrypt_and_store(chunk, allow())

    assert record.ciphertext != chunk.content.encode("utf-8")
    assert not hasattr(record, "content")
    assert "Sensitive email body" not in repr(record)
    assert repository.get(chunk.chunk_id) == record
    assert storage.decrypt(chunk.chunk_id, allow()).content == "Sensitive email body"


def test_decryption_requires_matching_pdp_allow(tmp_path: Path) -> None:
    storage, _ = make_storage(tmp_path)
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )
    storage.encrypt_and_store(chunk, allow())
    denied = PolicyDecision(DecisionEffect.DENY, allow().policy_id, "PDP denied")

    with pytest.raises(AuthorizationDeniedError):
        storage.decrypt(chunk.chunk_id, denied)


def test_ciphertext_tampering_fails_authenticated_decryption(tmp_path: Path) -> None:
    storage, repository = make_storage(tmp_path)
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )
    record = storage.encrypt_and_store(chunk, allow())
    repository._records[chunk.chunk_id] = replace(record, ciphertext=record.ciphertext[:-1] + b"x")

    with pytest.raises(EncryptionError):
        storage.decrypt(chunk.chunk_id, allow())


def test_file_repository_persists_ciphertext_without_plaintext_content(tmp_path: Path) -> None:
    master_keys = LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key")
    key_records = FileProtectedKeyRepository(tmp_path / "kma" / "protected_keys.json")
    encrypted_records = tmp_path / "storage" / "chunks.json"
    storage = EncryptedChunkStorageService(
        KeyManagementService(master_keys, key_records),
        FileEncryptedChunkRepository(encrypted_records),
    )
    chunk = DocumentChunk(
        "enron", "doc-1", "doc-1:chunk:0", 0, "Sensitive email body",
        access_policy_id="policy:enron:doc-1:chunk:0:v1",
    )

    storage.encrypt_and_store(chunk, allow())
    reopened = EncryptedChunkStorageService(
        KeyManagementService(master_keys, FileProtectedKeyRepository(tmp_path / "kma" / "protected_keys.json")),
        FileEncryptedChunkRepository(encrypted_records),
    )

    assert "Sensitive email body" not in encrypted_records.read_text(encoding="utf-8")
    assert reopened.decrypt(chunk.chunk_id, allow()).content == "Sensitive email body"
