"""Opt-in live-MinIO integration test for encrypted HP-RAG records."""

from __future__ import annotations

import json
import os
from uuid import uuid4

import pytest

from hp_rag.domain.models import ClearanceLevel, LifecycleStatus
from hp_rag.encryption import MinioEncryptedChunkRepository, ProtectedChunkMetadata
from hp_rag.encryption.storage import EncryptedChunkRecord
from hp_rag.exceptions import ResourceNotFoundError


pytestmark = pytest.mark.integration


def _enabled() -> bool:
    return os.environ.get("HP_RAG_RUN_MINIO_INTEGRATION") == "1"


@pytest.mark.skipif(
    not _enabled(),
    reason="Set HP_RAG_RUN_MINIO_INTEGRATION=1 with HP_RAG_MINIO_* configuration to run this live test.",
)
def test_real_minio_preserves_encrypted_record_without_secrets() -> None:
    minio = pytest.importorskip("minio")
    endpoint = os.environ.get("HP_RAG_MINIO_ENDPOINT")
    bucket = os.environ.get("HP_RAG_MINIO_BUCKET")
    access_key = os.environ.get("HP_RAG_MINIO_ACCESS_KEY")
    secret_key = os.environ.get("HP_RAG_MINIO_SECRET_KEY")
    if not all((endpoint, bucket, access_key, secret_key)):
        pytest.skip("HP_RAG_MINIO_ENDPOINT, BUCKET, ACCESS_KEY, and SECRET_KEY are required for the live test.")

    secure = os.environ.get("HP_RAG_MINIO_SECURE", "true").strip().lower() in {"1", "true", "yes"}
    prefix = f"{os.environ.get('HP_RAG_MINIO_PREFIX', 'hp-rag/chunks').strip('/')}/integration-{uuid4().hex}"
    client = minio.Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
    repository = MinioEncryptedChunkRepository(client, bucket, prefix)

    plaintext_chunk = b"real-minio plaintext chunk must never be persisted"
    plaintext_dek = b"real-minio plaintext DEK must never be persisted"
    abe_master_secret = b"real-minio ABE root secret must never be persisted"
    kma_master_secret = b"real-minio KMA root secret must never be persisted"
    metadata = ProtectedChunkMetadata(
        dataset="enron",
        document_id="live-minio-document",
        chunk_id=f"live-minio:{uuid4()}",
        chunk_index=4,
        classification=None,
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"researcher"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
        access_policy_id="policy:live-minio",
        retention_policy="retain-30d",
        lifecycle_status=LifecycleStatus.PENDING_DELETION,
        encryption_key_id="key:live-minio",
        encryption_key_version=7,
        version=11,
    )
    record = EncryptedChunkRecord(
        metadata=metadata,
        nonce=b"nonce-for-live-minio",
        ciphertext=b"ciphertext-not-the-plaintext",
        abe_protected_dek=b"opaque-cpabe-protected-dek",
        abe_policy="(role:researcher)",
        abe_provider="openabe-cpabe",
    )
    object_name = repository._object_name(metadata.chunk_id)
    created = False
    try:
        repository.create(record)
        created = True
        restored = repository.get(metadata.chunk_id)
        assert restored == record
        assert restored.metadata.lifecycle_status is LifecycleStatus.PENDING_DELETION
        assert restored.metadata.encryption_key_version == 7
        assert restored.metadata.version == 11
        assert restored.abe_protected_dek == b"opaque-cpabe-protected-dek"

        response = client.get_object(bucket, object_name)
        try:
            persisted = response.read()
        finally:
            response.close()
            response.release_conn()
        payload = json.loads(persisted.decode("utf-8"))
        assert plaintext_chunk not in persisted
        assert plaintext_dek not in persisted
        assert abe_master_secret not in persisted
        assert kma_master_secret not in persisted
        assert "dek" not in payload
        assert set(payload) == {"metadata", "nonce", "ciphertext", "abe_protected_dek", "abe_policy", "abe_provider"}
        assert payload["abe_protected_dek"]
        assert repository.iter_metadata() == (metadata,)
        assert repository.delete(metadata.chunk_id)
        created = False
        assert not repository.delete(metadata.chunk_id)
        with pytest.raises(ResourceNotFoundError):
            repository.get(metadata.chunk_id)
    finally:
        if created:
            client.remove_object(bucket, object_name)
