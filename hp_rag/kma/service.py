"""KMA service for protected DEK lifecycle management."""

from __future__ import annotations

import secrets
from dataclasses import replace
from datetime import datetime, timezone
from uuid import uuid4

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from hp_rag.domain.models import (
    DocumentChunk,
    EncryptionKey,
    KeyMetadata,
    KeyVersion,
)
from hp_rag.exceptions import AuthorizationDeniedError, KeyManagementError, KeyUnavailableError
from hp_rag.interfaces.providers import KeyManagementProvider
from hp_rag.kma.master_keys import MasterKeyProvider
from hp_rag.kma.repositories import ProtectedKeyRecord, ProtectedKeyRepository
from hp_rag.policy.capabilities import AuthorizationGrant, AuthorizationGrantIssuer


class KeyManagementService(KeyManagementProvider):
    """Creates, wraps, releases, rotates, revokes, and destroys chunk DEKs.

    Each DEK is generated randomly and stored only after AES-GCM wrapping by
    the KMA root key. Policy decisions are accepted as authorization evidence;
    this service does not perform PDP evaluation itself.
    """

    _dek_size = 32

    def __init__(
        self,
        master_keys: MasterKeyProvider,
        keys: ProtectedKeyRepository,
        grant_issuer: AuthorizationGrantIssuer,
    ):
        self._master_keys = master_keys
        self._keys = keys
        self._grant_issuer = grant_issuer

    def create_chunk_key(self, chunk: DocumentChunk, policy_id: str) -> EncryptionKey:
        if not policy_id:
            raise KeyManagementError("A policy identifier is required for protected key creation.")
        key_id = str(uuid4())
        metadata = KeyMetadata(
            key_id=key_id,
            key_type="chunk_dek",
            version=KeyVersion(key_id=key_id, version=1),
            policy_id=policy_id,
            status="active",
            resource_id=chunk.chunk_id,
        )
        record = self._wrap(metadata, secrets.token_bytes(self._dek_size))
        self._keys.create(record)
        return record.as_encryption_key()

    def release_key(self, key_id: str, authorization: AuthorizationGrant) -> bytes:
        record = self._keys.get(key_id)
        self._require_release_authorization(record, authorization)
        return self._unwrap(record)

    def authorize_key_access(self, key_id: str, authorization: AuthorizationGrant) -> None:
        """Validate KMA lifecycle and policy authorization without releasing a DEK."""
        record = self._keys.get(key_id)
        self._require_release_authorization(record, authorization)

    def rotate_key(self, key_id: str, authorization: AuthorizationGrant) -> EncryptionKey:
        record = self._keys.get(key_id)
        self._require_release_authorization(record, authorization)
        dek = self._unwrap(record)
        version = record.metadata.version.version + 1
        metadata = replace(
            record.metadata,
            version=KeyVersion(key_id=key_id, version=version),
        )
        rotated = self._wrap(metadata, dek)
        self._keys.replace(rotated)
        return rotated.as_encryption_key()

    def revoke_key(self, key_id: str, reason: str) -> None:
        if not reason.strip():
            raise KeyManagementError("Key revocation reason is required.")
        record = self._keys.get(key_id)
        metadata = replace(
            record.metadata,
            status="revoked",
            version=replace(record.metadata.version, revoked_at=datetime.now(timezone.utc)),
        )
        self._keys.replace(replace(record, metadata=metadata))

    def destroy_key(self, key_id: str, reason: str) -> None:
        if not reason.strip():
            raise KeyManagementError("Key destruction reason is required.")
        record = self._keys.get(key_id)
        metadata = replace(
            record.metadata,
            status="destroyed",
            version=replace(record.metadata.version, revoked_at=datetime.now(timezone.utc)),
        )
        self._keys.replace(replace(record, metadata=metadata, nonce=None, wrapped_dek=None))

    def _wrap(self, metadata: KeyMetadata, dek: bytes) -> ProtectedKeyRecord:
        root_key_version, root_key = self._master_keys.current_key()
        nonce = secrets.token_bytes(12)
        wrapped_dek = AESGCM(root_key).encrypt(nonce, dek, self._aad(metadata))
        return ProtectedKeyRecord(
            metadata=metadata,
            root_key_version=root_key_version,
            nonce=nonce,
            wrapped_dek=wrapped_dek,
        )

    def _unwrap(self, record: ProtectedKeyRecord) -> bytes:
        if record.nonce is None or record.wrapped_dek is None:
            raise KeyUnavailableError("Protected key material has been destroyed.")
        root_key_version, root_key = self._master_keys.current_key()
        if root_key_version != record.root_key_version:
            raise KeyUnavailableError("Required root-key version is unavailable.")
        try:
            return AESGCM(root_key).decrypt(record.nonce, record.wrapped_dek, self._aad(record.metadata))
        except Exception as exc:
            raise KeyUnavailableError("Protected key material cannot be authenticated.") from exc

    @staticmethod
    def _aad(metadata: KeyMetadata) -> bytes:
        return (
            f"{metadata.key_id}:{metadata.version.version}:{metadata.policy_id or ''}"
        ).encode("utf-8")

    def _require_release_authorization(self, record: ProtectedKeyRecord, authorization: AuthorizationGrant) -> None:
        if record.metadata.status != "active":
            raise KeyUnavailableError("Key is revoked or destroyed.")
        if not isinstance(authorization, AuthorizationGrant):
            raise AuthorizationDeniedError("KMA key release requires a PEP authorization capability.")
        self._grant_issuer.verify(authorization)
        if authorization.policy_id != record.metadata.policy_id:
            raise AuthorizationDeniedError("KMA decision does not authorize this key policy.")
        if authorization.resource_id != record.metadata.resource_id:
            raise AuthorizationDeniedError("KMA capability does not authorize this resource.")
