"""Persistence boundary for wrapped DEKs and non-secret KMA metadata."""

from __future__ import annotations

import base64
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock

from hp_rag.core.models import EncryptionKey, KeyMetadata, KeyVersion
from hp_rag.core.exceptions import KeyUnavailableError


@dataclass(frozen=True, slots=True)
class ProtectedKeyRecord:
    metadata: KeyMetadata
    root_key_version: int
    nonce: bytes | None
    wrapped_dek: bytes | None

    def as_encryption_key(self) -> EncryptionKey:
        version = self.metadata.version.version
        return EncryptionKey(
            metadata=self.metadata,
            protected_material_reference=f"kma://keys/{self.metadata.key_id}/versions/{version}",
        )


class ProtectedKeyRepository(ABC):
    """Stores wrapped DEKs separately from document and vector storage."""

    @abstractmethod
    def create(self, record: ProtectedKeyRecord) -> None:
        """Store a newly created protected key record."""

    @abstractmethod
    def get(self, key_id: str) -> ProtectedKeyRecord:
        """Return the latest record for a key identifier."""

    @abstractmethod
    def replace(self, record: ProtectedKeyRecord) -> None:
        """Persist an updated key version or lifecycle state."""


class InMemoryProtectedKeyRepository(ProtectedKeyRepository):
    """Deterministic protected-key repository for unit tests and local demos."""

    def __init__(self) -> None:
        self._records: dict[str, ProtectedKeyRecord] = {}
        self._lock = RLock()

    def create(self, record: ProtectedKeyRecord) -> None:
        with self._lock:
            key_id = record.metadata.key_id
            if key_id in self._records:
                raise KeyUnavailableError("Key identifier already exists.")
            self._records[key_id] = record

    def get(self, key_id: str) -> ProtectedKeyRecord:
        with self._lock:
            try:
                return self._records[key_id]
            except KeyError as exc:
                raise KeyUnavailableError("Key material is unavailable.") from exc

    def replace(self, record: ProtectedKeyRecord) -> None:
        with self._lock:
            if record.metadata.key_id not in self._records:
                raise KeyUnavailableError("Key material is unavailable.")
            self._records[record.metadata.key_id] = record


class FileProtectedKeyRepository(ProtectedKeyRepository):
    """JSON-backed local repository for wrapped DEKs only.

    The root key is not stored here. This format is for a local prototype and
    must be replaced by a transactional protected store in a production setup.
    """

    def __init__(self, path: Path):
        self._path = path
        self._lock = RLock()

    def create(self, record: ProtectedKeyRecord) -> None:
        with self._lock:
            records = self._read()
            key_id = record.metadata.key_id
            if key_id in records:
                raise KeyUnavailableError("Key identifier already exists.")
            records[key_id] = record
            self._write(records)

    def get(self, key_id: str) -> ProtectedKeyRecord:
        with self._lock:
            try:
                return self._read()[key_id]
            except KeyError as exc:
                raise KeyUnavailableError("Key material is unavailable.") from exc

    def replace(self, record: ProtectedKeyRecord) -> None:
        with self._lock:
            records = self._read()
            if record.metadata.key_id not in records:
                raise KeyUnavailableError("Key material is unavailable.")
            records[record.metadata.key_id] = record
            self._write(records)

    def _read(self) -> dict[str, ProtectedKeyRecord]:
        if not self._path.exists():
            return {}
        raw_records = json.loads(self._path.read_text(encoding="utf-8"))
        return {key_id: self._deserialize(value) for key_id, value in raw_records.items()}

    def _write(self, records: dict[str, ProtectedKeyRecord]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self._path.with_suffix(".tmp")
        data = {key_id: self._serialize(record) for key_id, record in records.items()}
        temporary_path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(temporary_path, self._path)

    @staticmethod
    def _serialize(record: ProtectedKeyRecord) -> dict[str, object]:
        metadata = record.metadata
        version = metadata.version
        return {
            "key_type": metadata.key_type,
            "policy_id": metadata.policy_id,
            "resource_id": metadata.resource_id,
            "status": metadata.status,
            "version": {
                "created_at": version.created_at.isoformat(),
                "key_id": version.key_id,
                "revoked_at": version.revoked_at.isoformat() if version.revoked_at else None,
                "version": version.version,
            },
            "root_key_version": record.root_key_version,
            "nonce": base64.b64encode(record.nonce).decode("ascii") if record.nonce else None,
            "wrapped_dek": base64.b64encode(record.wrapped_dek).decode("ascii") if record.wrapped_dek else None,
        }

    @staticmethod
    def _deserialize(value: dict[str, object]) -> ProtectedKeyRecord:
        version_data = value["version"]
        if not isinstance(version_data, dict):
            raise KeyUnavailableError("Protected key record is malformed.")
        key_version = KeyVersion(
            key_id=str(version_data["key_id"]),
            version=int(version_data["version"]),
            created_at=datetime.fromisoformat(str(version_data["created_at"])),
            revoked_at=(
                datetime.fromisoformat(str(version_data["revoked_at"]))
                if version_data.get("revoked_at")
                else None
            ),
        )
        metadata = KeyMetadata(
            key_id=key_version.key_id,
            key_type=str(value["key_type"]),
            version=key_version,
            policy_id=str(value["policy_id"]) if value.get("policy_id") else None,
            status=str(value["status"]),
            resource_id=str(value.get("resource_id") or ""),
        )
        nonce = value.get("nonce")
        wrapped_dek = value.get("wrapped_dek")
        return ProtectedKeyRecord(
            metadata=metadata,
            root_key_version=int(value["root_key_version"]),
            nonce=base64.b64decode(str(nonce)) if nonce else None,
            wrapped_dek=base64.b64decode(str(wrapped_dek)) if wrapped_dek else None,
        )
