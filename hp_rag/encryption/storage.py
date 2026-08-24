"""AES-GCM encrypted chunk storage without plaintext content persistence."""

from __future__ import annotations

import base64
import json
import os
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from hp_rag.domain.models import (
    ClearanceLevel,
    DataClassificationResult,
    DocumentChunk,
    LifecycleStatus,
    PIIFinding,
    PIIStatus,
    PolicyDecision,
    PrivacyLevel,
    SensitivityClassification,
    SensitivityLevel,
)
from hp_rag.exceptions import EncryptionError, ResourceNotFoundError
from hp_rag.interfaces.providers import AttributeBasedEncryptionProvider
from hp_rag.kma.service import KeyManagementService


@dataclass(frozen=True, slots=True)
class ProtectedChunkMetadata:
    """Non-content chunk attributes that remain available for authorization."""

    dataset: str
    document_id: str
    chunk_id: str
    chunk_index: int
    classification: DataClassificationResult | None
    required_clearance: ClearanceLevel | None
    allowed_roles: frozenset[str]
    allowed_departments: frozenset[str]
    purpose: str | None
    access_policy_id: str | None
    retention_policy: str | None
    lifecycle_status: LifecycleStatus
    encryption_key_id: str
    encryption_key_version: int
    version: int

    @classmethod
    def from_chunk(cls, chunk: DocumentChunk, key_id: str, key_version: int) -> "ProtectedChunkMetadata":
        return cls(
            dataset=chunk.dataset,
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            classification=chunk.classification,
            required_clearance=chunk.required_clearance,
            allowed_roles=chunk.allowed_roles,
            allowed_departments=chunk.allowed_departments,
            purpose=chunk.purpose,
            access_policy_id=chunk.access_policy_id,
            retention_policy=chunk.retention_policy,
            lifecycle_status=chunk.lifecycle_status,
            encryption_key_id=key_id,
            encryption_key_version=key_version,
            version=chunk.version,
        )

    def restore(self, content: str) -> DocumentChunk:
        return DocumentChunk(
            dataset=self.dataset,
            document_id=self.document_id,
            chunk_id=self.chunk_id,
            chunk_index=self.chunk_index,
            content=content,
            classification=self.classification,
            required_clearance=self.required_clearance,
            allowed_roles=self.allowed_roles,
            allowed_departments=self.allowed_departments,
            purpose=self.purpose,
            access_policy_id=self.access_policy_id,
            retention_policy=self.retention_policy,
            lifecycle_status=self.lifecycle_status,
            encryption_key_id=self.encryption_key_id,
            encryption_key_version=self.encryption_key_version,
            version=self.version,
        )


@dataclass(frozen=True, slots=True)
class EncryptedChunkRecord:
    metadata: ProtectedChunkMetadata
    nonce: bytes
    ciphertext: bytes
    abe_protected_dek: bytes | None = None
    abe_policy: str | None = None
    abe_provider: str | None = None


class EncryptedChunkRepository(ABC):
    """Persists encrypted chunk records independently from the KMA."""

    @abstractmethod
    def create(self, record: EncryptedChunkRecord) -> None:
        """Persist an encrypted record with no plaintext content field."""

    @abstractmethod
    def get(self, chunk_id: str) -> EncryptedChunkRecord:
        """Return one encrypted record."""


class InMemoryEncryptedChunkRepository(EncryptedChunkRepository):
    """In-memory encrypted storage for tests and local demonstrations."""

    def __init__(self) -> None:
        self._records: dict[str, EncryptedChunkRecord] = {}
        self._lock = RLock()

    def create(self, record: EncryptedChunkRecord) -> None:
        with self._lock:
            chunk_id = record.metadata.chunk_id
            if chunk_id in self._records:
                raise EncryptionError("Encrypted chunk already exists.")
            self._records[chunk_id] = record

    def get(self, chunk_id: str) -> EncryptedChunkRecord:
        with self._lock:
            try:
                return self._records[chunk_id]
            except KeyError as exc:
                raise ResourceNotFoundError("Encrypted chunk was not found.") from exc


class FileEncryptedChunkRepository(EncryptedChunkRepository):
    """JSON-backed local encrypted-chunk repository for prototype storage."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = RLock()

    def create(self, record: EncryptedChunkRecord) -> None:
        with self._lock:
            records = self._read()
            chunk_id = record.metadata.chunk_id
            if chunk_id in records:
                raise EncryptionError("Encrypted chunk already exists.")
            records[chunk_id] = record
            self._write(records)

    def get(self, chunk_id: str) -> EncryptedChunkRecord:
        with self._lock:
            try:
                return self._read()[chunk_id]
            except KeyError as exc:
                raise ResourceNotFoundError("Encrypted chunk was not found.") from exc

    def _read(self) -> dict[str, EncryptedChunkRecord]:
        if not self._path.exists():
            return {}
        data = json.loads(self._path.read_text(encoding="utf-8"))
        return {chunk_id: self._deserialize(value) for chunk_id, value in data.items()}

    def _write(self, records: dict[str, EncryptedChunkRecord]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self._path.with_suffix(".tmp")
        data = {chunk_id: self._serialize(record) for chunk_id, record in records.items()}
        temporary_path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(temporary_path, self._path)

    @staticmethod
    def _serialize(record: EncryptedChunkRecord) -> dict[str, Any]:
        metadata = record.metadata
        classification = metadata.classification
        return {
            "metadata": {
                "dataset": metadata.dataset,
                "document_id": metadata.document_id,
                "chunk_id": metadata.chunk_id,
                "chunk_index": metadata.chunk_index,
                "classification": (
                    {
                        "pii_status": classification.pii_status.value,
                        "pii_findings": [
                            {
                                "category": finding.category,
                                "confidence": finding.confidence,
                                "detector": finding.detector,
                                "start": finding.start,
                                "end": finding.end,
                                "value_reference": finding.value_reference,
                            }
                            for finding in classification.pii_findings
                        ],
                        "sensitivity": {
                            "level": classification.sensitivity.level.value,
                            "rationale": classification.sensitivity.rationale,
                            "classifier": classification.sensitivity.classifier,
                        },
                        "privacy_level": classification.privacy_level.value,
                    }
                    if classification
                    else None
                ),
                "required_clearance": metadata.required_clearance.name if metadata.required_clearance is not None else None,
                "allowed_roles": sorted(metadata.allowed_roles),
                "allowed_departments": sorted(metadata.allowed_departments),
                "purpose": metadata.purpose,
                "access_policy_id": metadata.access_policy_id,
                "retention_policy": metadata.retention_policy,
                "lifecycle_status": metadata.lifecycle_status.value,
                "encryption_key_id": metadata.encryption_key_id,
                "encryption_key_version": metadata.encryption_key_version,
                "version": metadata.version,
            },
            "nonce": base64.b64encode(record.nonce).decode("ascii"),
            "ciphertext": base64.b64encode(record.ciphertext).decode("ascii"),
            "abe_protected_dek": (
                base64.b64encode(record.abe_protected_dek).decode("ascii")
                if record.abe_protected_dek is not None
                else None
            ),
            "abe_policy": record.abe_policy,
            "abe_provider": record.abe_provider,
        }

    @staticmethod
    def _deserialize(value: dict[str, Any]) -> EncryptedChunkRecord:
        data = value["metadata"]
        classification_data = data.get("classification")
        classification = None
        if classification_data is not None:
            classification = DataClassificationResult(
                pii_status=PIIStatus(classification_data["pii_status"]),
                pii_findings=tuple(
                    PIIFinding(
                        category=finding["category"],
                        confidence=float(finding["confidence"]),
                        detector=finding["detector"],
                        start=finding.get("start"),
                        end=finding.get("end"),
                        value_reference=finding.get("value_reference"),
                    )
                    for finding in classification_data["pii_findings"]
                ),
                sensitivity=SensitivityClassification(
                    level=SensitivityLevel(classification_data["sensitivity"]["level"]),
                    rationale=classification_data["sensitivity"]["rationale"],
                    classifier=classification_data["sensitivity"]["classifier"],
                ),
                privacy_level=PrivacyLevel(classification_data["privacy_level"]),
            )
        metadata = ProtectedChunkMetadata(
            dataset=data["dataset"],
            document_id=data["document_id"],
            chunk_id=data["chunk_id"],
            chunk_index=int(data["chunk_index"]),
            classification=classification,
            required_clearance=ClearanceLevel[data["required_clearance"]] if data["required_clearance"] else None,
            allowed_roles=frozenset(data["allowed_roles"]),
            allowed_departments=frozenset(data["allowed_departments"]),
            purpose=data["purpose"],
            access_policy_id=data["access_policy_id"],
            retention_policy=data["retention_policy"],
            lifecycle_status=LifecycleStatus(data["lifecycle_status"]),
            encryption_key_id=data["encryption_key_id"],
            encryption_key_version=int(data["encryption_key_version"]),
            version=int(data["version"]),
        )
        return EncryptedChunkRecord(
            metadata=metadata,
            nonce=base64.b64decode(value["nonce"]),
            ciphertext=base64.b64decode(value["ciphertext"]),
            abe_protected_dek=(
                base64.b64decode(value["abe_protected_dek"])
                if value.get("abe_protected_dek")
                else None
            ),
            abe_policy=value.get("abe_policy"),
            abe_provider=value.get("abe_provider"),
        )


class EncryptedChunkStorageService:
    """Encrypts chunks with AES-GCM and optionally CP-ABE-protected DEK envelopes."""

    def __init__(
        self,
        kma: KeyManagementService,
        repository: EncryptedChunkRepository,
        abe_provider: AttributeBasedEncryptionProvider | None = None,
    ):
        self._kma = kma
        self._repository = repository
        self._abe_provider = abe_provider

    def encrypt_and_store(
        self,
        chunk: DocumentChunk,
        decision: PolicyDecision,
        abe_policy: str | None = None,
    ) -> EncryptedChunkRecord:
        if not chunk.access_policy_id:
            raise EncryptionError("Chunk policy assignment is required before encryption.")
        if self._abe_provider is not None and not abe_policy:
            raise EncryptionError("A CP-ABE policy is required when an ABE provider is configured.")
        key = self._kma.create_chunk_key(chunk, chunk.access_policy_id)
        dek = self._kma.release_key(key.metadata.key_id, decision)
        metadata = ProtectedChunkMetadata.from_chunk(
            chunk,
            key.metadata.key_id,
            key.metadata.version.version,
        )
        nonce = secrets.token_bytes(12)
        try:
            ciphertext = AESGCM(dek).encrypt(nonce, chunk.content.encode("utf-8"), self._aad(metadata))
        except Exception as exc:
            raise EncryptionError("Chunk encryption failed.") from exc
        protected_dek = (
            self._abe_provider.protect_dek(dek, abe_policy)
            if self._abe_provider is not None and abe_policy is not None
            else None
        )
        record = EncryptedChunkRecord(
            metadata=metadata,
            nonce=nonce,
            ciphertext=ciphertext,
            abe_protected_dek=protected_dek,
            abe_policy=abe_policy,
            abe_provider=(type(self._abe_provider).__name__ if self._abe_provider is not None else None),
        )
        self._repository.create(record)
        return record

    def decrypt(self, chunk_id: str, decision: PolicyDecision) -> DocumentChunk:
        record = self._repository.get(chunk_id)
        if record.abe_protected_dek is not None:
            raise EncryptionError("CP-ABE-protected chunks require attribute-based decryption.")
        dek = self._kma.release_key(record.metadata.encryption_key_id, decision)
        return self._decrypt_record(record, dek)

    def decrypt_with_attributes(
        self,
        chunk_id: str,
        decision: PolicyDecision,
        principal_id: str,
        attributes: tuple[str, ...],
    ) -> DocumentChunk:
        """Decrypt an ABE envelope after KMA confirms the requesting policy."""
        record = self._repository.get(chunk_id)
        if self._abe_provider is None or record.abe_protected_dek is None:
            raise EncryptionError("The requested chunk does not have an ABE-protected DEK envelope.")
        self._kma.authorize_key_access(record.metadata.encryption_key_id, decision)
        user_key = self._abe_provider.issue_user_key(principal_id, attributes)
        dek = self._abe_provider.recover_dek(record.abe_protected_dek, user_key)
        return self._decrypt_record(record, dek)

    def _decrypt_record(self, record: EncryptedChunkRecord, dek: bytes) -> DocumentChunk:
        try:
            plaintext = AESGCM(dek).decrypt(record.nonce, record.ciphertext, self._aad(record.metadata))
        except InvalidTag as exc:
            raise EncryptionError("Encrypted chunk authentication failed.") from exc
        except Exception as exc:
            raise EncryptionError("Encrypted chunk decryption failed.") from exc
        return record.metadata.restore(plaintext.decode("utf-8"))

    @staticmethod
    def _aad(metadata: ProtectedChunkMetadata) -> bytes:
        return (
            f"{metadata.dataset}:{metadata.document_id}:{metadata.chunk_id}:"
            f"{metadata.encryption_key_id}:{metadata.encryption_key_version}:"
            f"{metadata.access_policy_id or ''}"
        ).encode("utf-8")
