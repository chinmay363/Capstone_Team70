"""AES-GCM encrypted chunk storage without plaintext content persistence."""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from hp_rag.core.models import (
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
from hp_rag.audit import ObservabilityService
from hp_rag.core.exceptions import EncryptionError, ResourceNotFoundError
from hp_rag.core.protocols import AttributeBasedEncryptionProvider
from hp_rag.key_management.service import KeyManagementService
from hp_rag.security.encryption.policy_translation import CPABEPolicyTranslator
from hp_rag.policy.capabilities import AuthorizationGrant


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
    descriptive_metadata: Mapping[str, str] = field(default_factory=dict)
    source_security_metadata: Mapping[str, str] = field(default_factory=dict)
    access_labels: frozenset[str] = field(default_factory=frozenset)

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
            descriptive_metadata=dict(chunk.descriptive_metadata),
            source_security_metadata=dict(chunk.source_security_metadata),
            access_labels=frozenset(chunk.access_labels),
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
            descriptive_metadata=dict(self.descriptive_metadata),
            source_security_metadata=dict(self.source_security_metadata),
            access_labels=frozenset(self.access_labels),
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

    @abstractmethod
    def delete(self, chunk_id: str) -> bool:
        """Delete one encrypted record and report whether it existed."""

    @abstractmethod
    def iter_metadata(self) -> tuple[ProtectedChunkMetadata, ...]:
        """Return non-content metadata needed for lifecycle administration."""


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

    def delete(self, chunk_id: str) -> bool:
        with self._lock:
            return self._records.pop(chunk_id, None) is not None

    def iter_metadata(self) -> tuple[ProtectedChunkMetadata, ...]:
        with self._lock:
            return tuple(record.metadata for record in self._records.values())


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

    def delete(self, chunk_id: str) -> bool:
        with self._lock:
            records = self._read()
            if chunk_id not in records:
                return False
            del records[chunk_id]
            self._write(records)
            return True

    def iter_metadata(self) -> tuple[ProtectedChunkMetadata, ...]:
        with self._lock:
            return tuple(record.metadata for record in self._read().values())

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
                "descriptive_metadata": dict(metadata.descriptive_metadata),
                "source_security_metadata": dict(metadata.source_security_metadata),
                "access_labels": sorted(metadata.access_labels),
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
            descriptive_metadata=FileEncryptedChunkRepository._string_mapping(data.get("descriptive_metadata", {})),
            source_security_metadata=FileEncryptedChunkRepository._string_mapping(data.get("source_security_metadata", {})),
            access_labels=frozenset(str(item) for item in data.get("access_labels", ())),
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

    @staticmethod
    def _string_mapping(value: object) -> dict[str, str]:
        if not isinstance(value, dict) or any(not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()):
            raise ValueError("Protected metadata mappings must contain strings.")
        return dict(value)


class MinioEncryptedChunkRepository(EncryptedChunkRepository):
    """MinIO-backed repository for encrypted HP-RAG chunk records only."""

    def __init__(self, client: object, bucket: str, prefix: str = "chunks") -> None:
        if not bucket.strip():
            raise EncryptionError("A MinIO bucket is required for encrypted chunk storage.")
        self._client = client
        self._bucket = bucket
        self._prefix = prefix.strip("/")

    def create(self, record: EncryptedChunkRecord) -> None:
        object_name = self._object_name(record.metadata.chunk_id)
        if self._exists(object_name):
            raise EncryptionError("Encrypted chunk already exists.")
        payload = json.dumps(FileEncryptedChunkRepository._serialize(record), sort_keys=True).encode("utf-8")
        try:
            self._client.put_object(
                self._bucket,
                object_name,
                io.BytesIO(payload),
                len(payload),
                content_type="application/json",
            )
        except Exception as exc:
            raise EncryptionError("MinIO encrypted chunk storage is unavailable.") from exc

    def get(self, chunk_id: str) -> EncryptedChunkRecord:
        response = None
        try:
            response = self._client.get_object(self._bucket, self._object_name(chunk_id))
            payload = response.read()
            return FileEncryptedChunkRepository._deserialize(json.loads(payload.decode("utf-8")))
        except Exception as exc:
            raise ResourceNotFoundError("Encrypted chunk was not found or MinIO is unavailable.") from exc
        finally:
            if response is not None:
                close = getattr(response, "close", None)
                release = getattr(response, "release_conn", None)
                if callable(close):
                    close()
                if callable(release):
                    release()

    def delete(self, chunk_id: str) -> bool:
        object_name = self._object_name(chunk_id)
        if not self._exists(object_name):
            return False
        try:
            self._client.remove_object(self._bucket, object_name)
        except Exception as exc:
            raise EncryptionError("MinIO encrypted chunk deletion is unavailable.") from exc
        return True

    def iter_metadata(self) -> tuple[ProtectedChunkMetadata, ...]:
        try:
            objects = self._client.list_objects(self._bucket, prefix=(f"{self._prefix}/" if self._prefix else ""), recursive=True)
        except Exception as exc:
            raise EncryptionError("MinIO encrypted chunk metadata is unavailable.") from exc
        metadata: list[ProtectedChunkMetadata] = []
        for item in objects:
            object_name = getattr(item, "object_name", None)
            if not isinstance(object_name, str) or not object_name.endswith(".json"):
                continue
            response = None
            try:
                response = self._client.get_object(self._bucket, object_name)
                payload = response.read()
                metadata.append(FileEncryptedChunkRepository._deserialize(json.loads(payload.decode("utf-8"))).metadata)
            except Exception as exc:
                raise EncryptionError("MinIO encrypted chunk metadata could not be read safely.") from exc
            finally:
                if response is not None:
                    close = getattr(response, "close", None)
                    release = getattr(response, "release_conn", None)
                    if callable(close):
                        close()
                    if callable(release):
                        release()
        return tuple(metadata)

    def _exists(self, object_name: str) -> bool:
        try:
            self._client.stat_object(self._bucket, object_name)
            return True
        except Exception as exc:
            code = getattr(exc, "code", "")
            if code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
                return False
            if "not exist" in str(exc).lower() or "not found" in str(exc).lower():
                return False
            raise EncryptionError("Unable to verify MinIO encrypted chunk storage.") from exc

    def _object_name(self, chunk_id: str) -> str:
        encoded = base64.urlsafe_b64encode(chunk_id.encode("utf-8")).decode("ascii").rstrip("=")
        return f"{self._prefix}/{encoded}.json" if self._prefix else f"{encoded}.json"


class EncryptedChunkStorageService:
    """Encrypts chunks with AES-GCM and optionally CP-ABE-protected DEK envelopes."""

    def __init__(
        self,
        kma: KeyManagementService,
        repository: EncryptedChunkRepository,
        abe_provider: AttributeBasedEncryptionProvider | None = None,
        cpabe_translator: CPABEPolicyTranslator | None = None,
        protected_mode: bool = False,
        observability: ObservabilityService | None = None,
    ):
        self._kma = kma
        self._repository = repository
        self._abe_provider = abe_provider
        self._cpabe_translator = cpabe_translator
        self._protected_mode = protected_mode
        self._observability = observability
        if protected_mode and (abe_provider is None or cpabe_translator is None):
            raise EncryptionError("Protected HP-RAG storage requires real CP-ABE provider and policy translator.")

    def encrypt_and_store(
        self,
        chunk: DocumentChunk,
        authorization: AuthorizationGrant,
    ) -> EncryptedChunkRecord:
        key_id: str | None = None
        try:
            if not chunk.access_policy_id:
                raise EncryptionError("Chunk policy assignment is required before encryption.")
            if self._abe_provider is not None and self._cpabe_translator is None:
                raise EncryptionError("A CP-ABE policy translator is required when an ABE provider is configured.")
            key = self._kma.create_chunk_key(chunk, chunk.access_policy_id)
            key_id = key.metadata.key_id
            dek = self._kma.release_key(key.metadata.key_id, authorization)
            metadata = ProtectedChunkMetadata.from_chunk(
                chunk,
                key.metadata.key_id,
                key.metadata.version.version,
            )
            nonce = secrets.token_bytes(12)
            ciphertext = AESGCM(dek).encrypt(nonce, chunk.content.encode("utf-8"), self._aad(metadata))
            abe_policy = self._cpabe_translator.expression_for(chunk) if self._cpabe_translator is not None else None
            protected_dek = self._abe_provider.protect_dek(dek, abe_policy) if self._abe_provider is not None else None
            record = EncryptedChunkRecord(
                metadata=metadata,
                nonce=nonce,
                ciphertext=ciphertext,
                abe_protected_dek=protected_dek,
                abe_policy=abe_policy,
                abe_provider=(type(self._abe_provider).__name__ if self._abe_provider is not None else None),
            )
            self._repository.create(record)
        except Exception as exc:
            # A repository/ABE failure must not leave a usable orphan DEK.
            # This cleanup contains no plaintext or key material and is safe
            # to repeat if the KMA operation itself partially succeeded.
            if key_id is not None:
                try:
                    self._kma.revoke_key(key_id, "ingestion_failure")
                    self._kma.destroy_key(key_id, "ingestion_failure")
                except Exception:
                    pass
            self._record("DOCUMENT_INGESTED", "failure", actor_id=getattr(authorization, "subject_id", None), resource_id=chunk.chunk_id, error_type=type(exc).__name__)
            raise
        self._record("DOCUMENT_INGESTED", "success", resource_id=chunk.chunk_id, metadata={"dataset": chunk.dataset, "policy_id": chunk.access_policy_id, "version": chunk.version})
        return record

    def decrypt(self, chunk_id: str, authorization: AuthorizationGrant) -> DocumentChunk:
        record = self._repository.get(chunk_id)
        if record.abe_protected_dek is not None:
            raise EncryptionError("CP-ABE-protected chunks require attribute-based decryption.")
        return self._decrypt_without_abe(record, authorization)

    def decrypt_with_attributes(self, chunk_id: str, authorization: AuthorizationGrant) -> DocumentChunk:
        """Decrypt an ABE envelope using attributes bound to a PEP capability."""
        record = self._repository.get(chunk_id)
        return self._decrypt_with_attributes(record, authorization)

    def authorization_resource(self, chunk_id: str) -> DocumentChunk:
        """Return only non-content metadata for PIP/PDP/PEP evaluation."""
        return self._repository.get(chunk_id).metadata.restore("")

    def metadata_for_document(self, document_id: str) -> tuple[ProtectedChunkMetadata, ...]:
        """Identify a document's encrypted chunks using non-content metadata only."""
        return tuple(metadata for metadata in self._repository.iter_metadata() if metadata.document_id == document_id)

    def list_metadata(self) -> tuple[ProtectedChunkMetadata, ...]:
        """Return non-content metadata for a separately authorized admin service."""
        return self._repository.iter_metadata()

    def delete_encrypted_chunk(self, chunk_id: str) -> bool:
        """Remove a ciphertext record after its key has been revoked."""
        return self._repository.delete(chunk_id)

    def has_policy_reference(self, policy_id: str) -> bool:
        """Determine whether a policy remains assigned to any encrypted record."""
        return any(metadata.access_policy_id == policy_id for metadata in self._repository.iter_metadata())

    def decrypt_authorized(self, chunk_id: str, authorization: AuthorizationGrant) -> DocumentChunk:
        """Decrypt after a PEP grant, selecting the record's required envelope path."""
        try:
            record = self._repository.get(chunk_id)
            if record.abe_protected_dek is not None:
                chunk = self._decrypt_with_attributes(record, authorization)
            elif self._protected_mode:
                raise EncryptionError("Protected HP-RAG records require a CP-ABE-protected DEK envelope.")
            else:
                chunk = self._decrypt_without_abe(record, authorization)
        except Exception as exc:
            self._record("CONTEXT_DECRYPTED", "failure", actor_id=getattr(authorization, "subject_id", None), resource_id=chunk_id, error_type=type(exc).__name__)
            raise
        self._record("CONTEXT_DECRYPTED", "success", actor_id=authorization.subject_id, resource_id=chunk.chunk_id, metadata={"dataset": chunk.dataset, "policy_id": authorization.policy_id, "version": chunk.version})
        return chunk

    def _record(
        self,
        event_type: str,
        outcome: str,
        *,
        actor_id: str | None = None,
        resource_id: str | None = None,
        metadata: dict[str, str | int | None] | None = None,
        error_type: str | None = None,
    ) -> None:
        if self._observability is not None:
            details = dict(metadata or {})
            if error_type:
                details["error_type"] = error_type
            self._observability.record(event_type, service="storage", outcome=outcome, actor_id=actor_id, resource_id=resource_id, metadata=details)

    def _decrypt_without_abe(self, record: EncryptedChunkRecord, authorization: AuthorizationGrant) -> DocumentChunk:
        dek = self._kma.release_key(record.metadata.encryption_key_id, authorization)
        return self._decrypt_record(record, dek)

    def _decrypt_with_attributes(self, record: EncryptedChunkRecord, authorization: AuthorizationGrant) -> DocumentChunk:
        """Decrypt one record through CP-ABE attributes bound to a PEP capability."""
        if self._abe_provider is None or self._cpabe_translator is None or record.abe_protected_dek is None:
            raise EncryptionError("The requested chunk does not have an ABE-protected DEK envelope.")
        self._kma.authorize_key_access(record.metadata.encryption_key_id, authorization)
        user_key = self._abe_provider.issue_user_key(
            authorization.subject_id,
            self._cpabe_translator.attributes_for(authorization),
        )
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
