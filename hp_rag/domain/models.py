"""Stable domain model for the HP-RAG security and data-processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, IntEnum
from typing import Any, Mapping, Sequence
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ClearanceLevel(IntEnum):
    """Ordered clearances used only by the policy layer."""

    L0 = 0
    L1 = 1
    L2 = 2
    L3 = 3
    L4 = 4


class SensitivityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PrivacyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PIIStatus(str, Enum):
    NONE_DETECTED = "none_detected"
    POSSIBLE = "possible"
    DETECTED = "detected"


class LifecycleStatus(str, Enum):
    ACTIVE = "active"
    PENDING_DELETION = "pending_deletion"
    DELETED = "deleted"


class DecisionEffect(str, Enum):
    ALLOW = "allow"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class UserAttribute:
    name: str
    value: str | tuple[str, ...]
    source: str = "iam"


@dataclass(frozen=True, slots=True)
class Role:
    name: str
    description: str = ""


@dataclass(frozen=True, slots=True)
class User:
    user_id: str
    role: Role
    department: str
    clearance_level: ClearanceLevel
    dataset_scope: frozenset[str]
    purpose: str
    status: str
    attributes: tuple[UserAttribute, ...] = ()

    @property
    def is_active(self) -> bool:
        return self.status.lower() == "active"

    def attribute_map(self) -> dict[str, str | tuple[str, ...]]:
        result: dict[str, str | tuple[str, ...]] = {
            "user_id": self.user_id,
            "role": self.role.name,
            "department": self.department,
            "clearance_level": self.clearance_level.name,
            "dataset_scope": tuple(sorted(self.dataset_scope)),
            "purpose": self.purpose,
            "status": self.status,
        }
        result.update({attribute.name: attribute.value for attribute in self.attributes})
        return result


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    source_reference: str
    version: str | None = None


@dataclass(frozen=True, slots=True)
class Document:
    dataset: str
    document_id: str
    source_reference: str
    content: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    version: int = 1

    def __post_init__(self) -> None:
        if not self.dataset or not self.document_id or not self.source_reference:
            raise ValueError("Document dataset, document_id, and source_reference are required.")


@dataclass(frozen=True, slots=True)
class PIIFinding:
    category: str
    confidence: float
    detector: str
    start: int | None = None
    end: int | None = None
    value_reference: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("PII confidence must be between 0 and 1.")


@dataclass(frozen=True, slots=True)
class SensitivityClassification:
    level: SensitivityLevel
    rationale: str
    classifier: str


@dataclass(frozen=True, slots=True)
class DataClassificationResult:
    pii_status: PIIStatus
    pii_findings: tuple[PIIFinding, ...]
    sensitivity: SensitivityClassification
    privacy_level: PrivacyLevel


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    dataset: str
    document_id: str
    chunk_id: str
    chunk_index: int
    content: str
    classification: DataClassificationResult | None = None
    required_clearance: ClearanceLevel | None = None
    allowed_roles: frozenset[str] = field(default_factory=frozenset)
    allowed_departments: frozenset[str] = field(default_factory=frozenset)
    purpose: str | None = None
    access_policy_id: str | None = None
    retention_policy: str | None = None
    lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE
    encryption_key_id: str | None = None
    encryption_key_version: int | None = None
    embedding_id: str | None = None
    vector_id: str | None = None
    version: int = 1

    def __post_init__(self) -> None:
        if not self.dataset or not self.document_id or not self.chunk_id:
            raise ValueError("DocumentChunk dataset, document_id, and chunk_id are required.")
        if self.chunk_index < 0:
            raise ValueError("DocumentChunk chunk_index cannot be negative.")


@dataclass(frozen=True, slots=True)
class PolicyRule:
    field: str
    operator: str
    expected_value: str | int | tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Policy:
    policy_id: str
    name: str
    rules: tuple[PolicyRule, ...]
    description: str = ""
    version: int = 1


@dataclass(frozen=True, slots=True)
class PolicyContext:
    user: User
    resource: DocumentChunk
    request_attributes: Mapping[str, str]
    policy: Policy | None = None


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    effect: DecisionEffect
    policy_id: str | None
    reason: str
    evaluated_at: datetime = field(default_factory=utc_now)

    @property
    def is_allowed(self) -> bool:
        return self.effect is DecisionEffect.ALLOW


@dataclass(frozen=True, slots=True)
class KeyVersion:
    key_id: str
    version: int
    created_at: datetime = field(default_factory=utc_now)
    revoked_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class KeyMetadata:
    key_id: str
    key_type: str
    version: KeyVersion
    policy_id: str | None
    status: str
    resource_id: str = ""


@dataclass(frozen=True, slots=True)
class EncryptionKey:
    metadata: KeyMetadata
    protected_material_reference: str


@dataclass(frozen=True, slots=True)
class PrivacyOperation:
    operation_id: str
    operation_type: str
    epsilon: float
    delta: float | None
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class PrivacyBudget:
    budget_id: str
    scope: str
    epsilon_limit: float
    epsilon_consumed: float = 0.0
    delta_limit: float | None = None
    delta_consumed: float = 0.0

    @property
    def epsilon_remaining(self) -> float:
        return self.epsilon_limit - self.epsilon_consumed

    @property
    def delta_remaining(self) -> float | None:
        if self.delta_limit is None:
            return None
        return self.delta_limit - self.delta_consumed


@dataclass(frozen=True, slots=True)
class VectorMetadata:
    vector_id: str
    chunk_id: str
    embedding_model: str
    dimension: int
    dataset: str = ""
    created_at: datetime = field(default_factory=utc_now)
    configuration: Mapping[str, str] = field(default_factory=dict)
    privacy_operation_id: str | None = None


@dataclass(frozen=True, slots=True)
class Embedding:
    metadata: VectorMetadata
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    request_id: str
    user: User
    query: str
    dataset: str
    purpose: str
    top_k: int


@dataclass(frozen=True, slots=True)
class CandidateChunk:
    chunk_id: str
    score: float
    vector_id: str


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    request_id: str
    candidates: tuple[CandidateChunk, ...]
    authorized_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    request_id: str
    user: User
    question: str
    authorized_context: tuple[DocumentChunk, ...]


@dataclass(frozen=True, slots=True)
class ContextCitation:
    """Non-content provenance for one chunk admitted to generation."""

    dataset: str
    document_id: str
    chunk_id: str
    chunk_index: int
    version: int


@dataclass(frozen=True, slots=True)
class GenerationResult:
    request_id: str
    response: str
    model_identifier: str
    privacy_operations: tuple[PrivacyOperation, ...] = ()
    citations: tuple[ContextCitation, ...] = ()


@dataclass(frozen=True, slots=True)
class AuditEvent:
    event_type: str
    actor_id: str | None
    resource_id: str | None
    outcome: str
    event_id: str = field(default_factory=lambda: str(uuid4()))
    occurred_at: datetime = field(default_factory=utc_now)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    previous_hash: str | None = None
    event_hash: str | None = None


@dataclass(frozen=True, slots=True)
class SecurityEvent:
    event_type: str
    severity: str
    subject_reference: str | None
    occurred_at: datetime = field(default_factory=utc_now)
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DeletionRequest:
    request_id: str
    requested_by: str
    dataset: str
    document_id: str
    reason: str
    requested_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class DeletionResult:
    request_id: str
    document_id: str
    deleted_chunk_ids: tuple[str, ...]
    revoked_key_ids: tuple[str, ...]
    destroyed_key_ids: tuple[str, ...] = ()
    completed_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class DeletionVerificationResult:
    request_id: str
    document_id: str
    verified: bool
    checks: Mapping[str, bool]
    verified_at: datetime = field(default_factory=utc_now)
