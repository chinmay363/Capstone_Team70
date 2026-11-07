"""Assigns policy and resource attributes after chunk classification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Mapping

from hp_rag.core.models import ClearanceLevel, DocumentChunk, PIIStatus, Policy, PolicyRule, SensitivityLevel
from hp_rag.core.exceptions import PolicyEvaluationError


@dataclass(frozen=True, slots=True)
class PolicyAssignmentConfiguration:
    """Organization-specific policy defaults supplied to the ingestion pipeline."""

    clearance_by_sensitivity: Mapping[SensitivityLevel, ClearanceLevel]
    allowed_roles: frozenset[str]
    allowed_departments: frozenset[str]
    purpose: str
    retention_policy: str
    # Accessibility labels a document may carry. None accepts any label; a set
    # rejects unknown labels so a typo cannot create a label nobody holds.
    known_labels: frozenset[str] | None = None
    # Label added automatically when the classifier detects PII in a chunk.
    pii_label: str | None = None
    # Labels added automatically per sensitivity level.
    labels_by_sensitivity: Mapping[SensitivityLevel, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.clearance_by_sensitivity) != set(SensitivityLevel):
            raise ValueError("Every sensitivity level requires a clearance mapping.")
        if not self.purpose.strip():
            raise ValueError("Policy purpose is required.")


@dataclass(frozen=True, slots=True)
class PolicyAssignment:
    chunk: DocumentChunk
    policy: Policy


class PolicyAssignmentService:
    """Builds an independently stored policy for each classified chunk."""

    def __init__(self, configuration: PolicyAssignmentConfiguration):
        self._configuration = configuration

    def assign(self, chunk: DocumentChunk) -> PolicyAssignment:
        if chunk.classification is None:
            raise PolicyEvaluationError("Chunk classification is required before policy assignment.")
        attributes = DocumentSecurityAttributes.parse(chunk.source_security_metadata)
        derived_clearance = self._configuration.clearance_by_sensitivity[chunk.classification.sensitivity.level]
        # A document may raise the classifier-derived clearance, never lower it.
        required_clearance = max(derived_clearance, attributes.required_clearance or derived_clearance)
        labels = set(attributes.labels)
        labels |= self._configuration.labels_by_sensitivity.get(chunk.classification.sensitivity.level, frozenset())
        if self._configuration.pii_label and chunk.classification.pii_status is PIIStatus.DETECTED:
            labels.add(self._configuration.pii_label)
        known = self._configuration.known_labels
        if known is not None and not labels <= known:
            raise PolicyEvaluationError("Unknown accessibility label(s): " + ", ".join(sorted(labels - known)) + ".")
        policy_id = f"policy:{chunk.dataset}:{chunk.chunk_id}:v{chunk.version}"
        classified_chunk = replace(
            chunk,
            required_clearance=required_clearance,
            allowed_roles=attributes.allowed_roles or self._configuration.allowed_roles,
            allowed_departments=attributes.allowed_departments or self._configuration.allowed_departments,
            purpose=self._configuration.purpose,
            retention_policy=self._configuration.retention_policy,
            access_policy_id=policy_id,
            access_labels=frozenset(labels),
        )
        policy = Policy(
            policy_id=policy_id,
            name=f"{classified_chunk.dataset} chunk {classified_chunk.chunk_id}",
            rules=(
                PolicyRule("request.dataset", "equals", classified_chunk.dataset),
                PolicyRule("request.purpose", "equals", self._configuration.purpose),
            ),
            description="Chunk-level policy assigned from classified resource attributes.",
            version=classified_chunk.version,
        )
        return PolicyAssignment(chunk=classified_chunk, policy=policy)


@dataclass(frozen=True, slots=True)
class DocumentSecurityAttributes:
    """Access attributes a source record or admin upload attaches to a document.

    Values arrive as strings in ``Document.security_metadata``: either a
    comma-separated list or a Python/JSON-style list such as ``['a', 'b']``.
    """

    allowed_roles: frozenset[str] = frozenset()
    allowed_departments: frozenset[str] = frozenset()
    required_clearance: ClearanceLevel | None = None
    labels: frozenset[str] = frozenset()

    @classmethod
    def parse(cls, metadata: Mapping[str, str]) -> "DocumentSecurityAttributes":
        clearance_text = (metadata.get("required_clearance") or "").strip().upper()
        clearance = None
        if clearance_text:
            if clearance_text.isdigit():
                clearance_text = f"L{clearance_text}"
            try:
                clearance = ClearanceLevel[clearance_text]
            except KeyError as exc:
                raise PolicyEvaluationError(f"Unknown required_clearance '{clearance_text}'.") from exc
        labels = cls._values(metadata.get("security_labels")) | cls._values(metadata.get("security_label"))
        return cls(
            allowed_roles=frozenset(item.lower() for item in cls._values(metadata.get("allowed_roles"))),
            allowed_departments=frozenset(item.lower() for item in cls._values(metadata.get("allowed_departments"))),
            required_clearance=clearance,
            labels=frozenset(label.lower() for label in labels),
        )

    @staticmethod
    def _values(raw: str | None) -> frozenset[str]:
        if not raw:
            return frozenset()
        items = re.split(r"[,;]", raw.strip().strip("[](){}"))
        return frozenset(item.strip().strip("'\"").strip() for item in items if item.strip().strip("'\"").strip())
