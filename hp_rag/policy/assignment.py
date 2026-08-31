"""Assigns policy and resource attributes after chunk classification."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from hp_rag.core.models import ClearanceLevel, DocumentChunk, Policy, PolicyRule, SensitivityLevel
from hp_rag.core.exceptions import PolicyEvaluationError


@dataclass(frozen=True, slots=True)
class PolicyAssignmentConfiguration:
    """Organization-specific policy defaults supplied to the ingestion pipeline."""

    clearance_by_sensitivity: Mapping[SensitivityLevel, ClearanceLevel]
    allowed_roles: frozenset[str]
    allowed_departments: frozenset[str]
    purpose: str
    retention_policy: str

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
        policy_id = f"policy:{chunk.dataset}:{chunk.chunk_id}:v{chunk.version}"
        classified_chunk = replace(
            chunk,
            required_clearance=self._configuration.clearance_by_sensitivity[chunk.classification.sensitivity.level],
            allowed_roles=self._configuration.allowed_roles,
            allowed_departments=self._configuration.allowed_departments,
            purpose=self._configuration.purpose,
            retention_policy=self._configuration.retention_policy,
            access_policy_id=policy_id,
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
