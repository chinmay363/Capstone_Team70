"""Policy check before search: drop chunks a user could never be granted.

This filter is a pre-search *narrowing* step, not an authorization decision.
It mirrors the PDP's attribute requirements (dataset scope, lifecycle,
clearance, role, department, accessibility labels, purpose) so that ANN and
BM25 only rank chunks the user could pass. Every surviving candidate is still
authorized chunk by chunk by IAM -> PDP/PEP -> signed grant -> KMA before
decryption, so a gap here can never widen access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from hp_rag.core.models import ClearanceLevel, LifecycleStatus, User


@dataclass(frozen=True, slots=True)
class AccessAttributes:
    """Non-content access requirements carried beside an index entry."""

    allowed_roles: frozenset[str] = field(default_factory=frozenset)
    allowed_departments: frozenset[str] = field(default_factory=frozenset)
    required_clearance: ClearanceLevel | None = None
    access_labels: frozenset[str] = field(default_factory=frozenset)
    purpose: str | None = None
    active: bool = True

    @classmethod
    def from_resource(cls, resource) -> "AccessAttributes":
        """Build from a DocumentChunk or ProtectedChunkMetadata."""
        return cls(
            frozenset(item.lower() for item in getattr(resource, "allowed_roles", ()) or ()),
            frozenset(item.lower() for item in getattr(resource, "allowed_departments", ()) or ()),
            getattr(resource, "required_clearance", None),
            frozenset(item.lower() for item in getattr(resource, "access_labels", ()) or ()),
            getattr(resource, "purpose", None) or None,
            getattr(resource, "lifecycle_status", LifecycleStatus.ACTIVE) is LifecycleStatus.ACTIVE,
        )

    def to_json(self) -> dict[str, object]:
        return {
            "allowed_roles": sorted(self.allowed_roles), "allowed_departments": sorted(self.allowed_departments),
            "required_clearance": None if self.required_clearance is None else self.required_clearance.name,
            "access_labels": sorted(self.access_labels), "purpose": self.purpose, "active": self.active,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, object]) -> "AccessAttributes":
        clearance = value.get("required_clearance")
        return cls(
            frozenset(str(item) for item in value.get("allowed_roles", [])),
            frozenset(str(item) for item in value.get("allowed_departments", [])),
            None if clearance is None else ClearanceLevel[str(clearance)],
            frozenset(str(item) for item in value.get("access_labels", [])),
            None if value.get("purpose") is None else str(value["purpose"]),
            bool(value.get("active", True)),
        )


class PreSearchAccessFilter:
    """Callable used by FAISS and BM25 to choose which rows may be ranked.

    Entries without recorded attributes (indexes written before this filter
    existed) are kept and counted; the per-chunk PEP still decides on them.
    """

    def __init__(self, user: User, dataset: str, purpose: str) -> None:
        self._user = user
        self._dataset = dataset
        self._purpose = purpose
        self._role = user.role.name.lower()
        self._department = user.department.lower()
        self._labels = frozenset(item.lower() for item in user.access_labels)
        self.unknown = 0
        self.excluded = 0

    def __call__(self, dataset: str, access: AccessAttributes | None) -> bool:
        allowed = self._evaluate(dataset, access)
        if not allowed:
            self.excluded += 1
        return allowed

    def _evaluate(self, dataset: str, access: AccessAttributes | None) -> bool:
        if dataset != self._dataset or dataset not in self._user.dataset_scope or not self._user.is_active:
            return False
        if self._user.purpose and self._purpose != self._user.purpose:
            return False
        if access is None:
            self.unknown += 1
            return True
        if not access.active:
            return False
        if access.required_clearance is not None and self._user.clearance_level < access.required_clearance:
            return False
        if access.allowed_roles and self._role not in access.allowed_roles:
            return False
        if access.allowed_departments and self._department not in access.allowed_departments:
            return False
        if access.access_labels and not access.access_labels <= self._labels:
            return False
        if access.purpose and self._purpose != access.purpose:
            return False
        return True
