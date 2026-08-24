"""Trusted policy lookup for chunk-level authorization."""

from __future__ import annotations

from abc import ABC, abstractmethod

from hp_rag.domain.models import Policy
from hp_rag.exceptions import PolicyEvaluationError


class PolicyRepository(ABC):
    """Resolves an assigned policy independently of retrieval callers."""

    @abstractmethod
    def get(self, policy_id: str) -> Policy | None:
        """Return the assigned policy, or ``None`` when it is unavailable."""

    @abstractmethod
    def create(self, policy: Policy) -> None:
        """Persist a newly assigned policy before protected ingestion."""

    @abstractmethod
    def list(self) -> tuple[Policy, ...]:
        """Return assigned policies for a separately authorized admin service."""

    @abstractmethod
    def delete(self, policy_id: str) -> bool:
        """Remove an unreferenced assigned policy and report whether it existed."""


class InMemoryPolicyRepository(PolicyRepository):
    """In-memory policy store for tests and local composed demonstrations."""

    def __init__(self, policies: tuple[Policy, ...] = ()) -> None:
        self._policies = {policy.policy_id: policy for policy in policies}

    def create(self, policy: Policy) -> None:
        if not policy.policy_id:
            raise PolicyEvaluationError("An assigned policy requires an identifier.")
        if policy.policy_id in self._policies:
            raise PolicyEvaluationError("An assigned policy already exists.")
        self._policies[policy.policy_id] = policy

    def list(self) -> tuple[Policy, ...]:
        return tuple(self._policies[key] for key in sorted(self._policies))

    def get(self, policy_id: str) -> Policy | None:
        return self._policies.get(policy_id)

    def delete(self, policy_id: str) -> bool:
        return self._policies.pop(policy_id, None) is not None
