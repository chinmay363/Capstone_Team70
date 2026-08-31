"""Trusted policy lookup for chunk-level authorization."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from threading import RLock

from hp_rag.core.models import Policy, PolicyRule
from hp_rag.core.exceptions import ConfigurationError, PolicyEvaluationError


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


class FilePolicyRepository(PolicyRepository):
    """Atomic local-development policy repository.

    Policies are durable so a local demo can safely restart without silently
    losing the PEP inputs assigned during protected ingestion.  It stores
    declarative policy records only and is not a production policy service.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = RLock()

    def create(self, policy: Policy) -> None:
        if not policy.policy_id:
            raise PolicyEvaluationError("An assigned policy requires an identifier.")
        with self._lock:
            policies = self._read()
            if policy.policy_id in policies:
                raise PolicyEvaluationError("An assigned policy already exists.")
            policies[policy.policy_id] = policy
            self._write(policies)

    def get(self, policy_id: str) -> Policy | None:
        with self._lock:
            return self._read().get(policy_id)

    def list(self) -> tuple[Policy, ...]:
        with self._lock:
            policies = self._read()
            return tuple(policies[key] for key in sorted(policies))

    def delete(self, policy_id: str) -> bool:
        with self._lock:
            policies = self._read()
            if policy_id not in policies:
                return False
            del policies[policy_id]
            self._write(policies)
            return True

    def _read(self) -> dict[str, Policy]:
        if not self._path.exists():
            return {}
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("policy store must be an object")
            return {policy_id: self._deserialize(policy_id, value) for policy_id, value in payload.items()}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError("Local development policies could not be read safely.") from exc

    def _write(self, policies: dict[str, Policy]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        payload = {policy_id: self._serialize(policy) for policy_id, policy in policies.items()}
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._path)

    @staticmethod
    def _serialize(policy: Policy) -> dict[str, object]:
        return {
            "name": policy.name,
            "description": policy.description,
            "version": policy.version,
            "rules": [
                {"field": rule.field, "operator": rule.operator, "expected_value": list(rule.expected_value) if isinstance(rule.expected_value, tuple) else rule.expected_value}
                for rule in policy.rules
            ],
        }

    @staticmethod
    def _deserialize(policy_id: str, value: object) -> Policy:
        if not isinstance(policy_id, str) or not policy_id.strip() or not isinstance(value, dict):
            raise ValueError("policy entry is malformed")
        rules_raw = value["rules"]
        if not isinstance(rules_raw, list):
            raise ValueError("policy rules are malformed")
        rules = []
        for item in rules_raw:
            if not isinstance(item, dict):
                raise ValueError("policy rule is malformed")
            expected = item["expected_value"]
            if isinstance(expected, list):
                if not all(isinstance(entry, str) for entry in expected):
                    raise ValueError("policy expected collection is malformed")
                expected_value: str | int | tuple[str, ...] = tuple(expected)
            elif isinstance(expected, (str, int)) and not isinstance(expected, bool):
                expected_value = expected
            else:
                raise ValueError("policy expected value is malformed")
            rules.append(PolicyRule(str(item["field"]), str(item["operator"]), expected_value))
        return Policy(policy_id, str(value["name"]), tuple(rules), str(value.get("description", "")), int(value.get("version", 1)))
