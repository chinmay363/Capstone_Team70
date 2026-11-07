"""Deterministic translation between HP-RAG policy attributes and CP-ABE."""

from __future__ import annotations

import re

from hp_rag.core.models import DocumentChunk
from hp_rag.core.exceptions import EncryptionError
from hp_rag.policy.capabilities import AuthorizationGrant


class CPABEPolicyTranslator:
    """Derives OpenABE expressions and user attributes from approved context."""

    def expression_for(self, chunk: DocumentChunk) -> str:
        if not chunk.access_policy_id:
            raise EncryptionError("A chunk policy assignment is required for CP-ABE protection.")
        requirements = [self._attribute("dataset", chunk.dataset)]
        if chunk.allowed_roles:
            requirements.append(self._any_of("role", chunk.allowed_roles))
        if chunk.allowed_departments:
            requirements.append(self._any_of("department", chunk.allowed_departments))
        if chunk.required_clearance is not None:
            requirements.append(self._attribute("clearance", chunk.required_clearance.name))
        if chunk.purpose:
            requirements.append(self._attribute("purpose", chunk.purpose))
        requirements.extend(self._attribute("label", label) for label in sorted(chunk.access_labels))
        # Version and lifecycle bind the envelope to one active document
        # version: a key issued for another version, or after deletion, fails.
        requirements.append(self._attribute("version", str(chunk.version)))
        requirements.append(self._attribute("lifecycle", chunk.lifecycle_status.value))
        return " and ".join(requirements)

    def attributes_for(self, grant: AuthorizationGrant) -> tuple[str, ...]:
        attributes = [
            self._attribute("dataset", grant.dataset),
            self._attribute("role", grant.role),
            self._attribute("department", grant.department),
            self._attribute("purpose", grant.purpose),
        ]
        clearance_number = self._clearance_number(grant.clearance_level)
        attributes.extend(self._attribute("clearance", f"L{level}") for level in range(clearance_number + 1))
        attributes.extend(self._attribute("label", label) for label in sorted(grant.access_labels))
        if grant.resource_version > 0:
            attributes.append(self._attribute("version", str(grant.resource_version)))
        if grant.resource_lifecycle:
            attributes.append(self._attribute("lifecycle", grant.resource_lifecycle))
        return tuple(attributes)

    @classmethod
    def _any_of(cls, prefix: str, values: frozenset[str]) -> str:
        expressions = tuple(cls._attribute(prefix, value) for value in sorted(values))
        return expressions[0] if len(expressions) == 1 else "(" + " or ".join(expressions) + ")"

    @staticmethod
    def _clearance_number(value: str) -> int:
        if not re.fullmatch(r"L[0-4]", value):
            raise EncryptionError("Authorization capability contains an invalid clearance level.")
        return int(value[1])

    _case_insensitive = frozenset({"role", "department", "label"})

    @classmethod
    def _attribute(cls, prefix: str, value: str) -> str:
        value = value.strip().lower() if prefix in cls._case_insensitive else value.strip()
        normalized = re.sub(r"[^A-Za-z0-9_]", "_", value)
        if not normalized:
            raise EncryptionError("CP-ABE attributes must not be empty.")
        return f"{prefix}_{normalized}"
