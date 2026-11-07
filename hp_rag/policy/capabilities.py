"""Signed authorization capabilities for protected resource operations."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from hp_rag.core.models import DocumentChunk, PolicyDecision, User
from hp_rag.core.exceptions import AuthorizationDeniedError, ConfigurationError


@dataclass(frozen=True, slots=True)
class AuthorizationGrant:
    """Tamper-evident evidence of a PEP authorization for one resource."""

    subject_id: str
    resource_id: str
    policy_id: str
    role: str
    department: str
    clearance_level: str
    dataset: str
    purpose: str
    issued_at: datetime
    expires_at: datetime
    signature: str
    # Resource binding carried into CP-ABE key attributes. Labels are the
    # user's labels that the resource requires; version and lifecycle are the
    # resource's state at the moment the PEP allowed access.
    access_labels: tuple[str, ...] = ()
    resource_version: int = 0
    resource_lifecycle: str = ""


class AuthorizationGrantIssuer:
    """Issues and verifies short-lived PEP capabilities with an injected secret."""

    def __init__(self, signing_key: bytes, ttl: timedelta = timedelta(minutes=2)) -> None:
        if len(signing_key) < 32:
            raise ConfigurationError("Authorization capability key must contain at least 32 bytes.")
        if ttl <= timedelta(0):
            raise ConfigurationError("Authorization capability TTL must be positive.")
        self._signing_key = signing_key
        self._ttl = ttl

    def issue(self, user: User, resource: DocumentChunk, decision: PolicyDecision) -> AuthorizationGrant:
        if not decision.is_allowed or decision.policy_id != resource.access_policy_id:
            raise AuthorizationDeniedError("Only an explicit PEP allow decision can issue a capability.")
        issued_at = datetime.now(timezone.utc)
        unsigned = {
            "subject_id": user.user_id,
            "resource_id": resource.chunk_id,
            "policy_id": decision.policy_id,
            "role": user.role.name,
            "department": user.department,
            "clearance_level": user.clearance_level.name,
            "dataset": resource.dataset,
            "purpose": resource.purpose or "",
            "issued_at": issued_at.isoformat(),
            "expires_at": (issued_at + self._ttl).isoformat(),
        }
        labels = tuple(sorted(resource.access_labels & user.access_labels))
        binding = {"access_labels": labels, "resource_version": resource.version, "resource_lifecycle": resource.lifecycle_status.value}
        return AuthorizationGrant(
            **{key: value for key, value in unsigned.items() if key not in {"issued_at", "expires_at"}},
            issued_at=issued_at,
            expires_at=issued_at + self._ttl,
            signature=self._sign({**unsigned, **self._binding_payload(binding)}),
            **binding,
        )

    @staticmethod
    def _binding_payload(binding: dict[str, object]) -> dict[str, str]:
        return {
            "access_labels": ",".join(binding["access_labels"]),  # type: ignore[arg-type]
            "resource_version": str(binding["resource_version"]),
            "resource_lifecycle": str(binding["resource_lifecycle"]),
        }

    def verify(self, grant: AuthorizationGrant) -> None:
        if grant.expires_at.tzinfo is None or grant.issued_at.tzinfo is None:
            raise AuthorizationDeniedError("Authorization capability timestamps must be timezone-aware.")
        if datetime.now(timezone.utc) >= grant.expires_at:
            raise AuthorizationDeniedError("Authorization capability has expired.")
        payload = {
            "subject_id": grant.subject_id,
            "resource_id": grant.resource_id,
            "policy_id": grant.policy_id,
            "role": grant.role,
            "department": grant.department,
            "clearance_level": grant.clearance_level,
            "dataset": grant.dataset,
            "purpose": grant.purpose,
            "issued_at": grant.issued_at.isoformat(),
            "expires_at": grant.expires_at.isoformat(),
        }
        payload.update(self._binding_payload({
            "access_labels": tuple(grant.access_labels),
            "resource_version": grant.resource_version,
            "resource_lifecycle": grant.resource_lifecycle,
        }))
        if not hmac.compare_digest(self._sign(payload), grant.signature):
            raise AuthorizationDeniedError("Authorization capability is invalid.")

    def _sign(self, payload: dict[str, str]) -> str:
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(
            hmac.new(self._signing_key, serialized, hashlib.sha256).digest()
        ).decode("ascii")
