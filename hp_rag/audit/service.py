"""Structured, privacy-minimized audit event construction and monitoring."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from typing import Any

from hp_rag.audit.integrity import AuditIntegrityService
from hp_rag.audit.monitoring import MonitoringService
from hp_rag.domain.models import AuditEvent
from hp_rag.exceptions import AuditIntegrityError, ConfigurationError


class AuditService:
    """Record only whitelisted, pseudonymous audit correlation data."""

    _allowed_metadata = frozenset({
        "action", "authorized_count", "candidate_count", "dataset", "delta", "epsilon",
        "error_type", "operation_id", "operation_type", "policy_id", "purpose",
        "query_reference", "refined_count", "lexical_count", "fused_count", "request_id", "service", "status",
        "top_k", "version", "latency_ms",
    })
    _forbidden_fragments = frozenset({
        "content", "context", "credential", "cipher", "dek", "embedding", "key",
        "master", "password", "plaintext", "prompt", "query_text", "response",
        "secret", "token", "vector",
    })

    def __init__(self, integrity: AuditIntegrityService, pseudonymization_key: bytes) -> None:
        if len(pseudonymization_key) < 32:
            raise ConfigurationError("Audit pseudonymization key must contain at least 32 bytes.")
        self._integrity = integrity
        self._key = pseudonymization_key

    def record(
        self,
        event_type: str,
        *,
        actor_id: str | None = None,
        resource_id: str | None = None,
        outcome: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        if not event_type or not outcome:
            raise AuditIntegrityError("Audit events require an event type and outcome.")
        event = AuditEvent(
            event_type=event_type,
            actor_id=self._pseudonymize("actor", actor_id),
            resource_id=self._pseudonymize("resource", resource_id),
            outcome=outcome,
            metadata=self._sanitize_metadata(metadata or {}),
        )
        return self._integrity.append_event(event)

    def _pseudonymize(self, namespace: str, value: str | None) -> str | None:
        if value is None:
            return None
        return hmac.new(self._key, f"{namespace}:{value}".encode("utf-8"), hashlib.sha256).hexdigest()

    @classmethod
    def _sanitize_metadata(cls, metadata: Mapping[str, Any]) -> dict[str, str | int | float | bool | None]:
        sanitized: dict[str, str | int | float | bool | None] = {}
        for key, value in metadata.items():
            if key not in cls._allowed_metadata or any(fragment in key.lower() for fragment in cls._forbidden_fragments):
                raise AuditIntegrityError("Sensitive or unsupported audit metadata was rejected.")
            if value is not None and not isinstance(value, (str, int, float, bool)):
                raise AuditIntegrityError("Audit metadata must be scalar and privacy-minimized.")
            if isinstance(value, str) and (len(value) > 256 or "\n" in value or "\r" in value):
                raise AuditIntegrityError("Audit metadata text is not privacy-minimized.")
            sanitized[key] = value
        return sanitized


class ObservabilityService:
    """Write durable audit evidence and separate aggregate monitoring together."""

    def __init__(self, audit: AuditService, monitoring: MonitoringService) -> None:
        self._audit = audit
        self._monitoring = monitoring

    def record(
        self,
        event_type: str,
        *,
        service: str,
        outcome: str,
        actor_id: str | None = None,
        resource_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        event_metadata = {"service": service, "status": outcome, **(metadata or {})}
        event = self._audit.record(
            event_type,
            actor_id=actor_id,
            resource_id=resource_id,
            outcome=outcome,
            metadata=event_metadata,
        )
        self._monitoring.record(event_type, service, outcome)
        return event

    def monitoring_snapshot(self):
        """Expose aggregate-only monitoring to an authorized application service."""
        return self._monitoring.snapshot()
