"""Canonical hash-chain calculations for audit records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from threading import RLock
from typing import Iterable

from hp_rag.domain.models import AuditEvent
from hp_rag.exceptions import AuditIntegrityError
from hp_rag.interfaces.providers import AuditRepository


class AuditIntegrityService:
    """Append and verify a tamper-evident audit hash chain.

    The chain makes modifications detectable; it does not make the underlying
    repository immutable.
    """

    def __init__(self, repository: AuditRepository) -> None:
        self._repository = repository
        self._lock = RLock()

    def append_event(self, event: AuditEvent) -> AuditEvent:
        with self._lock:
            events = tuple(self._repository.iter_events())
            if events and not self.verify_events(events):
                raise AuditIntegrityError("Audit hash-chain verification failed before append.")
            previous_hash = events[-1].event_hash if events else None
            canonical = replace(event, previous_hash=previous_hash, event_hash=None)
            hashed = replace(canonical, event_hash=self.calculate_event_hash(canonical))
            return self._repository.append(hashed)

    @staticmethod
    def calculate_event_hash(event: AuditEvent) -> str:
        payload = {
            "actor_id": event.actor_id,
            "event_id": event.event_id,
            "event_type": event.event_type,
            "metadata": dict(event.metadata),
            "occurred_at": event.occurred_at.isoformat(),
            "outcome": event.outcome,
            "previous_hash": event.previous_hash,
            "resource_id": event.resource_id,
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def verify_chain(self) -> bool:
        return self.verify_events(self._repository.iter_events())

    def iter_events(self) -> tuple[AuditEvent, ...]:
        """Return the minimized audit evidence only after chain verification."""
        self.require_valid_chain()
        return tuple(self._repository.iter_events())

    @classmethod
    def verify_events(cls, events: Iterable[AuditEvent]) -> bool:
        previous_hash: str | None = None
        for event in events:
            if event.previous_hash != previous_hash or event.event_hash is None:
                return False
            expected = cls.calculate_event_hash(replace(event, event_hash=None))
            if event.event_hash != expected:
                return False
            previous_hash = event.event_hash
        return True

    def require_valid_chain(self) -> None:
        if not self.verify_chain():
            raise AuditIntegrityError("Audit hash-chain verification failed.")
