"""Append-only local audit repositories containing minimized event data."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Iterable

from hp_rag.domain.models import AuditEvent
from hp_rag.exceptions import AuditIntegrityError
from hp_rag.interfaces.providers import AuditRepository


class InMemoryAuditRepository(AuditRepository):
    """Thread-safe repository for tests and local composed runtimes."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._lock = RLock()

    def append(self, event: AuditEvent) -> AuditEvent:
        with self._lock:
            self._events.append(event)
            return event

    def iter_events(self) -> Iterable[AuditEvent]:
        with self._lock:
            return tuple(self._events)

    def verify_integrity(self) -> bool:
        from hp_rag.audit.integrity import AuditIntegrityService

        return AuditIntegrityService.verify_events(self.iter_events())


class FileAuditRepository(AuditRepository):
    """JSONL repository with atomic append and no plaintext request payloads."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = RLock()

    def append(self, event: AuditEvent) -> AuditEvent:
        serialized = json.dumps(self._serialize(event), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        return event

    def iter_events(self) -> Iterable[AuditEvent]:
        with self._lock:
            if not self._path.exists():
                return ()
            try:
                return tuple(self._deserialize(json.loads(line)) for line in self._path.read_text(encoding="utf-8").splitlines() if line)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise AuditIntegrityError("Audit repository could not be read safely.") from exc

    def verify_integrity(self) -> bool:
        from hp_rag.audit.integrity import AuditIntegrityService

        return AuditIntegrityService.verify_events(self.iter_events())

    @staticmethod
    def _serialize(event: AuditEvent) -> dict[str, object]:
        return {
            "event_type": event.event_type,
            "actor_id": event.actor_id,
            "resource_id": event.resource_id,
            "outcome": event.outcome,
            "event_id": event.event_id,
            "occurred_at": event.occurred_at.isoformat(),
            "metadata": dict(event.metadata),
            "previous_hash": event.previous_hash,
            "event_hash": event.event_hash,
        }

    @staticmethod
    def _deserialize(data: dict[str, object]) -> AuditEvent:
        occurred_at = datetime.fromisoformat(str(data["occurred_at"]))
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise AuditIntegrityError("Audit record metadata is malformed.")
        return AuditEvent(
            event_type=str(data["event_type"]),
            actor_id=data.get("actor_id") if isinstance(data.get("actor_id"), str) else None,
            resource_id=data.get("resource_id") if isinstance(data.get("resource_id"), str) else None,
            outcome=str(data["outcome"]),
            event_id=str(data["event_id"]),
            occurred_at=occurred_at,
            metadata=metadata,
            previous_hash=data.get("previous_hash") if isinstance(data.get("previous_hash"), str) else None,
            event_hash=data.get("event_hash") if isinstance(data.get("event_hash"), str) else None,
        )
