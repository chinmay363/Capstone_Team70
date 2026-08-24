"""Operational aggregates deliberately separate from audit evidence."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True, slots=True)
class MonitoringSnapshot:
    """Non-content operational counters suitable for local health reporting."""

    event_counts: dict[str, int]
    failure_counts: dict[str, int]


class MonitoringService:
    """Maintain aggregate service outcomes without retaining request payloads."""

    def __init__(self) -> None:
        self._events: Counter[str] = Counter()
        self._failures: Counter[str] = Counter()
        self._lock = RLock()

    def record(self, event_type: str, service: str, outcome: str) -> None:
        with self._lock:
            self._events[f"{service}:{event_type}"] += 1
            if outcome != "success":
                self._failures[f"{service}:{event_type}"] += 1

    def snapshot(self) -> MonitoringSnapshot:
        with self._lock:
            return MonitoringSnapshot(dict(self._events), dict(self._failures))
