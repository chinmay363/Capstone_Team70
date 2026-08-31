"""Durable non-content state for protected corpus/index evolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

from hp_rag.core.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class DocumentVersionState:
    """The sole version eligible to enter authorized reconstructed context."""

    dataset: str
    document_id: str
    active_version: int | None = None
    pending_version: int | None = None
    request_id: str | None = None
    status: str = "new"
    last_error_type: str | None = None


@dataclass(frozen=True, slots=True)
class ContinualTarget:
    """Non-content protected derivatives for one newly ingested chunk."""

    chunk_id: str
    encryption_key_id: str
    policy_id: str | None


@dataclass(frozen=True, slots=True)
class ContinualOperation:
    """Retry state deliberately excluding document/chunk plaintext and vectors."""

    request_id: str
    requested_by: str
    dataset: str
    document_id: str
    version: int
    document_binding: str
    targets: tuple[ContinualTarget, ...] = ()
    previous_targets: tuple[ContinualTarget, ...] = ()
    status: str = "updating"
    last_error_type: str | None = None

    def with_target(self, target: ContinualTarget) -> "ContinualOperation":
        if any(item.chunk_id == target.chunk_id for item in self.targets):
            return self
        return replace(self, targets=(*self.targets, target))

    def failed(self, error_type: str) -> "ContinualOperation":
        return replace(self, status="updating", last_error_type=error_type)

    def completed(self) -> "ContinualOperation":
        return replace(self, status="active", last_error_type=None)


class DocumentVersionRepository:
    """Persist only version/lifecycle metadata, never document content."""

    def get(self, dataset: str, document_id: str) -> DocumentVersionState | None:
        raise NotImplementedError

    def save(self, state: DocumentVersionState) -> None:
        raise NotImplementedError

    def is_retrievable(self, dataset: str, document_id: str, version: int) -> bool:
        raise NotImplementedError


class ContinualOperationRepository:
    def get(self, request_id: str) -> ContinualOperation | None:
        raise NotImplementedError

    def save(self, operation: ContinualOperation) -> None:
        raise NotImplementedError


class InMemoryDocumentVersionRepository(DocumentVersionRepository):
    def __init__(self) -> None:
        self._states: dict[tuple[str, str], DocumentVersionState] = {}
        self._lock = RLock()

    def get(self, dataset: str, document_id: str) -> DocumentVersionState | None:
        with self._lock:
            return self._states.get((dataset, document_id))

    def save(self, state: DocumentVersionState) -> None:
        with self._lock:
            self._states[(state.dataset, state.document_id)] = state

    def is_retrievable(self, dataset: str, document_id: str, version: int) -> bool:
        state = self.get(dataset, document_id)
        # Pre-Phase-18 records have no version ledger. They remain governed by
        # their existing deletion/policy/KMA boundaries for compatibility.
        return state is None or (state.status == "active" and state.active_version == version)


class InMemoryContinualOperationRepository(ContinualOperationRepository):
    def __init__(self) -> None:
        self._operations: dict[str, ContinualOperation] = {}
        self._lock = RLock()

    def get(self, request_id: str) -> ContinualOperation | None:
        with self._lock:
            return self._operations.get(request_id)

    def save(self, operation: ContinualOperation) -> None:
        with self._lock:
            self._operations[operation.request_id] = operation


class FileDocumentVersionRepository(DocumentVersionRepository):
    """Atomic local version gate suitable for restart-safe protected updates."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = RLock()

    def get(self, dataset: str, document_id: str) -> DocumentVersionState | None:
        with self._lock:
            return self._read().get((dataset, document_id))

    def save(self, state: DocumentVersionState) -> None:
        with self._lock:
            states = self._read()
            states[(state.dataset, state.document_id)] = state
            self._write(states)

    def is_retrievable(self, dataset: str, document_id: str, version: int) -> bool:
        state = self.get(dataset, document_id)
        return state is None or (state.status == "active" and state.active_version == version)

    def _read(self) -> dict[tuple[str, str], DocumentVersionState]:
        if not self._path.exists():
            return {}
        try:
            value = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(value, list):
                raise ValueError("version state must be a list")
            states = {}
            for item in value:
                if not isinstance(item, dict):
                    raise ValueError("version state entry is malformed")
                state = DocumentVersionState(
                    dataset=str(item["dataset"]), document_id=str(item["document_id"]),
                    active_version=item.get("active_version"), pending_version=item.get("pending_version"),
                    request_id=item.get("request_id"), status=str(item.get("status", "new")),
                    last_error_type=item.get("last_error_type"),
                )
                states[(state.dataset, state.document_id)] = state
            return states
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError("Document version recovery state could not be read safely.") from exc

    def _write(self, states: dict[tuple[str, str], DocumentVersionState]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        value = [
            {
                "dataset": state.dataset, "document_id": state.document_id,
                "active_version": state.active_version, "pending_version": state.pending_version,
                "request_id": state.request_id, "status": state.status,
                "last_error_type": state.last_error_type,
            }
            for state in states.values()
        ]
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._path)


class FileContinualOperationRepository(ContinualOperationRepository):
    """Atomic retry ledger containing only derivative identifiers and states."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = RLock()

    def get(self, request_id: str) -> ContinualOperation | None:
        with self._lock:
            return self._read().get(request_id)

    def save(self, operation: ContinualOperation) -> None:
        with self._lock:
            operations = self._read()
            operations[operation.request_id] = operation
            self._write(operations)

    def _read(self) -> dict[str, ContinualOperation]:
        if not self._path.exists():
            return {}
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("operation state must be an object")
            result: dict[str, ContinualOperation] = {}
            for request_id, value in payload.items():
                if not isinstance(value, dict):
                    raise ValueError("operation entry is malformed")
                result[request_id] = ContinualOperation(
                    request_id=request_id, requested_by=str(value["requested_by"]),
                    dataset=str(value["dataset"]), document_id=str(value["document_id"]),
                    version=int(value["version"]), document_binding=str(value["document_binding"]), targets=self._targets(value.get("targets", [])),
                    previous_targets=self._targets(value.get("previous_targets", [])),
                    status=str(value.get("status", "updating")), last_error_type=value.get("last_error_type"),
                )
            return result
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError("Continual-learning recovery state could not be read safely.") from exc

    @staticmethod
    def _targets(value: object) -> tuple[ContinualTarget, ...]:
        if not isinstance(value, list):
            raise ValueError("operation targets must be a list")
        targets = tuple(ContinualTarget(str(item["chunk_id"]), str(item["encryption_key_id"]), item.get("policy_id")) for item in value if isinstance(item, dict))
        if len(targets) != len(value):
            raise ValueError("operation target is malformed")
        return targets

    def _write(self, operations: dict[str, ContinualOperation]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        def encoded(targets: tuple[ContinualTarget, ...]) -> list[dict[str, str | None]]:
            return [{"chunk_id": item.chunk_id, "encryption_key_id": item.encryption_key_id, "policy_id": item.policy_id} for item in targets]
        payload = {
            request_id: {
                "requested_by": operation.requested_by, "dataset": operation.dataset,
                "document_id": operation.document_id, "version": operation.version,
                "document_binding": operation.document_binding,
                "targets": encoded(operation.targets), "previous_targets": encoded(operation.previous_targets),
                "status": operation.status, "last_error_type": operation.last_error_type,
            }
            for request_id, operation in operations.items()
        }
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._path)
