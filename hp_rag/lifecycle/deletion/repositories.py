"""Durable, non-content operation state for retryable document deletion."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

from hp_rag.core.exceptions import DeletionVerificationError


@dataclass(frozen=True, slots=True)
class DeletionTarget:
    """Non-content references that must be removed for one encrypted chunk."""

    chunk_id: str
    encryption_key_id: str
    policy_id: str | None


@dataclass(frozen=True, slots=True)
class DeletionOperation:
    """Persistent recovery state; intentionally excludes deletion reason/content."""

    request_id: str
    requested_by: str
    dataset: str
    document_id: str
    targets: tuple[DeletionTarget, ...]
    status: str = "deleting"
    last_error_type: str | None = None

    def with_failure(self, error_type: str) -> "DeletionOperation":
        return replace(self, status="deleting", last_error_type=error_type)

    def completed(self) -> "DeletionOperation":
        return replace(self, status="deleted", last_error_type=None)


class DeletionOperationRepository:
    """Store deletion work so an interrupted operation can be retried safely."""

    def get(self, request_id: str) -> DeletionOperation | None:
        raise NotImplementedError

    def save(self, operation: DeletionOperation) -> None:
        raise NotImplementedError

    def document_is_unavailable(self, dataset: str, document_id: str) -> bool:
        raise NotImplementedError

    def release_for_reingestion(self, dataset: str, document_id: str) -> None:
        """Close completed deletion holds after a fully protected reingestion."""
        raise NotImplementedError


class InMemoryDeletionOperationRepository(DeletionOperationRepository):
    def __init__(self) -> None:
        self._operations: dict[str, DeletionOperation] = {}
        self._lock = RLock()

    def get(self, request_id: str) -> DeletionOperation | None:
        with self._lock:
            return self._operations.get(request_id)

    def save(self, operation: DeletionOperation) -> None:
        with self._lock:
            self._operations[operation.request_id] = operation

    def document_is_unavailable(self, dataset: str, document_id: str) -> bool:
        with self._lock:
            return any(
                operation.dataset == dataset
                and operation.document_id == document_id
                and operation.status in {"deleting", "deleted"}
                for operation in self._operations.values()
            )

    def release_for_reingestion(self, dataset: str, document_id: str) -> None:
        with self._lock:
            for request_id, operation in tuple(self._operations.items()):
                if operation.dataset == dataset and operation.document_id == document_id and operation.status == "deleted":
                    self._operations[request_id] = replace(operation, status="reingested", last_error_type=None)


class FileDeletionOperationRepository(DeletionOperationRepository):
    """Atomic JSON state for local recovery; never stores plaintext or reason."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = RLock()

    def get(self, request_id: str) -> DeletionOperation | None:
        with self._lock:
            return self._read().get(request_id)

    def save(self, operation: DeletionOperation) -> None:
        with self._lock:
            operations = self._read()
            operations[operation.request_id] = operation
            self._write(operations)

    def document_is_unavailable(self, dataset: str, document_id: str) -> bool:
        with self._lock:
            return any(
                operation.dataset == dataset
                and operation.document_id == document_id
                and operation.status in {"deleting", "deleted"}
                for operation in self._read().values()
            )

    def release_for_reingestion(self, dataset: str, document_id: str) -> None:
        with self._lock:
            operations = self._read()
            changed = False
            for request_id, operation in tuple(operations.items()):
                if operation.dataset == dataset and operation.document_id == document_id and operation.status == "deleted":
                    operations[request_id] = replace(operation, status="reingested", last_error_type=None)
                    changed = True
            if changed:
                self._write(operations)

    def _read(self) -> dict[str, DeletionOperation]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("operation state must be an object")
            operations: dict[str, DeletionOperation] = {}
            for request_id, value in data.items():
                if not isinstance(request_id, str) or not isinstance(value, dict):
                    raise ValueError("operation entries must be objects")
                targets_data = value["targets"]
                if not isinstance(targets_data, list):
                    raise ValueError("operation targets must be a list")
                targets = tuple(
                    DeletionTarget(
                        str(item["chunk_id"]),
                        str(item["encryption_key_id"]),
                        item.get("policy_id") if isinstance(item.get("policy_id"), str) else None,
                    )
                    for item in targets_data
                    if isinstance(item, dict)
                )
                if len(targets) != len(targets_data):
                    raise ValueError("operation target is malformed")
                operations[request_id] = DeletionOperation(
                    request_id=request_id,
                    requested_by=str(value["requested_by"]),
                    dataset=str(value["dataset"]),
                    document_id=str(value["document_id"]),
                    targets=targets,
                    status=str(value.get("status", "deleting")),
                    last_error_type=value.get("last_error_type"),
                )
            return operations
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DeletionVerificationError("Deletion recovery state could not be read safely.") from exc

    def _write(self, operations: dict[str, DeletionOperation]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            request_id: {
                "requested_by": operation.requested_by,
                "dataset": operation.dataset,
                "document_id": operation.document_id,
                "targets": [
                    {
                        "chunk_id": target.chunk_id,
                        "encryption_key_id": target.encryption_key_id,
                        "policy_id": target.policy_id,
                    }
                    for target in operation.targets
                ],
                "status": operation.status,
                "last_error_type": operation.last_error_type,
            }
            for request_id, operation in operations.items()
        }
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._path)
