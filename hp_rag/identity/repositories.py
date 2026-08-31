"""User repository boundary for IAM implementations."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from threading import RLock

from hp_rag.core.models import ClearanceLevel, Role, User, UserAttribute
from hp_rag.core.exceptions import ConfigurationError, ResourceNotFoundError


class UserRepository(ABC):
    """Provides identities and attributes from an authoritative IAM store."""

    @abstractmethod
    def get(self, user_id: str) -> User:
        """Return the current authoritative user record."""

    @abstractmethod
    def list(self) -> tuple[User, ...]:
        """Return authoritative identities for a separately authorized admin service."""

    @abstractmethod
    def put(self, user: User) -> None:
        """Create or update a provisioned identity after backend authorization."""


class InMemoryUserRepository(UserRepository):
    """Thread-safe repository for local development and deterministic tests.

    It is intentionally constructed with explicit, already-provisioned users.
    It neither stores credentials nor represents a production identity store.
    """

    def __init__(self, users: tuple[User, ...] = ()):
        self._lock = RLock()
        self._users: dict[str, User] = {}
        for user in users:
            self.put(user)

    def put(self, user: User) -> None:
        with self._lock:
            self._users[user.user_id] = user

    def list(self) -> tuple[User, ...]:
        with self._lock:
            return tuple(self._users[key] for key in sorted(self._users))

    def get(self, user_id: str) -> User:
        with self._lock:
            try:
                return self._users[user_id]
            except KeyError as exc:
                raise ResourceNotFoundError("Identity was not found.") from exc


class FileUserRepository(UserRepository):
    """Atomic local-development identity store containing no credentials.

    Password verifiers deliberately live in the API local-demo credential
    adapter, not in this IAM attribute repository.  This is a durable
    prototype for the explicit local demo launcher, not a production IAM
    directory or identity provider.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = RLock()

    def get(self, user_id: str) -> User:
        with self._lock:
            try:
                return self._read()[user_id]
            except KeyError as exc:
                raise ResourceNotFoundError("Identity was not found.") from exc

    def list(self) -> tuple[User, ...]:
        with self._lock:
            users = self._read()
            return tuple(users[key] for key in sorted(users))

    def put(self, user: User) -> None:
        with self._lock:
            users = self._read()
            users[user.user_id] = user
            self._write(users)

    def _read(self) -> dict[str, User]:
        if not self._path.exists():
            return {}
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("identity store must be an object")
            return {user_id: self._deserialize(user_id, value) for user_id, value in payload.items()}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError("Local development identities could not be read safely.") from exc

    def _write(self, users: dict[str, User]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        payload = {user_id: self._serialize(user) for user_id, user in users.items()}
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._path)

    @staticmethod
    def _serialize(user: User) -> dict[str, object]:
        return {
            "role": user.role.name,
            "role_description": user.role.description,
            "department": user.department,
            "clearance_level": user.clearance_level.name,
            "dataset_scope": sorted(user.dataset_scope),
            "purpose": user.purpose,
            "status": user.status,
            "attributes": [
                {"name": value.name, "value": list(value.value) if isinstance(value.value, tuple) else value.value, "source": value.source}
                for value in user.attributes
            ],
        }

    @staticmethod
    def _deserialize(user_id: str, value: object) -> User:
        if not isinstance(user_id, str) or not user_id.strip() or not isinstance(value, dict):
            raise ValueError("identity entry is malformed")
        attributes_raw = value.get("attributes", [])
        if not isinstance(attributes_raw, list):
            raise ValueError("identity attributes are malformed")
        attributes = []
        for item in attributes_raw:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("source", "iam"), str):
                raise ValueError("identity attribute is malformed")
            raw_value = item.get("value")
            if isinstance(raw_value, list):
                if not all(isinstance(entry, str) for entry in raw_value):
                    raise ValueError("identity attribute collection is malformed")
                parsed_value: str | tuple[str, ...] = tuple(raw_value)
            elif isinstance(raw_value, str):
                parsed_value = raw_value
            else:
                raise ValueError("identity attribute value is malformed")
            attributes.append(UserAttribute(item["name"], parsed_value, item.get("source", "iam")))
        return User(
            user_id=user_id,
            role=Role(str(value["role"]), str(value.get("role_description", ""))),
            department=str(value["department"]),
            clearance_level=ClearanceLevel[str(value["clearance_level"])],
            dataset_scope=frozenset(str(item) for item in value["dataset_scope"]),
            purpose=str(value["purpose"]),
            status=str(value["status"]),
            attributes=tuple(attributes),
        )
