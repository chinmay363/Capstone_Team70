"""User repository boundary for IAM implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from threading import RLock

from hp_rag.domain.models import User
from hp_rag.exceptions import ResourceNotFoundError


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
