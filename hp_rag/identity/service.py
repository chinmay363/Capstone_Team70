"""IAM application service that separates identity facts from authorization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

from hp_rag.core.models import User
from hp_rag.core.exceptions import InactiveUserError
from hp_rag.audit import ObservabilityService
from hp_rag.identity.authentication import HMACTokenCodec, TokenAuthenticationProvider
from hp_rag.identity.repositories import UserRepository


@dataclass(frozen=True, slots=True)
class IssuedToken:
    access_token: str
    expires_at: datetime
    token_type: str = "Bearer"


class IAMService:
    """Issues credentials for provisioned identities and retrieves IAM facts.

    This service deliberately has no policy dependency. A successful
    authentication proves identity and returns attributes; a PDP decides
    whether a particular protected resource may be accessed.
    """

    def __init__(self, users: UserRepository, codec: HMACTokenCodec, observability: ObservabilityService | None = None):
        self._users = users
        self._codec = codec
        self._authentication = TokenAuthenticationProvider(codec, users)
        self._observability = observability

    def issue_token(self, user_id: str) -> IssuedToken:
        try:
            user = self._users.get(user_id)
            if not user.is_active:
                raise InactiveUserError("Identity is inactive.")
            token, expires_at = self._codec.issue(user.user_id)
        except Exception as exc:
            self._record("LOGIN_FAILURE", "failure", actor_id=user_id, error_type=type(exc).__name__)
            raise
        self._record("LOGIN_SUCCESS", "success", actor_id=user.user_id)
        return IssuedToken(access_token=token, expires_at=expires_at)

    def authenticate(self, credential: str) -> User:
        try:
            user = self._authentication.authenticate(credential)
        except Exception as exc:
            self._record("LOGIN_FAILURE", "failure", error_type=type(exc).__name__)
            raise
        self._record("LOGIN_SUCCESS", "success", actor_id=user.user_id)
        return user

    def record_login_failure(self, user_id: str, error_type: str) -> None:
        """Audit a rejected interactive login (for example, a wrong password)."""
        self._record("LOGIN_FAILURE", "failure", actor_id=user_id, error_type=error_type)

    def attributes_for(self, credential: str) -> Mapping[str, str | tuple[str, ...]]:
        return self.authenticate(credential).attribute_map()

    def _record(self, event_type: str, outcome: str, actor_id: str | None = None, error_type: str | None = None) -> None:
        if self._observability is not None:
            metadata = {"error_type": error_type} if error_type else None
            self._observability.record(event_type, service="iam", outcome=outcome, actor_id=actor_id, metadata=metadata)
