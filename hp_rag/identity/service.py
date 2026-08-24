"""IAM application service that separates identity facts from authorization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

from hp_rag.domain.models import User
from hp_rag.exceptions import InactiveUserError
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

    def __init__(self, users: UserRepository, codec: HMACTokenCodec):
        self._users = users
        self._codec = codec
        self._authentication = TokenAuthenticationProvider(codec, users)

    def issue_token(self, user_id: str) -> IssuedToken:
        user = self._users.get(user_id)
        if not user.is_active:
            raise InactiveUserError("Identity is inactive.")
        token, expires_at = self._codec.issue(user.user_id)
        return IssuedToken(access_token=token, expires_at=expires_at)

    def authenticate(self, credential: str) -> User:
        return self._authentication.authenticate(credential)

    def attributes_for(self, credential: str) -> Mapping[str, str | tuple[str, ...]]:
        return self.authenticate(credential).attribute_map()
