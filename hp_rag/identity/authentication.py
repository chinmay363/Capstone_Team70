"""Signed bearer-token authentication that fails closed on every parse error."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone

from hp_rag.domain.models import User
from hp_rag.exceptions import AuthenticationError, InactiveUserError, ResourceNotFoundError
from hp_rag.identity.repositories import UserRepository
from hp_rag.interfaces.providers import AuthenticationProvider


def _encode_part(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode_part(value: str) -> bytes:
    if not value or "=" in value:
        raise ValueError("Credential encoding is not canonical.")
    padding = "=" * (-len(value) % 4)
    decoded = base64.urlsafe_b64decode((value + padding).encode("ascii"))
    if _encode_part(decoded) != value:
        raise ValueError("Credential encoding is not canonical.")
    return decoded


class HMACTokenCodec:
    """Issues and validates compact, versioned HMAC-SHA-256 bearer tokens.

    The signing key is injected by a dedicated secret source at composition
    time. It is never obtained from a document store or embedded in code.
    """

    _version = "hp-rag-iam-v1"

    def __init__(self, signing_key: bytes, issuer: str, ttl: timedelta):
        if len(signing_key) < 32:
            raise ValueError("IAM signing key must contain at least 32 bytes.")
        if not issuer:
            raise ValueError("IAM issuer is required.")
        if ttl <= timedelta(0):
            raise ValueError("IAM token TTL must be positive.")
        self._signing_key = signing_key
        self._issuer = issuer
        self._ttl = ttl

    def issue(self, user_id: str, now: datetime | None = None) -> tuple[str, datetime]:
        issued_at = now or datetime.now(timezone.utc)
        if issued_at.tzinfo is None:
            raise ValueError("Token issue time must be timezone-aware.")
        expires_at = issued_at + self._ttl
        payload = {
            "exp": int(expires_at.timestamp()),
            "iat": int(issued_at.timestamp()),
            "iss": self._issuer,
            "sub": user_id,
            "ver": self._version,
        }
        payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_part = _encode_part(payload_bytes)
        signature = hmac.new(self._signing_key, payload_part.encode("ascii"), hashlib.sha256).digest()
        return f"{self._version}.{payload_part}.{_encode_part(signature)}", expires_at

    def subject(self, credential: str, now: datetime | None = None) -> str:
        try:
            version, payload_part, signature_part = credential.split(".")
            if version != self._version:
                raise AuthenticationError("Credential version is not accepted.")
            expected_signature = hmac.new(
                self._signing_key, payload_part.encode("ascii"), hashlib.sha256
            ).digest()
            supplied_signature = _decode_part(signature_part)
            if not hmac.compare_digest(expected_signature, supplied_signature):
                raise AuthenticationError("Credential signature is invalid.")
            payload = json.loads(_decode_part(payload_part).decode("utf-8"))
            if not isinstance(payload, dict):
                raise AuthenticationError("Credential payload is invalid.")
            if payload.get("ver") != self._version or payload.get("iss") != self._issuer:
                raise AuthenticationError("Credential issuer is invalid.")
            subject = payload.get("sub")
            expires_at = payload.get("exp")
            issued_at = payload.get("iat")
            if not isinstance(subject, str) or not subject:
                raise AuthenticationError("Credential subject is invalid.")
            if not isinstance(expires_at, int) or not isinstance(issued_at, int) or issued_at > expires_at:
                raise AuthenticationError("Credential lifetime is invalid.")
            current_time = now or datetime.now(timezone.utc)
            if current_time.tzinfo is None:
                raise ValueError("Credential validation time must be timezone-aware.")
            if current_time.timestamp() >= expires_at:
                raise AuthenticationError("Credential has expired.")
            return subject
        except (AttributeError, UnicodeDecodeError, ValueError, KeyError, TypeError, binascii.Error, json.JSONDecodeError) as exc:
            if isinstance(exc, AuthenticationError):
                raise
            raise AuthenticationError("Credential is malformed.") from exc


class TokenAuthenticationProvider(AuthenticationProvider):
    """Maps a valid bearer token to a current, active user record."""

    def __init__(self, codec: HMACTokenCodec, users: UserRepository):
        self._codec = codec
        self._users = users

    def authenticate(self, credential: str) -> User:
        if not credential:
            raise AuthenticationError("Credential is required.")
        user_id = self._codec.subject(credential)
        try:
            user = self._users.get(user_id)
        except ResourceNotFoundError as exc:
            raise AuthenticationError("Credential subject is not active.") from exc
        if not user.is_active:
            raise InactiveUserError("Identity is inactive.")
        return user
