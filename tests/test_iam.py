from datetime import datetime, timedelta, timezone

import pytest

from hp_rag.domain.models import ClearanceLevel, Role, User
from hp_rag.exceptions import AuthenticationError, InactiveUserError
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository


SIGNING_KEY = b"test-only-signing-key-with-at-least-thirty-two-bytes"


def make_user(status: str = "active") -> User:
    return User(
        user_id="usr-001",
        role=Role("researcher"),
        department="research",
        clearance_level=ClearanceLevel.L2,
        dataset_scope=frozenset({"enron"}),
        purpose="research",
        status=status,
    )


def make_service(user: User) -> IAMService:
    repository = InMemoryUserRepository((user,))
    codec = HMACTokenCodec(SIGNING_KEY, "test-issuer", timedelta(minutes=5))
    return IAMService(repository, codec)


def test_valid_credential_returns_current_iam_attributes() -> None:
    service = make_service(make_user())
    issued = service.issue_token("usr-001")

    attributes = service.attributes_for(issued.access_token)

    assert attributes["user_id"] == "usr-001"
    assert attributes["role"] == "researcher"
    assert attributes["department"] == "research"
    assert attributes["clearance_level"] == "L2"
    assert attributes["dataset_scope"] == ("enron",)


def test_tampered_credential_is_denied() -> None:
    service = make_service(make_user())
    token = service.issue_token("usr-001").access_token
    tampered = f"{token[:-1]}{'A' if token[-1] != 'A' else 'B'}"

    with pytest.raises(AuthenticationError):
        service.authenticate(tampered)


def test_expired_credential_is_denied() -> None:
    codec = HMACTokenCodec(SIGNING_KEY, "test-issuer", timedelta(seconds=1))
    token, _ = codec.issue("usr-001", now=datetime(2026, 1, 1, tzinfo=timezone.utc))

    with pytest.raises(AuthenticationError):
        codec.subject(token, now=datetime(2026, 1, 1, 0, 0, 2, tzinfo=timezone.utc))


def test_inactive_user_is_denied_after_credential_validation() -> None:
    service = make_service(make_user(status="inactive"))
    codec = HMACTokenCodec(SIGNING_KEY, "test-issuer", timedelta(minutes=5))
    token, _ = codec.issue("usr-001")

    with pytest.raises(InactiveUserError):
        service.authenticate(token)


def test_unknown_token_subject_is_denied() -> None:
    service = make_service(make_user())
    codec = HMACTokenCodec(SIGNING_KEY, "test-issuer", timedelta(minutes=5))
    token, _ = codec.issue("unknown-user")

    with pytest.raises(AuthenticationError):
        service.authenticate(token)
