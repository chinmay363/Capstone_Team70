"""Phase 19 backend API contract and authorization-boundary tests."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from hp_rag.api import ApiRequest, FrontendApiService, FrontendHttpApplication
from hp_rag.api.preparation import BackendReadiness
from hp_rag.domain.models import ClearanceLevel, ContextCitation, GenerationResult, Role, User
from hp_rag.exceptions import AuthorizationDeniedError


class FakeIAM:
    def __init__(self, user): self.user = user
    def authenticate(self, credential):
        if credential != "valid-token": raise AuthorizationDeniedError("invalid")
        return self.user
    def issue_token(self, user_id):
        return SimpleNamespace(access_token=f"issued:{user_id}", expires_at=datetime(2030, 1, 1, tzinfo=timezone.utc))


class FakeEmbeddings:
    def __init__(self): self.calls = []
    def embed_query(self, dataset, request_id, query): self.calls.append((dataset, request_id, query)); return (1.0, 0.0)


class FakeGeneration:
    def generate(self, request, credential, vector):
        return GenerationResult(request.request_id, "Authorized answer", "model", citations=(ContextCitation("enron", "doc-1", "doc-1:v1:chunk:0", 0, 1),))


class FakePEP:
    def authorize(self, user, resource, attributes, policy): return object()


class FakeObservability:
    def __init__(self): self.events = []
    def record(self, event_type, **kwargs): self.events.append((event_type, kwargs))
    def monitoring_snapshot(self): return SimpleNamespace(event_counts={"api:ok": 1}, failure_counts={})


class FakeUsers:
    def __init__(self, users): self.users = {user.user_id: user for user in users}
    def get(self, user_id): return self.users[user_id]
    def list(self): return tuple(self.users.values())
    def put(self, user): self.users[user.user_id] = user


class FakeLoginProvider:
    def authenticate_login(self, user_id, password):
        if (user_id, password) != ("frontend-user", "correct-password"):
            raise AuthorizationDeniedError("invalid credentials")
        return user_id


def user(role="researcher"):
    return User("frontend-user", Role(role), "research", ClearanceLevel.L3, frozenset({"enron"}), "research", "active")


def service(identity=None):
    principal = identity or user()
    runtime = SimpleNamespace(
        iam=FakeIAM(principal), embeddings=FakeEmbeddings(), generation=FakeGeneration(), pep=FakePEP(),
        observability=FakeObservability(), storage=SimpleNamespace(list_metadata=lambda: ()), policies=SimpleNamespace(list=lambda: ()),
    )
    return FrontendApiService(runtime, FakeUsers((principal,))), runtime


def test_query_is_backend_driven_and_returns_only_authorized_response_and_citations() -> None:
    value, runtime = service()

    result = value.query("valid-token", {"question": "private query", "dataset": "enron", "purpose": "research", "top_k": 3})

    assert result["response"] == "Authorized answer"
    assert result["citations"] == [{"dataset": "enron", "document_id": "doc-1", "chunk_id": "doc-1:v1:chunk:0", "chunk_index": 0, "version": 1, "metadata": {}}]
    assert runtime.embeddings.calls and runtime.embeddings.calls[0][2] == "private query"
    assert not hasattr(runtime.embeddings, "repository")


def test_http_controller_rejects_missing_bearer_before_any_service_action() -> None:
    value, runtime = service()
    response = FrontendHttpApplication(value).handle(ApiRequest("POST", "/query", {}, {"question": "DO_NOT_LEAK", "dataset": "enron", "purpose": "research"}))

    assert response.status == 401
    assert "DO_NOT_LEAK" not in repr(response.body)
    assert not runtime.embeddings.calls


def test_login_route_is_the_only_route_that_does_not_require_a_bearer_token() -> None:
    value, _ = service()
    value._login_provider = FakeLoginProvider()

    response = FrontendHttpApplication(value).handle(ApiRequest(
        "POST", "/auth/login", {}, {"user_id": "frontend-user", "password": "correct-password"},
    ))

    assert response.status == 200
    assert response.body["user"]["user_id"] == "frontend-user"
    assert isinstance(response.body["access_token"], str)


def test_health_exposes_readiness_and_query_is_not_ready_before_bootstrap() -> None:
    value, _ = service()
    readiness = BackendReadiness(); value._readiness = readiness
    application = FrontendHttpApplication(value)
    health = application.handle(ApiRequest("GET", "/health", {}))
    assert health.status == 503 and health.body["status"] == "INITIALIZING"
    readiness.ready()
    health = application.handle(ApiRequest("GET", "/health", {}))
    assert health.status == 200 and health.body["status"] == "READY"


def test_non_admin_document_list_is_denied_by_backend_not_frontend_role_hint() -> None:
    value, runtime = service(user("researcher"))
    response = FrontendHttpApplication(value).handle(ApiRequest("GET", "/admin/documents", {"authorization": "Bearer valid-token"}, query={"dataset": "enron"}))

    assert response.status == 403
    assert runtime.observability.events[-1][0] == "ADMIN_OPERATION"


def test_admin_document_status_serializer_never_exposes_policy_or_key_metadata() -> None:
    value, runtime = service(user("admin"))
    metadata = SimpleNamespace(dataset="enron", document_id="doc-1", version=2, lifecycle_status=SimpleNamespace(value="active"), access_policy_id="internal-policy", encryption_key_id="secret-key")
    runtime.storage = SimpleNamespace(list_metadata=lambda: (metadata,))

    documents = value.list_documents("valid-token", "enron")

    assert documents == [{"document_id": "doc-1", "dataset": "enron", "version": 2, "lifecycle": "active", "chunk_count": 1}]
    assert "internal-policy" not in repr(documents)
    assert "secret-key" not in repr(documents)


def test_admin_document_add_and_delete_notify_corpus_change_listener() -> None:
    principal = user("admin")
    _, runtime = service(principal)
    runtime.continual_learning = SimpleNamespace(ingest=lambda request_id, document, user_id, credential: SimpleNamespace(
        request_id=request_id, document_id=document.document_id, version=document.version, status="active", chunk_ids=("c",)))
    runtime.deletion = SimpleNamespace(delete=lambda request, credential: SimpleNamespace(
        request_id=request.request_id, document_id=request.document_id, deleted_chunk_ids=("c",)))
    changes = []
    value = FrontendApiService(runtime, FakeUsers((principal,)), corpus_change_listener=lambda: changes.append("changed"))

    value.ingest_document("valid-token", {"dataset": "enron", "document_id": "doc-9", "source_reference": "local-demo", "content": "text"})
    value.delete_document("valid-token", "enron", "doc-9", "cleanup")

    assert changes == ["changed", "changed"]


def test_query_reports_why_an_answer_was_not_released() -> None:
    value, runtime = service()
    runtime.generation = SimpleNamespace(generate=lambda request, credential, vector: GenerationResult(
        request.request_id, "I don't know.", "model", release_outcome="withheld_by_privacy_gate"))
    result = value.query("valid-token", {"question": "q", "dataset": "enron", "purpose": "research"})
    assert result["release_outcome"] == "withheld_by_privacy_gate" and result["privacy_release"] is False


class RecordingLoginProvider(FakeLoginProvider):
    def __init__(self):
        self.passwords = {}

    def set_password(self, user_id, password):
        self.passwords[user_id] = password


def _user_payload(user_id="new-analyst", **extra):
    payload = {"dataset": "enron", "user_id": user_id, "role": "researcher", "department": "research", "clearance_level": "L2",
               "purpose": "research", "status": "active", "dataset_scope": ["enron"], "access_labels": ["Legal"]}
    payload.update(extra)
    return payload


def test_admin_creating_a_user_sets_a_password_that_is_never_echoed() -> None:
    import pytest
    from hp_rag.exceptions import ConfigurationError

    value, _ = service(user("admin"))
    value._login_provider = login = RecordingLoginProvider()

    with pytest.raises(ConfigurationError):
        value.upsert_user("valid-token", "enron", _user_payload())
    with pytest.raises(ConfigurationError):
        value.upsert_user("valid-token", "enron", _user_payload(password="short"))

    result = value.upsert_user("valid-token", "enron", _user_payload(password="a-long-enough-password"))

    assert login.passwords == {"new-analyst": "a-long-enough-password"}
    assert "a-long-enough-password" not in repr(result)
    assert result["access_labels"] == ["legal"]


def test_admin_can_edit_an_existing_user_without_changing_the_password() -> None:
    value, _ = service(user("admin"))
    value._login_provider = login = RecordingLoginProvider()

    result = value.upsert_user("valid-token", "enron", _user_payload("frontend-user", role="admin", clearance_level="L4", access_labels=["legal", "pii"]))

    assert login.passwords == {}
    assert result["clearance_level"] == "L4" and result["access_labels"] == ["legal", "pii"]
    assert value._users.get("frontend-user").clearance_level == ClearanceLevel.L4


def test_spent_privacy_budget_is_reported_as_429_not_an_outage() -> None:
    from hp_rag.exceptions import PrivacyBudgetExhaustedError

    class SpentBudgetService:
        def query(self, credential, payload):
            raise PrivacyBudgetExhaustedError("Privacy budget output:enron cannot fund the output operation.")

    response = FrontendHttpApplication(SpentBudgetService()).handle(ApiRequest(
        "POST", "/query", {"Authorization": "Bearer token"}, {"question": "q", "dataset": "enron", "purpose": "research"},
    ))
    assert response.status == 429
    assert "output:enron" not in str(response.body)
