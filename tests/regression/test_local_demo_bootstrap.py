"""Local-demo bootstrap and HTTP composition tests.

The HTTP flow uses test doubles only for external providers; real OpenABE,
MinIO, Ollama, OpenDP, TenSEAL, and FAISS remain covered by their dedicated
provider/integration suites.  IAM, PEP, token issuance, local password
verification, audit authorization, and the actual HTTP adapter are exercised.
"""

from __future__ import annotations

import json
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib import error, request

import pytest

from hp_rag.api.http import FrontendHttpApplication, serve
from hp_rag.api.local_demo import LocalAuditReader, LocalDemoPaths, LocalPasswordLoginProvider, LocalRuntimeSecretStore, bootstrap_local_secrets, bootstrap_local_users
from hp_rag.api.service import FrontendApiService
from hp_rag.audit import AuditAccessService, AuditIntegrityService, AuditService, FileAuditRepository, MonitoringService, ObservabilityService
from hp_rag.config import Settings
from hp_rag.domain.models import ClearanceLevel, ContextCitation, DocumentChunk, GenerationResult, Policy, PolicyRule, Role
from hp_rag.exceptions import AuthorizationDeniedError
from hp_rag.identity import FileUserRepository, HMACTokenCodec, IAMService
from hp_rag.policy import AuthorizationGrantIssuer, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("HP_RAG_LOCAL_DEMO", "true")
    monkeypatch.setenv("HP_RAG_ENVIRONMENT", "development")
    return Settings.from_environment({
        "HP_RAG_LOCAL_DEMO": "true", "HP_RAG_ENVIRONMENT": "development", "HP_RAG_STORAGE_ROOT": str(tmp_path / "var"),
        "HP_RAG_DATA_ROOT": str(tmp_path / "data"), "HP_RAG_AUDIT_LOG": str(tmp_path / "var" / "audit" / "events.jsonl"),
    }, repository_root=tmp_path)


def test_local_bootstrap_writes_random_secrets_and_hashed_credentials_only(settings: Settings) -> None:
    passwords = {name: secrets.token_urlsafe(18) for name in ("demo-admin", "demo-researcher", "demo-restricted")}
    bootstrap_local_secrets(settings)
    bootstrap_local_users(settings, passwords=passwords)
    paths = LocalDemoPaths.for_settings(settings)
    assert paths.secrets.exists() and paths.users.exists() and paths.credentials.exists()
    contents = paths.credentials.read_text(encoding="utf-8")
    assert passwords["demo-admin"] not in contents
    assert "verifier" in contents and "salt" in contents
    users = FileUserRepository(paths.users)
    login = LocalPasswordLoginProvider(users, paths.credentials)
    assert login.authenticate_login("demo-admin", passwords["demo-admin"]) == "demo-admin"
    with pytest.raises(Exception):
        login.authenticate_login("demo-admin", "wrong-password")
    assert LocalRuntimeSecretStore(paths.secrets).load().iam_signing_key



def test_admin_set_password_creates_a_hashed_login_for_a_new_user(settings: Settings) -> None:
    passwords = {name: secrets.token_urlsafe(18) for name in ("demo-admin", "demo-researcher", "demo-restricted")}
    bootstrap_local_users(settings, passwords=passwords)
    paths = LocalDemoPaths.for_settings(settings)
    users = FileUserRepository(paths.users)
    login = LocalPasswordLoginProvider(users, paths.credentials)
    researcher = users.get("demo-researcher")
    users.put(type(researcher)("new-analyst", researcher.role, researcher.department, researcher.clearance_level,
                               researcher.dataset_scope, researcher.purpose, "active"))

    login.set_password("new-analyst", "brand-new-password-1")
    login.set_password("demo-researcher", "replacement-password")

    contents = paths.credentials.read_text(encoding="utf-8")
    assert "brand-new-password-1" not in contents and "replacement-password" not in contents
    assert login.authenticate_login("new-analyst", "brand-new-password-1") == "new-analyst"
    assert login.authenticate_login("demo-researcher", "replacement-password") == "demo-researcher"
    assert login.authenticate_login("demo-admin", passwords["demo-admin"]) == "demo-admin"
    with pytest.raises(Exception):
        login.authenticate_login("demo-researcher", passwords["demo-researcher"])


@dataclass
class _Record:
    dataset: str
    document_id: str
    version: int
    lifecycle_status: object


class _Storage:
    def __init__(self) -> None: self.active = False
    def list_metadata(self):
        return (_Record("enron", "demo-document", 1, SimpleNamespace(value="active")),) if self.active else ()


class _Continual:
    def __init__(self, storage: _Storage, iam: IAMService) -> None: self._storage, self._iam = storage, iam
    def ingest(self, request_id, document, requested_by, credential):
        assert self._iam.authenticate(credential).user_id == requested_by
        self._storage.active = True
        return SimpleNamespace(request_id=request_id, document_id=document.document_id, version=document.version, status="active", chunk_ids=("demo-document:v1:chunk:0",))


class _Deletion:
    def __init__(self, storage: _Storage, iam: IAMService) -> None: self._storage, self._iam = storage, iam
    def delete(self, request_data, credential):
        assert self._iam.authenticate(credential).user_id == request_data.requested_by
        self._storage.active = False
        return SimpleNamespace(request_id=request_data.request_id, document_id=request_data.document_id, deleted_chunk_ids=("demo-document:v1:chunk:0",))
    def verify(self, request_id): return SimpleNamespace(request_id=request_id, document_id="demo-document", verified=True)


class _Generation:
    def __init__(self, storage: _Storage, pep: PolicyEnforcementPoint) -> None: self._storage, self._pep = storage, pep
    def generate(self, request_data, credential, _vector):
        resource = DocumentChunk("enron", "demo-document", "demo-document:v1:chunk:0", 0, "", allowed_roles=frozenset({"admin", "researcher"}), allowed_departments=frozenset({"research"}), purpose="research", access_policy_id="demo:policy")
        policy = Policy("demo:policy", "Demo policy", (PolicyRule("request.dataset", "equals", "enron"), PolicyRule("request.purpose", "equals", "research")))
        self._pep.authorize(request_data.user, resource, {"dataset": "enron", "purpose": "research", "request_id": request_data.request_id}, policy)
        if not self._storage.active:
            return GenerationResult(request_data.request_id, "I don't know.", "not-invoked")
        return GenerationResult(request_data.request_id, "Authorized protected answer.", "test-provider", citations=(ContextCitation("enron", "demo-document", resource.chunk_id, 0, 1),))


def _json(url: str, method: str = "GET", body: dict | None = None, token: str | None = None) -> tuple[int, object]:
    headers = {"content-type": "application/json"}
    if token: headers["authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    value = request.Request(url, data=data, headers=headers, method=method)
    try:
        with request.urlopen(value, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_local_http_flow_bootstraps_login_authorizes_ingest_query_denial_delete_and_audit(settings: Settings) -> None:
    passwords = {name: secrets.token_urlsafe(18) for name in ("demo-admin", "demo-researcher", "demo-restricted")}
    bootstrap_local_secrets(settings)
    bootstrap_local_users(settings, passwords=passwords)
    paths = LocalDemoPaths.for_settings(settings)
    users = FileUserRepository(paths.users)
    secrets_value = LocalRuntimeSecretStore(paths.secrets).load()
    audit_integrity = AuditIntegrityService(FileAuditRepository(settings.audit_log_path))
    observability = ObservabilityService(AuditService(audit_integrity, secrets_value.audit_pseudonymization_key or b""), MonitoringService())
    iam = IAMService(users, HMACTokenCodec(secrets_value.iam_signing_key, "local-test", settings.iam_token_ttl), observability)
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), AuthorizationGrantIssuer(secrets_value.authorization_capability_key), observability)
    storage = _Storage()
    runtime = SimpleNamespace(
        iam=iam, pep=pep, observability=observability, storage=storage,
        embeddings=SimpleNamespace(embed_query=lambda *_: (1.0, 0.0)), generation=_Generation(storage, pep),
        continual_learning=_Continual(storage, iam), deletion=_Deletion(storage, iam), policies=SimpleNamespace(list=lambda: ()),
    )
    reader = LocalAuditReader(AuditAccessService(iam, pep, audit_integrity, observability))
    application = FrontendHttpApplication(FrontendApiService(runtime, users, LocalPasswordLoginProvider(users, paths.credentials), reader))
    server = serve(application, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/api"
    try:
        _, admin_login = _json(f"{base}/auth/login", "POST", {"user_id": "demo-admin", "password": passwords["demo-admin"]})
        _, researcher_login = _json(f"{base}/auth/login", "POST", {"user_id": "demo-researcher", "password": passwords["demo-researcher"]})
        _, restricted_login = _json(f"{base}/auth/login", "POST", {"user_id": "demo-restricted", "password": passwords["demo-restricted"]})
        admin_token, researcher_token, restricted_token = admin_login["access_token"], researcher_login["access_token"], restricted_login["access_token"]
        status, ingested = _json(f"{base}/admin/documents", "POST", {"dataset": "enron", "document_id": "demo-document", "source_reference": "local", "content": "Protected local demo content.", "version": 1}, admin_token)
        assert status == 201 and ingested["status"] == "active"
        status, result = _json(f"{base}/query", "POST", {"dataset": "enron", "purpose": "research", "question": "What is the demo content?"}, researcher_token)
        assert status == 200 and result["citations"]
        status, _ = _json(f"{base}/query", "POST", {"dataset": "enron", "purpose": "research", "question": "Denied?"}, restricted_token)
        assert status == 403
        status, deleted = _json(f"{base}/admin/documents/demo-document", "DELETE", {"dataset": "enron", "reason": "local demo cleanup"}, admin_token)
        assert status == 200 and deleted["status"] == "deleted"
        status, after = _json(f"{base}/query", "POST", {"dataset": "enron", "purpose": "research", "question": "After deletion?"}, researcher_token)
        assert status == 200 and after["response"] == "I don't know." and not after["citations"]
        status, events = _json(f"{base}/admin/audit?dataset=enron", token=admin_token)
        assert status == 200 and any(event["event_type"] == "LOGIN_SUCCESS" for event in events)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
