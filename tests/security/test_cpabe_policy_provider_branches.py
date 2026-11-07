"""Lightweight branch coverage for CP-ABE and policy fail-closed boundaries."""

from __future__ import annotations

import base64
import subprocess
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hp_rag.core.exceptions import ConfigurationError, EncryptionError, ExternalServiceError, PolicyEvaluationError
from hp_rag.core.models import ClearanceLevel, DocumentChunk, Policy, PolicyContext, PolicyRule, Role, User
from hp_rag.encryption import CPABEPolicyTranslator, OpenABEDockerProvider
from hp_rag.policy.capabilities import AuthorizationGrant
from hp_rag.policy.engine import RuleBasedPolicyEngine
from hp_rag.policy.information import PolicyInformationPoint
from hp_rag.policy.repositories import FilePolicyRepository



def _user(**changes: object) -> User:
    values = {
        "user_id": "user", "role": Role("researcher"), "department": "research",
        "clearance_level": ClearanceLevel.L2, "dataset_scope": frozenset({"enron"}),
        "purpose": "research", "status": "active",
    }
    values.update(changes)
    return User(**values)


def _resource(**changes: object) -> DocumentChunk:
    values = {
        "dataset": "enron", "document_id": "doc", "chunk_id": "doc:0", "chunk_index": 0,
        "content": "content", "required_clearance": ClearanceLevel.L2,
        "allowed_roles": frozenset({"researcher"}), "allowed_departments": frozenset({"research"}),
        "purpose": "research",
    }
    values.update(changes)
    return DocumentChunk(**values)


def _request(**changes: str) -> dict[str, str]:
    values = {"purpose": "research", "dataset": "enron"}
    values.update(changes)
    return values


def _grant(clearance: str = "L2") -> AuthorizationGrant:
    now = datetime.now(timezone.utc)
    return AuthorizationGrant("user", "doc:0", "policy", "researcher", "research", clearance, "enron", "research", now, now + timedelta(minutes=1), "signature")


def test_cpabe_translation_covers_optional_constraints_and_invalid_attributes() -> None:
    translator = CPABEPolicyTranslator()
    chunk = DocumentChunk(
        "enron", "doc", "doc:0", 0, "content", access_policy_id="policy",
        allowed_roles=frozenset({"researcher", "admin"}),
        allowed_departments=frozenset({"research"}),
        required_clearance=ClearanceLevel.L2, purpose="research & review",
    )

    assert translator.expression_for(chunk) == "dataset_enron and (role_admin or role_researcher) and department_research and clearance_L2 and purpose_research___review and version_1 and lifecycle_active"
    assert translator.expression_for(replace(chunk, allowed_roles=frozenset(), allowed_departments=frozenset(), required_clearance=None, purpose=None)) == "dataset_enron and version_1 and lifecycle_active"
    assert translator.expression_for(replace(chunk, access_labels=frozenset({"pii", "finance"}), version=3)).endswith(
        "purpose_research___review and label_finance and label_pii and version_3 and lifecycle_active"
    )
    assert translator.attributes_for(_grant())[-3:] == ("clearance_L0", "clearance_L1", "clearance_L2")
    with pytest.raises(EncryptionError):
        translator.expression_for(replace(chunk, access_policy_id=None))
    with pytest.raises(EncryptionError):
        translator.attributes_for(_grant("L9"))
    with pytest.raises(EncryptionError):
        translator._attribute("role", "   ")


def test_openabe_provider_validates_inputs_and_provider_responses(tmp_path, monkeypatch) -> None:
    with pytest.raises(ConfigurationError):
        OpenABEDockerProvider("bad image", str(tmp_path.resolve()))
    with pytest.raises(ConfigurationError):
        OpenABEDockerProvider("image", "relative")
    provider = OpenABEDockerProvider("image", str(tmp_path.resolve()))

    with pytest.raises(EncryptionError):
        provider.protect_dek(b"short", "dataset_enron")
    with pytest.raises(EncryptionError):
        provider.protect_dek(b"x" * 32, " ")
    with pytest.raises(EncryptionError):
        provider.issue_user_key(" ", ("role_researcher",))
    with pytest.raises(EncryptionError):
        provider.issue_user_key("user", ("", " "))
    with pytest.raises(EncryptionError):
        provider.recover_dek(b"", "/authority/users/a.key")
    with pytest.raises(ConfigurationError):
        provider.recover_dek(b"cipher", "/authority/../escape.key")
    assert provider.has_issued_user_key("user", ()) is False

    monkeypatch.setattr(provider, "setup", lambda: None)
    monkeypatch.setattr(provider, "_run", lambda *_args: base64.b64encode(b"envelope").decode("ascii"))
    assert provider.protect_dek(b"x" * 32, "dataset_enron") == b"envelope"
    monkeypatch.setattr(provider, "_run", lambda *_args: "not base64")
    with pytest.raises(EncryptionError):
        provider.protect_dek(b"x" * 32, "dataset_enron")
    monkeypatch.setattr(provider, "_run", lambda *_args: base64.b64encode(b"short").decode("ascii"))
    with pytest.raises(EncryptionError):
        provider.recover_dek(b"cipher", "/authority/users/a.key")


def test_openabe_dispatch_maps_runtime_failures_to_safe_errors(tmp_path, monkeypatch) -> None:
    provider = OpenABEDockerProvider("image", str(tmp_path.resolve()))
    monkeypatch.setattr("hp_rag.security.encryption.openabe.subprocess.run", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("docker absent")))
    with pytest.raises(ExternalServiceError):
        provider._run("echo")
    monkeypatch.setattr("hp_rag.security.encryption.openabe.subprocess.run", lambda *_args, **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("docker", 1)))
    with pytest.raises(ExternalServiceError):
        provider._run("echo")
    monkeypatch.setattr("hp_rag.security.encryption.openabe.subprocess.run", lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout=b""))
    with pytest.raises(EncryptionError):
        provider._run("echo")


def test_file_policy_repository_persists_and_rejects_malformed_state(tmp_path) -> None:
    path = tmp_path / "policies.json"
    repository = FilePolicyRepository(path)
    policy = Policy("policy", "research", (PolicyRule("request.purpose", "equals", "research"),))
    repository.create(policy)
    assert repository.get("policy") == policy
    assert repository.list() == (policy,)
    with pytest.raises(PolicyEvaluationError):
        repository.create(policy)
    assert repository.delete("missing") is False
    assert repository.delete("policy") is True
    path.write_text('{"bad": {"rules": "not-a-list"}}', encoding="utf-8")
    with pytest.raises(ConfigurationError):
        repository.list()


@pytest.mark.parametrize("rule", (
    PolicyRule("missing_prefix", "equals", "x"),
    PolicyRule("request.unknown", "equals", "x"),
    PolicyRule("request.purpose", "unsupported", "x"),
    PolicyRule("request.purpose", "at_least", "not-a-number"),
))
def test_policy_engine_rejects_unevaluable_rules(rule: PolicyRule) -> None:
    context = PolicyContext(_user(), _resource(), _request(), Policy("policy", "name", (rule,)))
    with pytest.raises(PolicyEvaluationError):
        RuleBasedPolicyEngine().evaluate(context)


def test_policy_information_point_rejects_inactive_missing_and_mismatched_inputs() -> None:
    pip = PolicyInformationPoint()
    policy = Policy("policy", "name", ())
    with pytest.raises(PolicyEvaluationError):
        pip.collect(_user(status="disabled"), _resource(), _request(), policy)
    with pytest.raises(PolicyEvaluationError):
        pip.collect(_user(), _resource(), {"purpose": "research"}, policy)
    with pytest.raises(PolicyEvaluationError):
        pip.collect(_user(), _resource(), _request(dataset="other"), policy)


def test_cpabe_user_attributes_carry_grant_labels_version_and_lifecycle() -> None:
    now = datetime.now(timezone.utc)
    grant = AuthorizationGrant(
        "user", "doc:0", "policy", "researcher", "research", "L1", "enron", "research", now, now + timedelta(minutes=1), "signature",
        access_labels=("finance", "pii"), resource_version=3, resource_lifecycle="active",
    )
    attributes = CPABEPolicyTranslator().attributes_for(grant)
    assert attributes[-4:] == ("label_finance", "label_pii", "version_3", "lifecycle_active")
