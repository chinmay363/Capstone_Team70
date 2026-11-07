"""Per-document attribute-based access: assignment, PDP labels, grant binding."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from hp_rag.api.service import FrontendApiService
from hp_rag.domain.models import (
    ClearanceLevel, DataClassificationResult, DecisionEffect, DocumentChunk, LifecycleStatus,
    PIIStatus, Policy, PolicyContext, PolicyDecision, PolicyRule, PrivacyLevel, Role,
    SensitivityClassification, SensitivityLevel, User, UserAttribute,
)
from hp_rag.exceptions import AuthorizationDeniedError, ConfigurationError, PolicyEvaluationError
from hp_rag.policy import AuthorizationGrantIssuer, RuleBasedPolicyEngine
from hp_rag.policy.assignment import DocumentSecurityAttributes, PolicyAssignmentConfiguration, PolicyAssignmentService
from hp_rag.security.encryption import CPABEPolicyTranslator


def _configuration(**changes) -> PolicyAssignmentConfiguration:
    values = dict(
        clearance_by_sensitivity={SensitivityLevel.LOW: ClearanceLevel.L1, SensitivityLevel.MEDIUM: ClearanceLevel.L2, SensitivityLevel.HIGH: ClearanceLevel.L3},
        allowed_roles=frozenset({"admin", "researcher"}), allowed_departments=frozenset({"research"}),
        purpose="research", retention_policy="test",
        known_labels=frozenset({"finance", "legal", "pii"}), pii_label="pii",
    )
    values.update(changes)
    return PolicyAssignmentConfiguration(**values)


def _chunk(level=SensitivityLevel.LOW, pii=PIIStatus.NONE_DETECTED, **security) -> DocumentChunk:
    classification = DataClassificationResult(pii, (), SensitivityClassification(level, "test", "test"), PrivacyLevel(level.value))
    return DocumentChunk("enron", "doc", "doc:v1:chunk:0", 0, "text", classification=classification, source_security_metadata=security)


def _user(labels=(), **changes) -> User:
    user = User("u", Role("researcher"), "research", ClearanceLevel.L3, frozenset({"enron"}), "research", "active",
                (UserAttribute("access_labels", tuple(labels)),))
    return replace(user, **changes)


def test_document_attributes_override_defaults_and_add_labels() -> None:
    chunk = _chunk(allowed_roles="['analyst', 'admin']", allowed_departments="finance", required_clearance="L2", security_labels="Finance, legal")
    assigned = PolicyAssignmentService(_configuration()).assign(chunk).chunk
    assert assigned.allowed_roles == {"analyst", "admin"}
    assert assigned.allowed_departments == {"finance"}
    assert assigned.required_clearance is ClearanceLevel.L2
    assert assigned.access_labels == {"finance", "legal"}


def test_documents_without_attributes_keep_configured_defaults() -> None:
    assigned = PolicyAssignmentService(_configuration()).assign(_chunk(SensitivityLevel.MEDIUM)).chunk
    assert assigned.allowed_roles == {"admin", "researcher"} and assigned.allowed_departments == {"research"}
    assert assigned.required_clearance is ClearanceLevel.L2 and assigned.access_labels == frozenset()


def test_document_can_raise_but_never_lower_classifier_clearance() -> None:
    service = PolicyAssignmentService(_configuration())
    assert service.assign(_chunk(SensitivityLevel.HIGH, required_clearance="L1")).chunk.required_clearance is ClearanceLevel.L3
    assert service.assign(_chunk(SensitivityLevel.LOW, required_clearance="L4")).chunk.required_clearance is ClearanceLevel.L4


def test_detected_pii_adds_pii_label_and_unknown_labels_are_rejected() -> None:
    service = PolicyAssignmentService(_configuration())
    assert service.assign(_chunk(pii=PIIStatus.DETECTED)).chunk.access_labels == {"pii"}
    with pytest.raises(PolicyEvaluationError, match="secret-project"):
        service.assign(_chunk(security_labels="secret-project"))
    with pytest.raises(PolicyEvaluationError):
        DocumentSecurityAttributes.parse({"required_clearance": "L9"})


def _decide(user: User, resource: DocumentChunk) -> PolicyDecision:
    policy = Policy("p", "p", (PolicyRule("request.purpose", "equals", "research"),))
    return RuleBasedPolicyEngine().evaluate(PolicyContext(user, replace(resource, access_policy_id="p"), {"dataset": "enron", "purpose": "research", "request_id": "r"}, policy))


def test_policy_engine_requires_every_resource_label() -> None:
    resource = replace(_chunk(), allowed_roles=frozenset({"researcher"}), access_labels=frozenset({"finance", "pii"}))
    assert _decide(_user(("finance",)), resource).effect is DecisionEffect.DENY
    assert _decide(_user(("finance", "pii", "legal")), resource).effect is DecisionEffect.ALLOW
    assert _decide(_user(), replace(resource, access_labels=frozenset())).effect is DecisionEffect.ALLOW


def test_grant_binds_labels_version_and_lifecycle_and_detects_tampering() -> None:
    issuer = AuthorizationGrantIssuer(b"k" * 32)
    resource = replace(_chunk(), access_policy_id="p", purpose="research", version=4, access_labels=frozenset({"finance"}))
    grant = issuer.issue(_user(("finance", "legal")), resource, PolicyDecision(DecisionEffect.ALLOW, "p", "ok"))
    assert grant.access_labels == ("finance",) and grant.resource_version == 4 and grant.resource_lifecycle == "active"
    issuer.verify(grant)
    for tampered in (replace(grant, access_labels=("finance", "legal")), replace(grant, resource_version=5), replace(grant, resource_lifecycle="deleted")):
        with pytest.raises(AuthorizationDeniedError):
            issuer.verify(tampered)
    attributes = CPABEPolicyTranslator().attributes_for(grant)
    expression = CPABEPolicyTranslator().expression_for(resource)
    for required in ("label_finance", "version_4", "lifecycle_active"):
        assert required in attributes and required in expression
    assert "version_4" not in CPABEPolicyTranslator().attributes_for(replace(grant, resource_version=3))


def test_admin_access_payload_maps_to_document_security_metadata() -> None:
    metadata = FrontendApiService._security_metadata({"allowed_roles": ["researcher"], "allowed_departments": ["finance", "research"], "labels": ["finance"], "required_clearance": "l2"})
    assert metadata == {"allowed_roles": "researcher", "allowed_departments": "finance,research", "security_labels": "finance", "required_clearance": "L2"}
    assert FrontendApiService._security_metadata(None) == {}
    with pytest.raises(ConfigurationError):
        FrontendApiService._security_metadata({"required_clearance": "L7"})
    with pytest.raises(ConfigurationError):
        FrontendApiService._security_metadata({"owner": "me"})


def test_existing_demo_users_get_default_labels_once(tmp_path) -> None:
    from hp_rag.api.local_demo import DEMO_ACCESS_LABELS, _ensure_demo_user_labels
    from hp_rag.identity import FileUserRepository

    users = FileUserRepository(tmp_path / "users.json")
    users.put(User("demo-admin", Role("admin"), "research", ClearanceLevel.L4, frozenset({"enron"}), "research", "active"))
    users.put(User("demo-researcher", Role("researcher"), "research", ClearanceLevel.L3, frozenset({"enron"}), "research", "active",
                   (UserAttribute("access_labels", ("legal",)),)))
    _ensure_demo_user_labels(users)
    assert users.get("demo-admin").access_labels == DEMO_ACCESS_LABELS
    assert users.get("demo-researcher").access_labels == {"legal"}
