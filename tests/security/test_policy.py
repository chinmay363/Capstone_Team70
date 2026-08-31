from dataclasses import replace

import pytest

from hp_rag.domain.models import (
    ClearanceLevel,
    DecisionEffect,
    DocumentChunk,
    LifecycleStatus,
    Policy,
    PolicyRule,
    Role,
    User,
)
from hp_rag.exceptions import AuthorizationDeniedError
from hp_rag.interfaces.providers import PolicyEngine
from hp_rag.policy import PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine


def make_user(**changes: object) -> User:
    user = User(
        user_id="usr-001",
        role=Role("researcher"),
        department="research",
        clearance_level=ClearanceLevel.L2,
        dataset_scope=frozenset({"enron"}),
        purpose="research",
        status="active",
    )
    return replace(user, **changes)


def make_resource(**changes: object) -> DocumentChunk:
    chunk = DocumentChunk(
        dataset="enron",
        document_id="doc-1",
        chunk_id="doc-1:0",
        chunk_index=0,
        content="Protected email content",
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"researcher"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
    )
    return replace(chunk, **changes)


def make_policy() -> Policy:
    return Policy(
        policy_id="policy-1",
        name="research-enron",
        rules=(PolicyRule("request.purpose", "equals", "research"),),
    )


def make_pep(engine: PolicyEngine | None = None) -> PolicyEnforcementPoint:
    return PolicyEnforcementPoint(PolicyInformationPoint(), engine or RuleBasedPolicyEngine())


def request_attributes(**changes: str) -> dict[str, str]:
    values = {"purpose": "research", "dataset": "enron"}
    values.update(changes)
    return values


def test_allowed_user_receives_explicit_allow() -> None:
    decision = make_pep().enforce(make_user(), make_resource(), request_attributes(), make_policy())

    assert decision.effect is DecisionEffect.ALLOW


@pytest.mark.parametrize(
    ("user_changes", "resource_changes", "request_changes"),
    [
        ({"clearance_level": ClearanceLevel.L1}, {}, {}),
        ({"role": Role("analyst")}, {}, {}),
        ({"department": "legal"}, {}, {}),
        ({}, {}, {"purpose": "operations"}),
        ({"dataset_scope": frozenset({"other"})}, {}, {}),
        ({}, {"lifecycle_status": LifecycleStatus.DELETED}, {}),
    ],
)
def test_policy_denies_incompatible_context(
    user_changes: dict[str, object], resource_changes: dict[str, object], request_changes: dict[str, str]
) -> None:
    decision = make_pep().decide(
        make_user(**user_changes), make_resource(**resource_changes), request_attributes(**request_changes), make_policy()
    )

    assert decision.effect is DecisionEffect.DENY
    with pytest.raises(AuthorizationDeniedError):
        make_pep().enforce(
            make_user(**user_changes), make_resource(**resource_changes), request_attributes(**request_changes), make_policy()
        )


def test_missing_policy_fails_closed() -> None:
    decision = make_pep().decide(make_user(), make_resource(), request_attributes(), None)

    assert decision.effect is DecisionEffect.DENY


class UnavailablePolicyEngine(PolicyEngine):
    def evaluate(self, context):
        raise RuntimeError("PDP unavailable")


def test_policy_engine_failure_fails_closed() -> None:
    decision = make_pep(UnavailablePolicyEngine()).decide(
        make_user(), make_resource(), request_attributes(), make_policy()
    )

    assert decision.effect is DecisionEffect.DENY
    assert "unavailable" in decision.reason
