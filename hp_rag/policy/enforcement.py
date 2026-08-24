"""Policy Enforcement Point that fails closed before protected operations."""

from __future__ import annotations

from typing import Mapping

from hp_rag.domain.models import DecisionEffect, DocumentChunk, Policy, PolicyDecision, User
from hp_rag.exceptions import AuthorizationDeniedError, PolicyEvaluationError
from hp_rag.interfaces.providers import PolicyEngine
from hp_rag.policy.capabilities import AuthorizationGrant, AuthorizationGrantIssuer
from hp_rag.policy.information import PolicyInformationPoint


class PolicyEnforcementPoint:
    """Coordinates PIP and PDP and stops requests that lack an explicit allow."""

    def __init__(
        self,
        information_point: PolicyInformationPoint,
        policy_engine: PolicyEngine,
        grant_issuer: AuthorizationGrantIssuer | None = None,
    ):
        self._information_point = information_point
        self._policy_engine = policy_engine
        self._grant_issuer = grant_issuer

    def decide(
        self,
        user: User,
        resource: DocumentChunk,
        request_attributes: Mapping[str, str],
        policy: Policy | None,
    ) -> PolicyDecision:
        try:
            context = self._information_point.collect(user, resource, request_attributes, policy)
            decision = self._policy_engine.evaluate(context)
        except Exception:
            return PolicyDecision(
                effect=DecisionEffect.DENY,
                policy_id=policy.policy_id if policy else None,
                reason="Policy evaluation was unavailable or invalid.",
            )
        if not isinstance(decision, PolicyDecision):
            return PolicyDecision(
                effect=DecisionEffect.DENY,
                policy_id=policy.policy_id if policy else None,
                reason="Policy engine returned an invalid decision.",
            )
        if decision.effect is not DecisionEffect.ALLOW:
            return decision
        return decision

    def enforce(
        self,
        user: User,
        resource: DocumentChunk,
        request_attributes: Mapping[str, str],
        policy: Policy | None,
    ) -> PolicyDecision:
        decision = self.decide(user, resource, request_attributes, policy)
        if not decision.is_allowed:
            raise AuthorizationDeniedError("Protected resource access was denied.")
        return decision

    def authorize(
        self,
        user: User,
        resource: DocumentChunk,
        request_attributes: Mapping[str, str],
        policy: Policy | None,
    ) -> AuthorizationGrant:
        """Issue a capability only after the local PIP/PDP/PEP path allows access."""
        if self._grant_issuer is None:
            raise PolicyEvaluationError("The PEP capability issuer is unavailable.")
        decision = self.enforce(user, resource, request_attributes, policy)
        return self._grant_issuer.issue(user, resource, decision)
