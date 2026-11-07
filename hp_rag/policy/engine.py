"""Explicit PDP implementation for configurable resource and request policy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from hp_rag.core.models import (
    DecisionEffect,
    LifecycleStatus,
    PolicyContext,
    PolicyDecision,
    PolicyRule,
)
from hp_rag.core.exceptions import PolicyEvaluationError
from hp_rag.core.protocols import PolicyEngine


class RuleBasedPolicyEngine(PolicyEngine):
    """Evaluates contextual safeguards followed by declarative policy rules.

    The engine is the only component here that produces authorization
    decisions. It returns denial for a policy mismatch and raises only when
    a policy cannot be evaluated safely, allowing the PEP to fail closed.
    """

    def evaluate(self, context: PolicyContext) -> PolicyDecision:
        policy = context.policy
        if policy is None:
            return self._deny(None, "No policy is assigned to the resource.")

        contextual_denial = self._evaluate_contextual_requirements(context)
        if contextual_denial:
            return self._deny(policy.policy_id, contextual_denial)

        for rule in policy.rules:
            if not self._matches(rule, context):
                return self._deny(policy.policy_id, f"Policy rule '{rule.field}' was not satisfied.")
        return PolicyDecision(
            effect=DecisionEffect.ALLOW,
            policy_id=policy.policy_id,
            reason="All resource and policy requirements were satisfied.",
        )

    @staticmethod
    def _deny(policy_id: str | None, reason: str) -> PolicyDecision:
        return PolicyDecision(effect=DecisionEffect.DENY, policy_id=policy_id, reason=reason)

    def _evaluate_contextual_requirements(self, context: PolicyContext) -> str | None:
        user = context.user
        resource = context.resource
        request = context.request_attributes
        if resource.lifecycle_status is not LifecycleStatus.ACTIVE:
            return "Resource is not active."
        if resource.dataset not in user.dataset_scope:
            return "User dataset scope excludes the resource."
        if resource.required_clearance is not None and user.clearance_level < resource.required_clearance:
            return "User clearance is insufficient."
        # Roles and departments are matched case-insensitively ("Research" == "research").
        if resource.allowed_roles and user.role.name.lower() not in {item.lower() for item in resource.allowed_roles}:
            return "User role is not allowed for the resource."
        if resource.allowed_departments and user.department.lower() not in {item.lower() for item in resource.allowed_departments}:
            return "User department is not allowed for the resource."
        if resource.access_labels and not resource.access_labels <= user.access_labels:
            return "User does not hold every accessibility label on the resource."
        if resource.purpose and request["purpose"] != resource.purpose:
            return "Request purpose is not allowed for the resource."
        if user.purpose and request["purpose"] != user.purpose:
            return "Request purpose is not approved for the user."
        return None

    def _matches(self, rule: PolicyRule, context: PolicyContext) -> bool:
        actual = self._resolve(rule.field, context)
        expected = rule.expected_value
        operators: dict[str, Callable[[], bool]] = {
            "equals": lambda: actual == expected,
            "in": lambda: actual in self._as_collection(expected),
            "contains": lambda: expected in self._as_collection(actual),
            "at_least": lambda: int(actual) >= int(expected),
        }
        try:
            return operators[rule.operator]()
        except KeyError as exc:
            raise PolicyEvaluationError(f"Unsupported policy operator '{rule.operator}'.") from exc
        except (TypeError, ValueError) as exc:
            raise PolicyEvaluationError(f"Policy rule '{rule.field}' is not evaluable.") from exc

    @staticmethod
    def _as_collection(value: Any) -> tuple[Any, ...]:
        if isinstance(value, (str, bytes)):
            return (value,)
        try:
            return tuple(value)
        except TypeError:
            return (value,)

    @staticmethod
    def _resolve(field: str, context: PolicyContext) -> Any:
        source_name, separator, attribute_name = field.partition(".")
        if not separator:
            raise PolicyEvaluationError("Policy fields must use a source prefix.")
        if source_name == "user":
            user_attributes = context.user.attribute_map()
            if attribute_name not in user_attributes:
                raise PolicyEvaluationError(f"Unknown user attribute '{attribute_name}'.")
            value = user_attributes[attribute_name]
            if attribute_name == "clearance_level":
                return context.user.clearance_level.value
            return value
        if source_name == "resource":
            if not hasattr(context.resource, attribute_name):
                raise PolicyEvaluationError(f"Unknown resource attribute '{attribute_name}'.")
            value = getattr(context.resource, attribute_name)
            return value.value if hasattr(value, "value") else value
        if source_name == "request":
            try:
                return context.request_attributes[attribute_name]
            except KeyError as exc:
                raise PolicyEvaluationError(f"Unknown request attribute '{attribute_name}'.") from exc
        raise PolicyEvaluationError(f"Unknown policy field source '{source_name}'.")
