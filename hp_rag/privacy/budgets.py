"""Independent privacy-budget accounting for each DP operation boundary."""

from __future__ import annotations

from dataclasses import replace

from hp_rag.domain.models import PrivacyBudget, PrivacyOperation
from hp_rag.audit import ObservabilityService
from hp_rag.exceptions import PrivacyBudgetExhaustedError


class PrivacyBudgetManager:
    """Tracks named budgets without conflating embedding, query, and output use."""

    def __init__(self, budgets: tuple[PrivacyBudget, ...], observability: ObservabilityService | None = None) -> None:
        self._budgets = {budget.budget_id: budget for budget in budgets}
        self._observability = observability

    def available(self, budget_id: str) -> PrivacyBudget:
        try:
            return self._budgets[budget_id]
        except KeyError as exc:
            raise PrivacyBudgetExhaustedError(f"Privacy budget {budget_id} is unavailable.") from exc

    def consume(self, budget_id: str, operation: PrivacyOperation) -> PrivacyBudget:
        budget = self.available(budget_id)
        delta = operation.delta or 0.0
        remaining_delta = budget.delta_remaining
        if operation.epsilon > budget.epsilon_remaining or (remaining_delta is not None and delta > remaining_delta):
            self._record(budget, operation, "failure")
            raise PrivacyBudgetExhaustedError(f"Privacy budget {budget_id} is exhausted.")
        updated = replace(
            budget,
            epsilon_consumed=budget.epsilon_consumed + operation.epsilon,
            delta_consumed=budget.delta_consumed + delta,
        )
        self._budgets[budget_id] = updated
        self._record(updated, operation, "success")
        return updated

    def record_blocked(self, budget_id: str, operation: PrivacyOperation) -> None:
        """Record a rejected DP operation without changing its budget."""
        self._record(self.available(budget_id), operation, "failure")

    def _record(self, budget: PrivacyBudget, operation: PrivacyOperation, outcome: str) -> None:
        if self._observability is not None:
            self._observability.record(
                "PRIVACY_BUDGET_CONSUMED",
                service="privacy_budget",
                outcome=outcome,
                resource_id=budget.budget_id,
                metadata={"action": budget.scope, "operation_id": operation.operation_id, "operation_type": operation.operation_type, "epsilon": operation.epsilon, "delta": operation.delta or 0.0},
            )
