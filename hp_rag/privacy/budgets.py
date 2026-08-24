"""Independent privacy-budget accounting for each DP operation boundary."""

from __future__ import annotations

from dataclasses import replace

from hp_rag.domain.models import PrivacyBudget, PrivacyOperation
from hp_rag.exceptions import PrivacyBudgetExhaustedError


class PrivacyBudgetManager:
    """Tracks named budgets without conflating embedding, query, and output use."""

    def __init__(self, budgets: tuple[PrivacyBudget, ...]) -> None:
        self._budgets = {budget.budget_id: budget for budget in budgets}

    def available(self, budget_id: str) -> PrivacyBudget:
        try:
            return self._budgets[budget_id]
        except KeyError as exc:
            raise PrivacyBudgetExhaustedError(f"Privacy budget {budget_id} is unavailable.") from exc

    def consume(self, budget_id: str, operation: PrivacyOperation) -> PrivacyBudget:
        budget = self.available(budget_id)
        delta = operation.delta or 0.0
        remaining_delta = budget.delta_remaining
        if operation.epsilon > budget.epsilon_remaining or (
            remaining_delta is not None and delta > remaining_delta
        ):
            raise PrivacyBudgetExhaustedError(f"Privacy budget {budget_id} is exhausted.")
        updated = replace(
            budget,
            epsilon_consumed=budget.epsilon_consumed + operation.epsilon,
            delta_consumed=budget.delta_consumed + delta,
        )
        self._budgets[budget_id] = updated
        return updated
