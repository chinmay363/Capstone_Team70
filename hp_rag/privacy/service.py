"""Embedding DP orchestration with adaptive configuration and budget accounting."""

from __future__ import annotations

from hp_rag.domain.models import Embedding, PrivacyBudget, PrivacyLevel
from hp_rag.exceptions import PrivacyBudgetExhaustedError
from hp_rag.interfaces.providers import DifferentialPrivacyProvider
from hp_rag.privacy.budgets import PrivacyBudgetManager
from hp_rag.privacy.configuration import AdaptiveEmbeddingPrivacyConfiguration


class EmbeddingPrivacyService:
    """Protect embeddings before durable storage and consume only embedding budgets."""

    def __init__(self, provider: DifferentialPrivacyProvider, budgets: PrivacyBudgetManager, configuration: AdaptiveEmbeddingPrivacyConfiguration) -> None:
        self._provider = provider
        self._budgets = budgets
        self._configuration = configuration

    def protect(self, embedding: Embedding, privacy_level: PrivacyLevel) -> Embedding:
        configuration = self._configuration.for_level(privacy_level)
        budget_id = f"embedding:{embedding.metadata.dataset}"
        available = self._budgets.available(budget_id)
        if configuration.epsilon > available.epsilon_remaining or (
            available.delta_remaining is not None and configuration.delta > available.delta_remaining
        ):
            raise PrivacyBudgetExhaustedError(f"Privacy budget {budget_id} cannot fund the embedding operation.")
        operation_budget = PrivacyBudget(
            budget_id=f"operation:{embedding.metadata.vector_id}",
            scope="embedding",
            epsilon_limit=configuration.epsilon,
            delta_limit=configuration.delta,
        )
        protected, operation = self._provider.protect_embedding(embedding, operation_budget)
        if operation.epsilon != configuration.epsilon or operation.delta != configuration.delta:
            raise PrivacyBudgetExhaustedError("Embedding provider returned unexpected privacy accounting.")
        self._budgets.consume(budget_id, operation)
        return protected
