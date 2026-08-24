"""Embedding DP orchestration with adaptive configuration and budget accounting."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

from hp_rag.domain.models import Embedding, PrivacyBudget, PrivacyLevel, PrivacyOperation
from hp_rag.exceptions import PrivacyBudgetExhaustedError
from hp_rag.interfaces.providers import DifferentialPrivacyProvider
from hp_rag.privacy.budgets import PrivacyBudgetManager
from hp_rag.privacy.configuration import AdaptiveEmbeddingPrivacyConfiguration
from hp_rag.privacy.protected_embedding import ProtectedEmbedding, ProtectedEmbeddingAttestor


class EmbeddingPrivacyService:
    """Protect embeddings before durable storage and consume only embedding budgets."""

    def __init__(
        self,
        provider: DifferentialPrivacyProvider,
        budgets: PrivacyBudgetManager,
        configuration: AdaptiveEmbeddingPrivacyConfiguration,
        attestor: ProtectedEmbeddingAttestor,
    ) -> None:
        self._provider = provider
        self._budgets = budgets
        self._configuration = configuration
        self._attestor = attestor

    def protect(self, embedding: Embedding, privacy_level: PrivacyLevel) -> ProtectedEmbedding:
        configuration = self._configuration.for_level(privacy_level)
        budget_id = f"embedding:{embedding.metadata.dataset}"
        available = self._budgets.available(budget_id)
        if configuration.epsilon > available.epsilon_remaining:
            raise PrivacyBudgetExhaustedError(f"Privacy budget {budget_id} cannot fund the embedding operation.")
        operation_budget = PrivacyBudget(
            budget_id=f"operation:{embedding.metadata.vector_id}",
            scope="embedding",
            epsilon_limit=configuration.epsilon,
            delta_limit=0.0,
        )
        protected, provider_operation = self._provider.protect_embedding(embedding, operation_budget, configuration)
        if provider_operation.epsilon != configuration.epsilon or provider_operation.delta != 0.0:
            raise PrivacyBudgetExhaustedError("Embedding provider returned unexpected privacy accounting.")
        operation = PrivacyOperation(
            operation_id=f"dp:embedding:{uuid4()}",
            operation_type=provider_operation.operation_type,
            epsilon=provider_operation.epsilon,
            delta=0.0,
        )
        protected = Embedding(replace(protected.metadata, privacy_operation_id=operation.operation_id), protected.values)
        self._budgets.consume(budget_id, operation)
        return self._attestor.attest(protected, operation)
