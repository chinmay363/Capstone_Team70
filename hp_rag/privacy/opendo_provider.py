"""OpenDP Laplace protection for bounded embedding vectors."""

from __future__ import annotations

import math

import opendp.prelude as dp

from hp_rag.domain.models import Embedding, PrivacyBudget, PrivacyOperation, VectorMetadata
from hp_rag.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.interfaces.providers import DifferentialPrivacyProvider


class OpenDPEmbeddingPrivacyProvider(DifferentialPrivacyProvider):
    """Apply OpenDP's vector Laplace mechanism after explicit L1 clipping.

    This provider supports embedding protection only. Query and output privacy
    require their own phase-specific bounded data definitions and fail closed.
    """

    def __init__(self, clipping_bound: float, sensitivity: float) -> None:
        if clipping_bound <= 0 or sensitivity <= 0:
            raise ConfigurationError("DP clipping bound and sensitivity must be greater than zero.")
        self._clipping_bound = clipping_bound
        self._sensitivity = sensitivity
        dp.enable_features("contrib")

    def protect_embedding(self, embedding: Embedding, budget: PrivacyBudget) -> tuple[Embedding, PrivacyOperation]:
        if budget.epsilon_remaining <= 0:
            raise ConfigurationError("The embedding privacy budget is exhausted.")
        values = self._clip_l1(embedding.values)
        epsilon = budget.epsilon_remaining
        scale = self._sensitivity / epsilon
        try:
            input_space = (
                dp.vector_domain(dp.atom_domain(T=float, nan=False), size=len(values)),
                dp.l1_distance(T=float),
            )
            measurement = dp.m.make_laplace(*input_space, scale=scale)
            protected_values = tuple(float(value) for value in measurement(list(values)))
            measured_epsilon = float(measurement.map(self._sensitivity))
        except Exception as exc:
            raise ExternalServiceError("OpenDP failed to protect the embedding vector.") from exc
        if not math.isclose(measured_epsilon, epsilon, rel_tol=1e-9, abs_tol=1e-12):
            raise ExternalServiceError("OpenDP privacy accounting did not match the configured epsilon.")
        operation = PrivacyOperation(
            operation_id=f"dp:embedding:{embedding.metadata.vector_id}",
            operation_type="opendp_vector_laplace",
            epsilon=epsilon,
            delta=budget.delta_limit or 0.0,
        )
        metadata = VectorMetadata(
            vector_id=embedding.metadata.vector_id,
            chunk_id=embedding.metadata.chunk_id,
            embedding_model=embedding.metadata.embedding_model,
            dimension=embedding.metadata.dimension,
            dataset=embedding.metadata.dataset,
            created_at=embedding.metadata.created_at,
            configuration={**embedding.metadata.configuration, "dp_mechanism": "opendp_vector_laplace", "l1_clipping_bound": str(self._clipping_bound), "l1_sensitivity": str(self._sensitivity)},
            privacy_operation_id=operation.operation_id,
        )
        return Embedding(metadata, protected_values), operation

    def protect_query(self, request, budget):
        raise ConfigurationError("Query DP is not implemented in the embedding privacy provider.")

    def protect_output(self, result, budget):
        raise ConfigurationError("Output DP is not implemented in the embedding privacy provider.")

    def _clip_l1(self, values: tuple[float, ...]) -> tuple[float, ...]:
        if not values or any(not math.isfinite(value) for value in values):
            raise ConfigurationError("Embedding vectors must be finite and non-empty for DP protection.")
        norm = sum(abs(value) for value in values)
        if norm <= self._clipping_bound:
            return values
        factor = self._clipping_bound / norm
        return tuple(value * factor for value in values)
