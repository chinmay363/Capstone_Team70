"""OpenDP-backed output release protection for PPRG."""

from __future__ import annotations

from dataclasses import replace
import math
from uuid import uuid4

import opendp.prelude as dp

from hp_rag.domain.models import GenerationResult, PrivacyBudget, PrivacyOperation
from hp_rag.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.interfaces.providers import DifferentialPrivacyProvider


class OpenDPOutputPrivacyProvider(DifferentialPrivacyProvider):
    """Apply local-DP randomized response to the final disclosure decision.

    PPRG sanitization removes restricted values before this provider runs. This
    mechanism protects the binary release/abstain decision; it does not claim
    differential privacy for arbitrary natural-language semantics.
    """

    _abstention = "I don't know."

    def __init__(self) -> None:
        dp.enable_features("contrib")

    def protect_output(self, result: GenerationResult, budget: PrivacyBudget) -> tuple[GenerationResult, PrivacyOperation]:
        epsilon = budget.epsilon_remaining
        if epsilon <= 0:
            raise ConfigurationError("The output privacy budget is exhausted.")
        probability = 1.0 / (1.0 + math.exp(-epsilon))
        if not 0.5 < probability < 1.0:
            raise ConfigurationError("Output DP epsilon cannot be represented by randomized response.")
        try:
            measurement = dp.m.make_randomized_response_bool(prob=probability)
            measured_epsilon = float(measurement.map(d_in=1))
            release = bool(measurement(True))
        except Exception as exc:
            raise ExternalServiceError("OpenDP failed to protect the output release decision.") from exc
        if not math.isclose(measured_epsilon, epsilon, rel_tol=1e-9, abs_tol=1e-12):
            raise ExternalServiceError("OpenDP output privacy accounting did not match the configured epsilon.")
        operation = PrivacyOperation(
            operation_id=f"dp:output:{uuid4()}",
            operation_type="opendp_randomized_response_release_gate",
            epsilon=epsilon,
            delta=0.0,
        )
        if release:
            return result, operation
        return replace(result, response=self._abstention, citations=(), release_outcome="withheld_by_privacy_gate"), operation

    def protect_embedding(self, embedding, budget, parameters=None):
        raise ConfigurationError("Output DP provider does not protect embeddings.")

    def protect_query(self, request, budget):
        raise ConfigurationError("Output DP provider does not protect queries.")
