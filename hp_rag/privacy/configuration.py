"""Research configuration for adaptive embedding privacy protection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from hp_rag.domain.models import PrivacyLevel
from hp_rag.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class EmbeddingPrivacyConfiguration:
    """Parameters for one bounded vector-Laplace release."""

    epsilon: float
    delta: float
    clipping_bound: float
    sensitivity: float

    def __post_init__(self) -> None:
        if self.epsilon <= 0 or self.clipping_bound <= 0 or self.sensitivity <= 0:
            raise ConfigurationError("Embedding DP epsilon, clipping bound, and sensitivity must be positive.")
        if not 0 <= self.delta < 1:
            raise ConfigurationError("Embedding DP delta must be within [0, 1).")


@dataclass(frozen=True, slots=True)
class AdaptiveEmbeddingPrivacyConfiguration:
    """Maps assigned privacy levels to independently measured DP parameters."""

    by_privacy_level: Mapping[PrivacyLevel, EmbeddingPrivacyConfiguration]

    def __post_init__(self) -> None:
        if set(self.by_privacy_level) != set(PrivacyLevel):
            raise ConfigurationError("An embedding DP configuration is required for every privacy level.")

    def for_level(self, privacy_level: PrivacyLevel) -> EmbeddingPrivacyConfiguration:
        return self.by_privacy_level[privacy_level]


@dataclass(frozen=True, slots=True)
class OutputPrivacyConfiguration:
    """Parameters for bounded PPRG checks and one output-DP release decision."""

    epsilon: float
    max_iterations: int
    max_response_characters: int

    def __post_init__(self) -> None:
        if self.epsilon <= 0:
            raise ConfigurationError("Output DP epsilon must be positive.")
        if self.max_iterations <= 0:
            raise ConfigurationError("Output privacy max iterations must be positive.")
        if self.max_response_characters <= 0:
            raise ConfigurationError("Output privacy max response characters must be positive.")
