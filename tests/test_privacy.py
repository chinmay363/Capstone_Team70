"""Tests for real OpenDP embedding protection and independent budget accounting."""

from __future__ import annotations

import pytest

from hp_rag.domain.models import Embedding, PrivacyBudget, PrivacyLevel, VectorMetadata
from hp_rag.exceptions import ConfigurationError, PrivacyBudgetExhaustedError
from hp_rag.privacy import (
    AdaptiveEmbeddingPrivacyConfiguration,
    EmbeddingPrivacyConfiguration,
    EmbeddingPrivacyService,
    OpenDPEmbeddingPrivacyProvider,
    PrivacyBudgetManager,
    ProtectedEmbeddingAttestor,
)


def embedding() -> Embedding:
    return Embedding(VectorMetadata("embedding:1", "chunk:1", "model", 2, dataset="enron"), (3.0, 4.0))


def configuration(epsilon: float = 1.0, delta: float = 0.0) -> AdaptiveEmbeddingPrivacyConfiguration:
    item = EmbeddingPrivacyConfiguration(epsilon, delta, clipping_bound=1.0, sensitivity=2.0)
    return AdaptiveEmbeddingPrivacyConfiguration({level: item for level in PrivacyLevel})


def test_opendp_embedding_protection_clips_and_records_operation() -> None:
    provider = OpenDPEmbeddingPrivacyProvider(clipping_bound=1.0, sensitivity=2.0)
    protected, operation = provider.protect_embedding(embedding(), PrivacyBudget("operation", "embedding", 1.0, delta_limit=0.0))

    assert protected.metadata.privacy_operation_id == operation.operation_id
    assert protected.metadata.configuration["dp_mechanism"] == "opendp_vector_laplace"
    assert protected.values != embedding().values
    assert operation.epsilon == 1.0
    assert operation.delta == 0.0


def test_embedding_service_consumes_only_dataset_embedding_budget() -> None:
    manager = PrivacyBudgetManager(
        (
            PrivacyBudget("embedding:enron", "embedding", 2.0, delta_limit=0.0),
            PrivacyBudget("query:enron", "query", 0.5, delta_limit=0.0),
        )
    )
    service = EmbeddingPrivacyService(OpenDPEmbeddingPrivacyProvider(1.0, 2.0), manager, configuration(), ProtectedEmbeddingAttestor(b"a" * 32))

    protected = service.protect(embedding(), PrivacyLevel.HIGH)

    assert protected.metadata.privacy_operation_id is not None
    assert manager.available("embedding:enron").epsilon_remaining == 1.0
    assert manager.available("query:enron").epsilon_remaining == 0.5


def test_adaptive_parameters_control_open_dp_and_report_pure_laplace_delta() -> None:
    manager = PrivacyBudgetManager((PrivacyBudget("embedding:enron", "embedding", 1.0, delta_limit=0.5),))
    parameters = EmbeddingPrivacyConfiguration(0.5, 0.4, clipping_bound=0.25, sensitivity=0.75)
    service = EmbeddingPrivacyService(
        OpenDPEmbeddingPrivacyProvider(9.0, 9.0),
        manager,
        AdaptiveEmbeddingPrivacyConfiguration({level: parameters for level in PrivacyLevel}),
        ProtectedEmbeddingAttestor(b"a" * 32),
    )
    protected = service.protect(embedding(), PrivacyLevel.HIGH)

    assert protected.metadata.configuration["l1_clipping_bound"] == "0.25"
    assert protected.metadata.configuration["l1_sensitivity"] == "0.75"
    assert protected.privacy_operation.delta == 0.0
    assert manager.available("embedding:enron").delta_consumed == 0.0


def test_embedding_service_fails_closed_when_budget_is_unavailable_or_exhausted() -> None:
    service = EmbeddingPrivacyService(
        OpenDPEmbeddingPrivacyProvider(1.0, 2.0),
        PrivacyBudgetManager((PrivacyBudget("embedding:enron", "embedding", 0.5, delta_limit=0.0),)),
        configuration(1.0),
        ProtectedEmbeddingAttestor(b"a" * 32),
    )

    with pytest.raises(PrivacyBudgetExhaustedError):
        service.protect(embedding(), PrivacyLevel.MEDIUM)

    unavailable = EmbeddingPrivacyService(
        OpenDPEmbeddingPrivacyProvider(1.0, 2.0), PrivacyBudgetManager(()), configuration(), ProtectedEmbeddingAttestor(b"a" * 32)
    )
    with pytest.raises(PrivacyBudgetExhaustedError):
        unavailable.protect(embedding(), PrivacyLevel.LOW)


def test_open_dp_provider_fails_closed_for_unimplemented_operations() -> None:
    provider = OpenDPEmbeddingPrivacyProvider(1.0, 2.0)
    with pytest.raises(ConfigurationError):
        provider.protect_query(None, PrivacyBudget("query", "query", 1.0))
    with pytest.raises(ConfigurationError):
        provider.protect_output(None, PrivacyBudget("output", "output", 1.0))
