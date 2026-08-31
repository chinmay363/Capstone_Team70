"""Real TenSEAL CKKS integration tests."""

import pytest

from hp_rag.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.he import TenSEALCKKSProvider


def test_real_ckks_dot_product_and_candidate_reranking() -> None:
    provider = TenSEALCKKSProvider(2)
    score = provider.decrypt_score(provider.encrypted_dot(provider.encrypt((1.0, 2.0)), provider.encrypt((3.0, 4.0))))
    assert score == pytest.approx(11.0, abs=0.01)
    assert [candidate.chunk_id for candidate in provider.rerank((1.0, 0.0), {"a": (0.2, 0.0), "b": (0.9, 0.0)}, 1)] == ["b"]


def test_ckks_rejects_invalid_vectors_and_ciphertexts() -> None:
    provider = TenSEALCKKSProvider(2)
    with pytest.raises(ConfigurationError): provider.encrypt((1.0,))
    with pytest.raises(ExternalServiceError): provider.decrypt_score(object())
