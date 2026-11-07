"""Real TenSEAL CKKS integration tests."""

import pytest

from hp_rag.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.he import TenSEALCKKSProvider


def test_real_ckks_dot_product_and_candidate_reranking() -> None:
    provider = TenSEALCKKSProvider(2)
    encrypted = provider.scorer.score(provider.key_holder.encrypt_query((1.0, 2.0)), {"c": provider.scorer.encrypt_serialized((3.0, 4.0))})
    assert provider.key_holder.decrypt_scores(encrypted)["c"] == pytest.approx(11.0, abs=0.01)
    assert [candidate.chunk_id for candidate in provider.rerank((1.0, 0.0), {"a": (0.2, 0.0), "b": (0.9, 0.0)}, 1)] == ["b"]


def test_ckks_rejects_invalid_vectors_and_ciphertexts() -> None:
    provider = TenSEALCKKSProvider(2)
    with pytest.raises(ConfigurationError): provider.key_holder.encrypt_query((1.0,))
    with pytest.raises(ConfigurationError): provider.scorer.encrypt_serialized((1.0, float("nan")))
    with pytest.raises(ExternalServiceError): provider.key_holder.decrypt_scores({"x": b"not a ciphertext"})
    with pytest.raises(ExternalServiceError): provider.scorer.score(b"not a ciphertext", {})
