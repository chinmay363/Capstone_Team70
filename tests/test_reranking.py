"""Authorization-bound cross-encoder handoff tests."""

from __future__ import annotations

import pytest

from hp_rag.domain.models import DocumentChunk
from hp_rag.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.reranking import AuthorizationSafeReranker, RerankedChunk, Reranker, RerankingConfiguration


class CapturingReranker(Reranker):
    def __init__(self) -> None:
        self.received = ()

    def rerank(self, query, authorized_chunks):
        self.received = tuple(chunk.chunk_id for chunk in authorized_chunks)
        return tuple(RerankedChunk(chunk.chunk_id, float(position)) for position, chunk in enumerate(reversed(authorized_chunks)))


class FailingReranker(Reranker):
    def rerank(self, query, authorized_chunks):
        raise ExternalServiceError("unavailable")


def chunks() -> tuple[DocumentChunk, ...]:
    return (
        DocumentChunk("enron", "doc", "chunk-a", 0, "first"),
        DocumentChunk("enron", "doc", "chunk-b", 1, "second"),
    )


def test_reranker_receives_exactly_authorized_plaintext_and_reranks_it() -> None:
    provider = CapturingReranker()
    service = AuthorizationSafeReranker(RerankingConfiguration(True, "local-model", 2), provider)

    result = service.rerank("question", chunks(), ("chunk-a", "chunk-b"))

    assert provider.received == ("chunk-a", "chunk-b")
    assert [chunk.chunk_id for chunk in result] == ["chunk-a", "chunk-b"]


def test_reranker_rejects_unauthorized_plaintext_before_provider_invocation() -> None:
    provider = CapturingReranker()
    service = AuthorizationSafeReranker(RerankingConfiguration(True, "local-model", 2), provider)
    unauthorized = DocumentChunk("enron", "doc", "chunk-private", 2, "private")

    with pytest.raises(ConfigurationError, match="authorization-approved"):
        service.rerank("question", (*chunks(), unauthorized), ("chunk-a", "chunk-b"))

    assert provider.received == ()


def test_reranking_fallback_is_explicit_and_strict_mode_fails_closed() -> None:
    fallback = AuthorizationSafeReranker(RerankingConfiguration(True, "local-model", 1, allow_fallback=True), FailingReranker())
    strict = AuthorizationSafeReranker(RerankingConfiguration(True, "local-model", 1), FailingReranker())

    assert fallback.rerank("question", chunks(), ("chunk-a", "chunk-b")) == (chunks()[0],)
    with pytest.raises(ExternalServiceError):
        strict.rerank("question", chunks(), ("chunk-a", "chunk-b"))
